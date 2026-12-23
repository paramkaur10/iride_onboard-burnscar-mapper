#!/usr/bin/env python3
"""Factorized Synthetic Ablations (Noise, Blur, Haze-ClearLabel, Haze-CloudLabel) + Qualitative Strips."""
import copy, glob, importlib.util, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

from burnscar import labels as L
from burnscar import pool as P
from burnscar.train import SegLoss, warmup_cosine
from pynas import runner

def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ba       = load_mod("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")
m_strong = load_mod("m_strong",     "tools/train_scaleinv_v4_l1b_toa.py")
m_gentle = load_mod("m_gentle",     "tools/train_scaleinv_v4_1_ablation.py")

APP      = "argos_app/burnscar_l1b/app/burnscar_app.py"
SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
V3_CKPT  = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
CFG_PATH = "models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini"
OUT_MOD  = Path("models/onboard_tier2/grsl_exp4_ablations")
OUT_RES  = Path("results/grsl_exp4_ablations")

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
val_gentle_loader = DataLoader(m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
val_severe_loader = DataLoader(m_strong.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

lut = torch.as_tensor(L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
q_levels = torch.tensor([10.0 / 100.0, 90.0 / 100.0], device=device, dtype=torch.float32)
consts = (torch.tensor(m_strong.ESUN_REL, device=device), torch.tensor(m_strong.HAZE_SPEC_BASE, device=device))

@torch.no_grad()
def prepare_factorized_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, mode: str):
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    esun_rel, haze_spec = consts
    x = refl_i16.float() / P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == L.NODATA
    valid = (~nodata) & (x[:, 0] > 0)
    logp_t = (teacher_u8.float() * (-P.LOGP_MIN / 255.0) + P.LOGP_MIN) if teacher_u8.ndim == 4 else None

    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x = torch.rot90(x, k, (2, 3)); y = torch.rot90(y, k, (1, 2))
        nodata = torch.rot90(nodata, k, (1, 2)); valid = torch.rot90(valid, k, (1, 2))
        if logp_t is not None: logp_t = torch.rot90(logp_t, k, (2, 3))

    mu_eff, sd_eff = mu_sc.clone(), sd_sc.clone()

    # Factor A: Haze / Cirrus (only in haze_clear_label and haze_cloud_label)
    if mode in ("haze_clear_label", "haze_cloud_label"):
        haze_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.60).float()
        smooth = m_strong.make_smooth_field(B, H, W, dev, grid=int(torch.randint(3, 8, (1,)).item()))
        alpha_max = (0.05 + torch.rand(B, 1, 1, 1, device=dev) * 0.33) * haze_mask
        alpha_map = alpha_max * (0.25 + 0.75 * smooth)
        exp_s = 0.35 + torch.rand(B, 1, device=dev) * 1.15
        spec = (haze_spec.view(1, C) ** exp_s).view(B, C, 1, 1)
        a_haze = (0.18 + torch.rand(B, 1, 1, 1, device=dev) * 0.34) * spec
        x = (1.0 - alpha_map) * x + alpha_map * a_haze
        alpha_mean = alpha_map.mean(dim=(2, 3))
        mu_eff = (1.0 - alpha_mean) * mu_eff + alpha_mean * a_haze.view(B, C)
        sd_eff = ((1.0 - alpha_mean) * sd_eff).clamp_min(1e-4)

        if mode == "haze_cloud_label":
            cirrus = valid & (alpha_map[:, 0] > 0.15)
            y = torch.where(cirrus, torch.full_like(y, 3), y)
            if logp_t is not None:
                w_c = ((alpha_map - 0.15) / 0.23).clamp(0.0, 1.0)
                t_probs = logp_t.exp()
                one_hot_cld = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], device=dev).view(1, 6, 1, 1)
                t_probs = (1.0 - w_c) * t_probs + w_c * one_hot_cld
                logp_t = t_probs.clamp_min(1e-6).log()

    # Factor B: Red-edge 2x downsampling + PSF blur + registration jitter (only in blur_only)
    if mode == "blur_only":
        if torch.rand(1).item() < 0.75:
            x[:, 3:6] = m_strong.upsample2_torch(F.avg_pool2d(x[:, 3:6], kernel_size=2, stride=2))
        if torch.rand(1).item() < 0.50:
            x_blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            mix = torch.rand(B, 1, 1, 1, device=dev) * 0.50
            x = (1.0 - mix) * x + mix * x_blur
        if torch.rand(1).item() < 0.70:
            for b in range(C):
                dy = int(torch.randint(-2, 3, (1,)).item())
                dx = int(torch.randint(-2, 3, (1,)).item())
                if dy or dx:
                    x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

    # Factor C: Detector noise + TOA-to-12-bit DN quantization (only in noise_only)
    if mode == "noise_only":
        cos_s = 0.30 + torch.rand(B, 1, device=dev) * 0.67
        log_g = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.65
        base_scale = (2600.0 + torch.rand(B, 1, device=dev) * 1400.0) * cos_s
        scale = base_scale * esun_rel.view(1, C) * log_g.exp()
        pedestal = 15.0 + torch.rand(B, C, device=dev) * 160.0
        dn = x * scale.view(B, C, 1, 1) + pedestal.view(B, C, 1, 1)
        mu_sc_dn = mu_eff * scale + pedestal
        sd_sc_dn = (sd_eff * scale).clamp_min(1e-4)
        re_mult = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0], device=dev).view(1, C, 1, 1)
        refl_noise = (0.001 + torch.rand(B, 1, 1, 1, device=dev) * 0.006) * scale.view(B, C, 1, 1)
        shot_noise = (torch.rand(B, 1, 1, 1, device=dev) * 0.015) * dn.clamp_min(1.0).sqrt()
        dn = torch.round(dn + torch.randn_like(dn) * (refl_noise + shot_noise) * re_mult).clamp(1.0, 4094.0)
        z = ((dn - mu_sc_dn.view(B, C, 1, 1)) / sd_sc_dn.view(B, C, 1, 1)).clamp(-5.0, 5.0)
    else:
        z = ((x - mu_eff.view(B, C, 1, 1)) / sd_eff.view(B, C, 1, 1)).clamp(-5.0, 5.0)

    z = z.masked_fill(nodata.unsqueeze(1), 0.0)
    return z, y, logp_t

def run_app(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool = False):
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, APP, "--run_id", run_id, "--device", "0", "--cpu-threads", "8",
        "--model", model_xml, "--img-dir", img_dir, "--output-dir", str(out_dir),
        "--settings", SETTINGS, "--min-burn-px", "0", "--max-output-mb", "100000",
    ]
    if no_register:
        cmd.append("--no-register")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"burnscar_app failed for {run_id}: {r.stderr[-400:]}")
    zpaths = glob.glob(str(out_dir / "**/*.zip"), recursive=True)
    with zipfile.ZipFile(zpaths[0]) as zf:
        summary = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
        for rec in summary.get("images", []):
            mname = rec.get("map")
            if mname:
                (out_dir / mname).write_bytes(zf.read(next(x for x in zf.namelist() if x.endswith(mname))))

MODES = ["noise_only", "blur_only", "haze_clear_label", "haze_cloud_label"]
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
loss_fn = SegLoss(dice_weight=1.0).to(device)
ablation_summary = {}

print("=== 1. TRAINING & EVALUATING 4 FACTORIZED SYNTHETIC ABLATIONS ===", flush=True)
for m_idx, mode in enumerate(MODES):
    t0 = time.time()
    torch.manual_seed(42)
    model = runner.load_result(hits[0], device="cpu")
    model.load_state_dict(ckpt_meta["state"], strict=True)
    model = model.to(device).train()
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=1e-4)
    total_steps = 4 * len(train_loader)
    sched = warmup_cosine(opt, warmup_steps=len(train_loader) // 2, total_steps=total_steps, floor=0.05)

    for ep in range(4):
        for refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc in train_loader:
            z, y, logp_t = prepare_factorized_batch(
                refl_i16.to(device, non_blocking=True),
                msk_u8.to(device, non_blocking=True),
                teacher_u8.to(device, non_blocking=True),
                mu_sc.to(device, non_blocking=True),
                sd_sc.to(device, non_blocking=True),
                mode=mode,
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(z)
            loss = loss_fn(logits.float(), y)
            if logp_t is not None:
                val = y >= 0
                if val.any():
                    l_kd = F.kl_div(F.log_softmax(logits.float(), dim=1), logp_t, log_target=True, reduction="none").sum(1)[val].mean()
                    loss = loss + 0.7 * l_kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            m_strong.update_ema(ema_model, model, decay=0.995)

    name = f"ablation_{mode}"
    m_gentle.export_myriad_ir(ema_model.state_dict(), ckpt_meta, CFG_PATH, OUT_MOD, name, dict(mode=mode))
    xml_path = str(OUT_MOD / name / f"{name}.xml")

    c_g, l_g, h_g, fp_g = m_strong.evaluate_tri(ema_model, val_gentle_loader, device, amp_dtype)
    c_s, l_s, h_s, fp_s = m_strong.evaluate_tri(ema_model, val_severe_loader, device, amp_dtype)

    ld = OUT_RES / f"loom_{mode}"
    run_app(xml_path, "data/loom_v1", ld, f"ab{m_idx}", no_register=False)

    # Measure Tier 3 cloud retention relative to v3 and IMH06 haze burn %
    v3_dir = Path("results/v4_toa_eval/loom_v3")
    loom_stats = {}
    for p3 in sorted(v3_dir.glob("*_classes.tif")):
        idx = p3.name.find("IMH")
        key = p3.name[idx:].replace("_classes.tif", "")
        a3 = rasterio.open(p3).read(1)
        ah = rasterio.open(next(ld.glob(f"*{key}*_classes.tif"))).read(1)
        v = (a3 != 255) & (ah != 255)
        n = max(1, int(v.sum()))
        v3_cld = float(((a3 == 3) & v).sum())
        ah_cld = float(((ah == 3) & v).sum())
        loom_stats[key[:12]] = {
            "tot_burn_pct": round(100.0 * float((np.isin(ah, (1, 2)) & v).sum()) / n, 3),
            "cloud_pct": round(100.0 * ah_cld / n, 2),
            "cloud_retention_vs_v3": round(ah_cld / max(1.0, v3_cld), 3) if v3_cld > 1000 else None,
        }

    ablation_summary[mode] = {
        "gentle_val": {"clean": round(c_g["iou"], 4), "l1b": round(l_g["iou"], 4), "haze": round(h_g["iou"], 4), "haze_fpr": round(fp_g, 3)},
        "severe_val": {"clean": round(c_s["iou"], 4), "l1b": round(l_s["iou"], 4), "haze": round(h_s["iou"], 4), "haze_fpr": round(fp_s, 3)},
        "loom_chips": loom_stats,
    }
    print(
        f"  {mode:18s} ({time.time()-t0:.0f}s) | Gentle(C/L/H/FPR)={c_g['iou']:.4f}/{l_g['iou']:.4f}/{h_g['iou']:.4f}/{fp_g:.2f}% | "
        f"IMH06_burn={loom_stats['IMH06_R_ST_D']['tot_burn_pct']:.2f}% | IMH08_c1_cld_ret={loom_stats['IMH08_R_ST_D']['cloud_retention_vs_v3']}",
        flush=True,
    )

Path("results/grsl_exp4_ablations/exp4_summary.json").write_text(json.dumps(ablation_summary, indent=2))
print("Saved -> results/grsl_exp4_ablations/exp4_summary.json", flush=True)

# === 2. GENERATE QUALITATIVE 4-PANEL COMPARISON STRIPS ===
print("\n=== 2. GENERATING QUALITATIVE 4-PANEL STRIPS ===", flush=True)
PALETTE = np.array([
    [226, 230, 224],  # 0 Clear
    [214,  39,  40],  # 1 Fresh burn
    [255, 127,  14],  # 2 Old burn
    [248, 248, 252],  # 3 Cloud
    [ 80,  82,  92],  # 4 Shadow
    [ 31, 119, 180],  # 5 Water
], dtype=np.uint8)

st = json.load(open(SETTINGS))
lib = ba.backend()
images, _, _ = ba.find_images("data/loom_v1", st, lib)
comm_dir = Path("results/grsl_exp2_screened3/loom_drop_IMH08_s42")
if not comm_dir.exists():
    comm_dir = Path("results/grsl_comm_hn_v3/loom_drop_IMH08")

for iid, layout, parts in images:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    sc, cid = prod[:5], iid.split("_")[-1]
    key = f"{sc}_{cid}"
    if key not in ("IMH08_chip-1", "IMH06_chip-0"):
        continue
    img = ba.Image(iid, layout, parts, lib)
    img.shifts, img.profiles, _ = ba.band_offsets(img, st["register"])
    H, W = img.height, img.width
    cy, cx, sz = H // 2 - 512, W // 2 - 512, 1024
    blk = img.rows(cy, sz)[:, :, cx:cx+sz].astype(np.float32)
    img.close()
    rgb = np.stack([blk[2], blk[1], blk[0]], axis=-1)
    for c in range(3):
        nz = rgb[..., c][rgb[..., c] > 0]
        lo, hi = np.percentile(nz, [2, 98])
        rgb[..., c] = np.clip((rgb[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)

    m3 = rasterio.open(next(Path("results/v4_toa_eval/loom_v3").glob(f"*{sc}*{cid}_classes.tif"))).read(1)[cy:cy+sz, cx:cx+sz]
    m4 = rasterio.open(next(Path("results/v4_toa_eval/loom_v4").glob(f"*{sc}*{cid}_classes.tif"))).read(1)[cy:cy+sz, cx:cx+sz]
    mc = rasterio.open(next(comm_dir.glob(f"*{sc}*{cid}_classes.tif"))).read(1)[cy:cy+sz, cx:cx+sz]

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), dpi=300)
    axes[0].imshow(rgb); axes[0].set_title(f"Raw RGB ({key})", fontsize=9, fontweight="bold"); axes[0].axis("off")
    for ax, title, mp in zip(axes[1:], ["M-Base", "M-Phys-Strong", "M-Comm-HN (Screened)"], [m3, m4, mc]):
        v = mp != 255
        b_pct = 100.0 * np.isin(mp, (1, 2))[v].mean()
        c_pct = 100.0 * (mp == 3)[v].mean()
        ax.imshow(PALETTE[np.clip(mp, 0, 5)])
        ax.set_title(f"{title}\nBurn: {b_pct:.2f}% | Cloud: {c_pct:.1f}%", fontsize=8.5, fontweight="bold")
        ax.axis("off")
    legend_items = [
        Patch(facecolor=PALETTE[1]/255, label="Fresh burn"),
        Patch(facecolor=PALETTE[2]/255, label="Old burn"),
        Patch(facecolor=PALETTE[3]/255, edgecolor="gray", label="Cloud"),
        Patch(facecolor=PALETTE[4]/255, label="Shadow"),
        Patch(facecolor=PALETTE[5]/255, label="Water"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    out_png = f"results/grsl_exp3_figures/strip_{key}.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure -> {out_png}", flush=True)
