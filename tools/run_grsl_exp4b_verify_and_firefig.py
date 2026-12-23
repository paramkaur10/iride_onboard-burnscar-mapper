#!/usr/bin/env python3
"""Final GRSL verification:
  1. Print full collision-free Exp2 & Exp4 metrics (fix chip key collision in Exp4).
  2. Score all 4 Exp4 models on Tier 2 Serco L1B (Sites A/B/C).
  3. Run 2 targeted controls (haze_12bit_comp, full_v4_cirrus_relabel) to isolate M-Phys-Strong's cloud erasure.
  4. Generate positive post-fire 4-panel figure (RGB+Ref | M-Base | M-Phys-Strong | M-Comm-HN) on Acri & Monterosso.
"""
import copy, glob, importlib.util, json, math, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import rasterio
from affine import Affine
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

import l1b_l1c_test as lt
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

# ==============================================================================
# 1. TRAIN 2 TARGETED CONTROLS (4 epochs each, matching Exp4 schedule)
# ==============================================================================
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
val_gentle_loader = DataLoader(m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
lut = torch.as_tensor(L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
q_levels = torch.tensor([0.10, 0.90], device=device, dtype=torch.float32)
consts = (torch.tensor(m_strong.ESUN_REL, device=device), torch.tensor(m_strong.HAZE_SPEC_BASE, device=device))
loss_fn = SegLoss(dice_weight=1.0).to(device)

@torch.no_grad()
def prepare_ctrl_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, relabel_cirrus: bool):
    # Full M-Phys-Strong forward pipeline (haze + RE2x + PSF + jitter + 12-bit DN + tile IQR + comp shift)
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

    haze_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.60).float()
    smooth = m_strong.make_smooth_field(B, H, W, dev, grid=int(torch.randint(3, 8, (1,)).item()))
    alpha_max = (0.05 + torch.rand(B, 1, 1, 1, device=dev) * 0.33) * haze_mask
    alpha_map = alpha_max * (0.25 + 0.75 * smooth)
    exp_s = 0.35 + torch.rand(B, 1, device=dev) * 1.15
    spec = (haze_spec.view(1, C) ** exp_s).view(B, C, 1, 1)
    a_haze = (0.18 + torch.rand(B, 1, 1, 1, device=dev) * 0.34) * spec
    x = (1.0 - alpha_map) * x + alpha_map * a_haze
    alpha_mean = alpha_map.mean(dim=(2, 3))
    mu_eff = (1.0 - alpha_mean) * mu_sc + alpha_mean * a_haze.view(B, C)
    sd_eff = ((1.0 - alpha_mean) * sd_sc).clamp_min(1e-4)

    if relabel_cirrus:
        cirrus = valid & (alpha_map[:, 0] > 0.15)
        y = torch.where(cirrus, torch.full_like(y, 3), y)
        if logp_t is not None:
            w_c = ((alpha_map - 0.15) / 0.23).clamp(0.0, 1.0)
            t_probs = logp_t.exp()
            one_hot_cld = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], device=dev).view(1, 6, 1, 1)
            logp_t = ((1.0 - w_c) * t_probs + w_c * one_hot_cld).clamp_min(1e-6).log()

    if torch.rand(1).item() < 0.75:
        x[:, 3:6] = m_strong.upsample2_torch(F.avg_pool2d(x[:, 3:6], kernel_size=2, stride=2))
    if torch.rand(1).item() < 0.35:
        x_blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        mix = torch.rand(B, 1, 1, 1, device=dev) * 0.50
        x = (1.0 - mix) * x + mix * x_blur
    if torch.rand(1).item() < 0.70:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item()); dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx: x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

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
    dn = dn + torch.randn_like(dn) * (refl_noise + shot_noise) * re_mult
    if torch.rand(1).item() < 0.75:
        dn = torch.round(dn).clamp(1.0, 4094.0)
    else:
        dn = dn.clamp_min(1.0)

    sub = dn[:, :, ::8, ::8].reshape(B, C, -1)
    vsub = valid[:, ::8, ::8].reshape(B, 1, -1)
    qs = torch.nanquantile(sub.masked_fill(~vsub, float("nan")), q_levels, dim=2)
    lo_tl, hi_tl = qs[0], qs[1]
    bad = torch.isnan(lo_tl) | torch.isnan(hi_tl) | ((hi_tl - lo_tl) < 1e-3)
    mu_tl = torch.where(bad, mu_sc_dn, 0.5 * (lo_tl + hi_tl))
    sd_tl = torch.where(bad, sd_sc_dn, ((hi_tl - lo_tl) / 2.563).clamp_min(1e-4))
    alpha_blend = torch.rand(B, 1, device=dev) * 0.45
    mu = (1.0 - alpha_blend) * mu_sc_dn + alpha_blend * mu_tl
    sd = ((1.0 - alpha_blend) * sd_sc_dn + alpha_blend * sd_tl).clamp_min(1e-4)
    if torch.rand(1).item() < 0.75:
        glob_sd = torch.exp((torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 0.35)
        band_sd = torch.exp((torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.12)
        glob_mu = (torch.rand(B, 1, device=dev) * 0.85 - 0.30)
        band_mu = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.15
        mu = mu + (glob_mu + band_mu) * sd
        sd = (sd * glob_sd * band_sd).clamp_min(1e-4)

    z = ((dn - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)).clamp(-5.0, 5.0)
    z = z.masked_fill(nodata.unsqueeze(1), 0.0)
    return z, y, logp_t

print("=== 1. TRAINING 2 TARGETED FULL-PIPELINE CONTROLS (4 epochs each) ===", flush=True)
for idx_c, (cname, relab) in enumerate([("full_v4_4ep", False), ("full_v4_4ep_cirrus_relabel", True)]):
    t0 = time.time()
    torch.manual_seed(42)
    model = runner.load_result(hits[0], device="cpu")
    model.load_state_dict(ckpt_meta["state"], strict=True)
    model = model.to(device).train()
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=1e-4)
    sched = warmup_cosine(opt, warmup_steps=len(train_loader) // 2, total_steps=4 * len(train_loader), floor=0.05)
    for ep in range(4):
        for refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc in train_loader:
            z, y, logp_t = prepare_ctrl_batch(
                refl_i16.to(device, non_blocking=True), msk_u8.to(device, non_blocking=True),
                teacher_u8.to(device, non_blocking=True), mu_sc.to(device, non_blocking=True),
                sd_sc.to(device, non_blocking=True), relabel_cirrus=relab
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(z)
            loss = loss_fn(logits.float(), y)
            if logp_t is not None:
                val = y >= 0
                if val.any():
                    loss = loss + 0.7 * F.kl_div(F.log_softmax(logits.float(), dim=1), logp_t, log_target=True, reduction="none").sum(1)[val].mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            m_strong.update_ema(ema_model, model, decay=0.995)
    name = f"ablation_{cname}"
    m_gentle.export_myriad_ir(ema_model.state_dict(), ckpt_meta, CFG_PATH, OUT_MOD, name, dict(mode=cname))
    xml_p = str(OUT_MOD / name / f"{name}.xml")
    run_app(xml_p, "data/loom_v1", OUT_RES / f"loom_{cname}", f"c{idx_c}l", no_register=False)
    c_g, l_g, h_g, fp_g = m_strong.evaluate_tri(ema_model, val_gentle_loader, device, amp_dtype)
    print(f"  {cname:28s} ({time.time()-t0:.0f}s) | Gentle(C/L/H/FPR)={c_g['iou']:.4f}/{l_g['iou']:.4f}/{h_g['iou']:.4f}/{fp_g:.2f}%", flush=True)

# ==============================================================================
# 2. COMPLETE TIER 3 & TIER 2 TABLE FOR ALL 6 ABLATION MODELS
# ==============================================================================
ALL_MODES = ["noise_only", "blur_only", "haze_clear_label", "haze_cloud_label", "full_v4_4ep", "full_v4_4ep_cirrus_relabel"]
print("\n=== 2. RUNNING ALL 6 EXP4 ABLATIONS ON TIER 2 SERCO L1B ===", flush=True)
for i, mode in enumerate(ALL_MODES):
    xml_p = str(OUT_MOD / f"ablation_{mode}" / f"ablation_{mode}.xml")
    run_app(xml_p, "results/serco_130_vs_140/chips", OUT_RES / f"serco_{mode}", f"a{i}s", no_register=True)

print("\n=== 3. FULL COLLISION-FREE TIER 3 AUDIT FOR ALL 6 EXP4 ABLATIONS ===", flush=True)
v3_dir = Path("results/v4_toa_eval/loom_v3")
v3_chips = {}
for p3 in sorted(v3_dir.glob("*_classes.tif")):
    idx = p3.name.find("IMH")
    key = p3.name[idx:].replace("_classes.tif", "")
    short = f"{key[:5]}_{key.split('_')[-1]}"
    v3_chips[short] = (key, rasterio.open(p3).read(1))

t3_all = {}
for mode in ALL_MODES:
    ld = OUT_RES / f"loom_{mode}"
    t3_all[mode] = {}
    parts = []
    for short, (key, a3) in sorted(v3_chips.items()):
        ah = rasterio.open(next(ld.glob(f"*{key}*_classes.tif"))).read(1)
        v = (a3 != 255) & (ah != 255); n = max(1, int(v.sum()))
        tb = 100.0 * float((np.isin(ah, (1, 2)) & v).sum()) / n
        cl = 100.0 * float(((ah == 3) & v).sum()) / n
        c3 = float(((a3 == 3) & v).sum())
        ret = round(float(((ah == 3) & v).sum()) / max(1.0, c3), 3) if c3 > 1000 else None
        t3_all[mode][short] = {"tot_burn_pct": round(tb, 3), "cloud_pct": round(cl, 2), "cld_ret": ret}
        if short in ("IMH06_chip-0", "IMH08_chip-0", "IMH08_chip-1"):
            parts.append(f"{short}:B={tb:.2f}%/C={cl:.1f}%(ret={ret})")
    print(f"  {mode:28s} | " + " | ".join(parts), flush=True)

print("\n=== 4. TIER 2 SERCO L1B AUDIT FOR ALL 6 EXP4 ABLATIONS ===", flush=True)
refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))
t2_all = {m: {} for m in ALL_MODES}

def find_s(d, scene):
    return sorted(Path(d).glob(f"*{scene}*classes.tif"))[0]

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls: continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    a3 = rasterio.open(find_s("results/serco_130_vs_140/run_v140", scene)).read(1)
    lat0, lon0 = rpc["LatOffset"], rpc["LonOffset"]
    for ref_p in refs:
        with rasterio.open(ref_p) as rds:
            b = rds.bounds
            if not (b.left - 0.15 <= lon0 <= b.right + 0.15 and b.bottom - 0.15 <= lat0 <= b.top + 0.15):
                continue
            ref_mask = (rds.read(1) == 1.0)
            Hr, Wr, T, crs = rds.height, rds.width, rds.transform, rds.crs
            pad = int(math.ceil(0.0025 / abs(T.a)))
            T_pad = T * Affine.translation(-pad, -pad)
            Hp, Wp = Hr + 2 * pad, Wr + 2 * pad
            ref_pad = np.zeros((Hp, Wp), dtype=bool)
            ref_pad[pad:pad+Hr, pad:pad+Wr] = ref_mask
            best_axes, best_i3 = None, -1.0
            for axes in ("row=sample", "row=line"):
                rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
                if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5:
                    continue
                b3 = np.isin(lt.warp(a3, rows, cols, order=0, fill=255), (1, 2))
                i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
                if i3 > best_i3:
                    best_i3, best_axes = i3, (rows, cols)
            if not best_axes: continue
            rows, cols = best_axes
            rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
            tag = f"{scene[:25]}__{rname}"
            for mode in ALL_MODES:
                ah = rasterio.open(find_s(OUT_RES / f"serco_{mode}", scene)).read(1)
                bh = np.isin(lt.warp(ah, rows, cols, order=0, fill=255), (1, 2))
                iou = float((bh & ref_pad).sum() / max(1, (bh | ref_pad).sum()))
                t2_all[mode][tag] = {"iou": round(iou, 4), "roi_px": int(bh.sum())}

for mode in ALL_MODES:
    d = t2_all[mode]
    acri = next(v["iou"] for k, v in d.items() if "20260813" in k)
    mont = next(v["iou"] for k, v in d.items() if "20260824" in k)
    rica = next(v["iou"] for k, v in d.items() if "20260815" in k)
    preb = next(v["roi_px"] for k, v in d.items() if "20260727" in k)
    print(f"  {mode:28s} | Acri={acri:.4f} | Mont={mont:.4f} | Ricadi={rica:.4f} | Mean={np.mean([acri,mont,rica]):.4f} | Pre-SiteB FP={preb:,} px", flush=True)

Path("results/grsl_exp4_ablations/exp4_complete.json").write_text(json.dumps({"tier3": t3_all, "tier2": t2_all}, indent=2))

# ==============================================================================
# 5. POSITIVE POST-FIRE 4-PANEL FIGURE (ACRI & MONTEROSSO L1B)
# ==============================================================================
print("\n=== 5. GENERATING POST-FIRE L1B QUALITATIVE STRIPS (ACRI & MONTEROSSO) ===", flush=True)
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
imgs_s, _, _ = ba.find_images("results/serco_130_vs_140/chips", st, lib)
img_by_scene = {os.path.basename(os.path.dirname(parts[0][0])): (iid, layout, parts) for iid, layout, parts in imgs_s}

for scene_key, ref_kw, label in [("20260824", "Monterosso", "Monterosso_PostFire"), ("20260813", "Acri", "Acri_PostFire")]:
    l1b_dir = next(d for d in l1b_dirs if scene_key in d)
    scene = os.path.basename(l1b_dir)
    rpc = lt.metadata(glob.glob(os.path.join(l1b_dir, "*.xml"))[0]).get("rpc")
    ref_p = next(r for r in refs if ref_kw in r)
    with rasterio.open(ref_p) as rds:
        ref_mask = (rds.read(1) == 1.0)
        Hr, Wr, T, crs = rds.height, rds.width, rds.transform, rds.crs
    pad = int(math.ceil(0.0025 / abs(T.a)))
    T_pad = T * Affine.translation(-pad, -pad)
    Hp, Wp = Hr + 2 * pad, Wr + 2 * pad
    ref_pad = np.zeros((Hp, Wp), dtype=bool); ref_pad[pad:pad+Hr, pad:pad+Wr] = ref_mask

    a3 = rasterio.open(find_s("results/serco_130_vs_140/run_v140", scene)).read(1)
    a4 = rasterio.open(find_s("results/v4_toa_eval/serco_v4", scene)).read(1)
    ac = rasterio.open(find_s("results/grsl_exp2_screened3/serco_drop_IMH08_s42", scene)).read(1)

    # Read RGB in L1B native coordinates
    iid, layout, parts = img_by_scene[scene]
    img = ba.Image(iid, layout, parts, lib)
    raw = np.stack([img.rows(0, img.height)[c, :, :img.width] for c in (2, 1, 0)], axis=0).astype(np.float32)
    img.close()

    best_axes, best_i3 = None, -1.0
    for axes in ("row=sample", "row=line"):
        rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
        if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5: continue
        b3 = np.isin(lt.warp(a3, rows, cols, order=0, fill=255), (1, 2))
        i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
        if i3 > best_i3: best_i3, best_axes = i3, (rows, cols)
    rows, cols = best_axes
    w3 = lt.warp(a3, rows, cols, order=0, fill=255)
    w4 = lt.warp(a4, rows, cols, order=0, fill=255)
    wc = lt.warp(ac, rows, cols, order=0, fill=255)
    rgb = np.stack([lt.warp(raw[c], rows, cols, order=1, fill=0.0) for c in range(3)], axis=-1)
    for c in range(3):
        nz = rgb[..., c][rgb[..., c] > 0]
        lo, hi = np.percentile(nz, [2, 98])
        rgb[..., c] = np.clip((rgb[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), dpi=300)
    axes[0].imshow(rgb)
    axes[0].contour(ref_pad.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.8)
    axes[0].set_title(f"{label} RGB\n(Cyan = Reference)", fontsize=8.5, fontweight="bold"); axes[0].axis("off")

    for ax, title, wm in zip(axes[1:], ["M-Base", "M-Phys-Strong", "M-Comm-HN (Screened)"], [w3, w4, wc]):
        bm = np.isin(wm, (1, 2))
        iou = (bm & ref_pad).sum() / max(1, (bm | ref_pad).sum())
        ax.imshow(PALETTE[np.clip(wm, 0, 5)])
        ax.contour(ref_pad.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.7)
        ax.set_title(f"{title}\nIoU = {iou:.4f}", fontsize=8.5, fontweight="bold"); ax.axis("off")

    legend_items = [
        Patch(facecolor=PALETTE[1]/255, label="Fresh burn"),
        Patch(facecolor=PALETTE[2]/255, label="Old burn"),
        Patch(facecolor=PALETTE[3]/255, edgecolor="gray", label="Cloud"),
        Patch(facecolor=PALETTE[4]/255, label="Shadow"),
        Patch(facecolor=PALETTE[5]/255, label="Water"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    out_png = f"results/grsl_exp3_figures/strip_{label}.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure -> {out_png}", flush=True)

print("\n=== 6. FULL EXP2 SUMMARY JSON ===")
print(Path("results/grsl_exp2_screened3/exp2_summary.json").read_text())
