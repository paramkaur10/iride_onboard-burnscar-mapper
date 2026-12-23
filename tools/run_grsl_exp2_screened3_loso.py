#!/usr/bin/env python3
"""Strict 3-Fold Screened LOSO (IMH01/Chip 1 permanently excluded from all folds) x 3 seeds."""
import glob, importlib.util, json, math, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

import l1b_l1c_test as lt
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
OUT_MOD  = Path("models/onboard_tier2/grsl_exp2_screened3")
OUT_RES  = Path("results/grsl_exp2_screened3")

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

print("=== 1. LOADING LOOM v1 CHIPS (EXCLUDING IMH01 FROM TRAINING) ===", flush=True)
st = json.load(open(SETTINGS))
lib = ba.backend()
images, _, _ = ba.find_images("data/loom_v1", st, lib)
v3_dir = Path("results/v4_toa_eval/loom_v3")

chips = []
for iid, layout, parts in images:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    sc, cid = prod[:5], iid.split("_")[-1]
    if sc == "IMH01":
        print(f"  [SCREENED OUT] {sc} {cid} permanently excluded from training", flush=True)
        continue
    img = ba.Image(iid, layout, parts, lib)
    if st.get("register", {}).get("enabled", True) and layout == "chips":
        img.shifts, img.profiles, _ = ba.band_offsets(img, st["register"])
    gain_1d, off_1d, _ = ba.calibration_of(img, st, None)
    gain = np.asarray(gain_1d, np.float32)[:, None, None]
    off  = np.asarray(off_1d,  np.float32)[:, None, None]
    nodata = img.nodata_values(st["nodata"])
    H, W, C = img.height, img.width, len(img.parts)

    pre = []
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W]
        nod = np.zeros(blk.shape[1:], bool)
        for v in nodata: nod |= (blk == v).all(0)
        if img.last_pad is not None: nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        pre.append(blk[:, ::8, ::8][:, ~nod[::8, ::8]])
    n_mu, n_sd, z_clip = ba._compute_joint_p10_p90_otsu(pre, gain[:, 0, 0], off[:, 0, 0], st)

    z_full = np.zeros((C, H, W), dtype=np.float16)
    val_full = np.zeros((H, W), dtype=bool)
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W].astype(np.float32)
        nod = np.zeros((h, W), bool)
        for v in nodata: nod |= (blk == v).all(0)
        if img.last_pad is not None: nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        z = np.clip(((blk * gain + off) - n_mu) / n_sd, -z_clip, z_clip)
        z[:, nod] = 0.0
        z_full[:, r0:r0+h, :] = z.astype(np.float16)
        val_full[r0:r0+h, :] = ~nod
    img.close()

    p3 = next(v3_dir.glob(f"*{sc}*{cid}_classes.tif"))
    a3 = rasterio.open(p3).read(1)
    ys, xs = np.nonzero(np.isin(a3, (1, 2)) & val_full)
    if len(ys) > 100_000:
        sel = np.random.default_rng(0).choice(len(ys), size=100_000, replace=False)
        ys, xs = ys[sel], xs[sel]
    chips.append(dict(iid=iid, prod=prod, sc=sc, cid=cid, z=z_full, valid=val_full, H=H, W=W,
                      fp_ys=ys.astype(np.int32), fp_xs=xs.astype(np.int32)))
    print(f"  [ELIGIBLE] {sc} {cid:7s} | valid={val_full.mean()*100:.1f}% | v3_burn_idx={len(ys):,}", flush=True)

ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
v3_teacher = runner.load_result(hits[0], device="cpu")
v3_teacher.load_state_dict(ckpt_meta["state"], strict=True)
v3_teacher = v3_teacher.to(device).eval()
for p in v3_teacher.parameters():
    p.requires_grad_(False)

scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
val_gentle_loader = DataLoader(m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
val_severe_loader = DataLoader(m_strong.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

lut = torch.as_tensor(m_gentle.L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
q_levels = torch.tensor([m_gentle.P_LO / 100.0, m_gentle.P_HI / 100.0], device=device, dtype=torch.float32)

@torch.no_grad()
def eval_clean_iou(net):
    net.eval()
    fi = fu = 0
    for z_c, _, _, y in val_gentle_loader:
        y = y.to(device, non_blocking=True)
        v = y >= 0; g = v & (y == 1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pr = net(z_c.to(device, non_blocking=True)).float().argmax(1)
        pf = v & (pr == 1)
        fi += int((g & pf).sum().item()); fu += int((g | pf).sum().item())
    net.train()
    return fi / max(1, fu)

def prepare_v3_l1c_batch(refl_i16, msk_u8, mu_sc, sd_sc):
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    x = refl_i16.float() / m_gentle.P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == m_gentle.L.NODATA
    valid = (~nodata) & (x[:, 0] > 0)
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x, y, nodata, valid = [torch.rot90(t, k, (t.ndim - 2, t.ndim - 1)) for t in (x, y, nodata, valid)]
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-1), y.flip(-1), nodata.flip(-1), valid.flip(-1)
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-2), y.flip(-2), nodata.flip(-2), valid.flip(-2)
    if torch.rand(1).item() < 0.65:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item())
            dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))
    sub = x[:, :, ::8, ::8].reshape(B, C, -1)
    vsub = valid[:, ::8, ::8].reshape(B, 1, -1)
    qs = torch.nanquantile(sub.masked_fill(~vsub, float("nan")), q_levels, dim=2)
    lo_tl, hi_tl = qs[0], qs[1]
    bad = torch.isnan(lo_tl) | torch.isnan(hi_tl) | ((hi_tl - lo_tl) < 1e-3)
    mu_tl = torch.where(bad, mu_sc, 0.5 * (lo_tl + hi_tl))
    sd_tl = torch.where(bad, sd_sc, ((hi_tl - lo_tl) / 2.563).clamp_min(1e-4))
    alpha_b = torch.rand(B, 1, device=dev) * 0.40
    mu = (1.0 - alpha_b) * mu_sc + alpha_b * mu_tl
    sd = ((1.0 - alpha_b) * sd_sc + alpha_b * sd_tl).clamp_min(1e-4)
    if torch.rand(1).item() < 0.75:
        glob_sd = torch.exp((torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 0.35)
        band_sd = torch.exp((torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.12)
        glob_mu = (torch.rand(B, 1, device=dev) * 0.85 - 0.30)
        band_mu = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.15
        mu = mu + (glob_mu + band_mu) * sd
        sd = (sd * glob_sd * band_sd).clamp_min(1e-4)
    z = ((x - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)).clamp(-m_gentle.Z_CLIP, m_gentle.Z_CLIP)
    z = z.masked_fill(nodata.unsqueeze(1), 0.0)
    return z, y

def sample_hn_batch(train_chips, batch_hn: int, rng: np.random.Generator, T: int = 256):
    zs = np.zeros((batch_hn, 7, T, T), dtype=np.float32)
    vs = np.zeros((batch_hn, T, T), dtype=bool)
    n_hard = batch_hn // 2
    fp_chips = [c for c in train_chips if len(c["fp_ys"]) > 0]
    for i in range(batch_hn):
        if i < n_hard and fp_chips:
            ch = fp_chips[int(rng.integers(0, len(fp_chips)))]
            j = int(rng.integers(0, len(ch["fp_ys"])))
            cy = int(ch["fp_ys"][j]) + int(rng.integers(-96, 97))
            cx = int(ch["fp_xs"][j]) + int(rng.integers(-96, 97))
            r0 = max(0, min(ch["H"] - T, cy - T // 2))
            c0 = max(0, min(ch["W"] - T, cx - T // 2))
        else:
            ch = train_chips[int(rng.integers(0, len(train_chips)))]
            r0 = int(rng.integers(0, ch["H"] - T + 1))
            c0 = int(rng.integers(0, ch["W"] - T + 1))
        patch = ch["z"][:, r0:r0+T, c0:c0+T].astype(np.float32)
        vmask = ch["valid"][r0:r0+T, c0:c0+T]
        k = int(rng.integers(0, 4))
        if k:
            patch = np.rot90(patch, k, axes=(1, 2)); vmask = np.rot90(vmask, k, axes=(0, 1))
        if rng.random() < 0.5:
            patch = patch[:, :, ::-1]; vmask = vmask[:, ::-1]
        if rng.random() < 0.5:
            patch = patch[:, ::-1, :]; vmask = vmask[::-1, :]
        sc_j = rng.uniform(0.95, 1.05, size=(7, 1, 1)).astype(np.float32)
        sh_j = rng.uniform(-0.06, 0.06, size=(7, 1, 1)).astype(np.float32)
        patch = np.clip(patch * sc_j + sh_j, -5.0, 5.0)
        patch[:, ~vmask] = 0.0
        zs[i] = patch; vs[i] = vmask
    return torch.from_numpy(zs).to(device, non_blocking=True), torch.from_numpy(vs).to(device, non_blocking=True)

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
        raise RuntimeError(f"burnscar_app failed for {run_id}: {r.stderr[-500:]}")
    zpaths = glob.glob(str(out_dir / "**/*.zip"), recursive=True)
    with zipfile.ZipFile(zpaths[0]) as zf:
        summary = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
        for rec in summary.get("images", []):
            mname = rec.get("map")
            if mname:
                (out_dir / mname).write_bytes(zf.read(next(x for x in zf.namelist() if x.endswith(mname))))

SC_FOLDS = ["IMH05", "IMH06", "IMH08"]
SEEDS = [42, 123, 777]
STEPS_PER_FOLD = 300
CKPT_STEPS = {150, 225, 300}
BATCH_L1C, BATCH_HN, LR = 48, 16, 4.0e-5
CLEAN_FLOOR = 0.580

train_loader = DataLoader(train_ds, batch_size=BATCH_L1C, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
fold_xmls = {sc: {} for sc in SC_FOLDS}

print(f"\n=== 2. TRAINING STRICT 3-FOLD SCREENED LOSO x {len(SEEDS)} SEEDS ===", flush=True)
for seed in SEEDS:
    for fold_idx, holdout_sc in enumerate(SC_FOLDS):
        t0 = time.time()
        torch.manual_seed(seed * 10 + fold_idx)
        rng = np.random.default_rng(seed * 10 + fold_idx)
        tr_chips = [c for c in chips if c["sc"] != holdout_sc]

        model = runner.load_result(hits[0], device="cpu")
        model.load_state_dict(ckpt_meta["state"], strict=True)
        model = model.to(device).train()

        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = m_gentle.warmup_cosine(opt, warmup_steps=30, total_steps=STEPS_PER_FOLD, floor=0.05)

        best_state = fallback_state = None
        best_step = fallback_step = 0
        best_clean = 0.0; fallback_clean = -1.0

        it = iter(train_loader)
        for step in range(1, STEPS_PER_FOLD + 1):
            try:
                refl_i16, msk_u8, _, mu_sc, sd_sc = next(it)
            except StopIteration:
                it = iter(train_loader)
                refl_i16, msk_u8, _, mu_sc, sd_sc = next(it)

            refl_i16 = refl_i16.to(device, non_blocking=True)
            msk_u8   = msk_u8.to(device, non_blocking=True)
            mu_sc    = mu_sc.to(device, non_blocking=True)
            sd_sc    = sd_sc.to(device, non_blocking=True)

            z_l1c, y_l1c = prepare_v3_l1c_batch(refl_i16, msk_u8, mu_sc, sd_sc)
            z_hn, val_hn = sample_hn_batch(tr_chips, BATCH_HN, rng)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    t_log_l1c = F.log_softmax(v3_teacher(z_l1c).float(), dim=1)
                    t_logits_hn = v3_teacher(z_hn).float()
                p_t_hn = F.softmax(t_logits_hn, dim=1)
                p_t_burn = p_t_hn[:, 1] + p_t_hn[:, 2]
                q_t = p_t_hn.clone()
                q_t[:, 1] = 0.0; q_t[:, 2] = 0.0
                denom = q_t.sum(dim=1, keepdim=True)
                q_t = torch.where(denom < 1e-4, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=device).view(1, 6, 1, 1), q_t / denom.clamp_min(1e-6))

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits_l1c = model(z_l1c)
                logits_hn  = model(z_hn)

            val_l1c = y_l1c >= 0
            if val_l1c.any():
                y_ce = torch.where(val_l1c, y_l1c, torch.full_like(y_l1c, -100))
                l_ce = F.cross_entropy(logits_l1c.float(), y_ce, ignore_index=-100)
                l_kl = F.kl_div(F.log_softmax(logits_l1c.float(), dim=1), t_log_l1c, log_target=True, reduction="none").sum(1)[val_l1c].mean()
                # Clear-land L1C non-burn regularizer to suppress Site B pre-fire dark-soil FPs
                p_l1c = F.softmax(logits_l1c.float(), dim=1)
                clear_land = val_l1c & (y_l1c == 0)
                if clear_land.any():
                    pb_cl = (p_l1c[:, 1] + p_l1c[:, 2])[clear_land].clamp(0.0, 1.0 - 1e-5)
                    l_clear_fp = (-torch.log(1.0 - pb_cl)).mean()
                else:
                    l_clear_fp = torch.tensor(0.0, device=device)
                l_sup = 0.25 * l_ce + 1.0 * l_kl + 0.08 * l_clear_fp
            else:
                l_sup = torch.tensor(0.0, device=device)

            logp_hn = F.log_softmax(logits_hn.float(), dim=1)
            p_hn = logp_hn.exp()
            ce_anchor = -(q_t * logp_hn).sum(dim=1)
            p_burn_s = (p_hn[:, 1] + p_hn[:, 2]).clamp(0.0, 1.0 - 1e-5)
            l_neg_px = -torch.log(1.0 - p_burn_s)
            w_hard = 1.0 + 1.5 * (p_t_burn > 0.15).float()

            nv = val_hn.float().sum().clamp_min(1.0)
            l_anchor = (ce_anchor * val_hn.float()).sum() / nv
            l_neg    = (w_hard * l_neg_px * val_hn.float()).sum() / nv
            loss = l_sup + 0.25 * l_anchor + 0.12 * l_neg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if step in CKPT_STEPS:
                cln = eval_clean_iou(model)
                st_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if cln > fallback_clean:
                    fallback_clean, fallback_step, fallback_state = cln, step, st_cpu
                if cln >= CLEAN_FLOOR:
                    best_clean, best_step, best_state = cln, step, st_cpu

        if best_state is None:
            best_state, best_step, best_clean = fallback_state, fallback_step, fallback_clean

        name = f"scr3_drop_{holdout_sc}_s{seed}"
        m_gentle.export_myriad_ir(best_state, ckpt_meta, CFG_PATH, OUT_MOD, name,
                                  dict(holdout_sc=holdout_sc, seed=seed, selected_step=best_step, val_clean_f=best_clean))
        fold_xmls[holdout_sc][seed] = str(OUT_MOD / name / f"{name}.xml")
        print(f"  seed={seed} drop-{holdout_sc}: step={best_step} Clean(f)={best_clean:.4f} ({time.time()-t0:.1f}s)", flush=True)

print("\n=== 3. EVALUATING ALL 9 CHECKPOINTS ON TIER 3 (LOOM v1) & TIER 2 (SERCO L1B) ===", flush=True)
loom_dirs = {sc: {} for sc in SC_FOLDS}
serco_dirs = {sc: {} for sc in SC_FOLDS}
for sc in SC_FOLDS:
    for seed in SEEDS:
        ld = OUT_RES / f"loom_drop_{sc}_s{seed}"
        sd = OUT_RES / f"serco_drop_{sc}_s{seed}"
        run_app(fold_xmls[sc][seed], "data/loom_v1", ld, f"l{sc[-2:]}{seed}", no_register=False)
        run_app(fold_xmls[sc][seed], "results/serco_130_vs_140/chips", sd, f"s{sc[-2:]}{seed}", no_register=True)
        loom_dirs[sc][seed] = ld
        serco_dirs[sc][seed] = sd

# Tier 3 Loom v1 summary (including held-out IMH01 and strict unseen holdout_sc)
t3_summary = {}
for p3 in sorted(v3_dir.glob("*_classes.tif")):
    idx = p3.name.find("IMH")
    key = p3.name[idx:].replace("_classes.tif", "")
    sc_chip = key[:5]
    a3 = rasterio.open(p3).read(1)
    v3 = (a3 != 255)
    n3 = max(1, int(v3.sum()))
    v3_fb = 100.0 * float(((a3 == 1) & v3).sum()) / n3
    v3_tb = 100.0 * float((np.isin(a3, (1, 2)) & v3).sum()) / n3
    v3_cl = 100.0 * float(((a3 == 3) & v3).sum()) / n3

    all_fb, all_tb, all_cl = [], [], []
    strict_fb, strict_tb, strict_cl = [], [], []
    for sc in SC_FOLDS:
        for seed in SEEDS:
            ah = rasterio.open(next(loom_dirs[sc][seed].glob(f"*{key}*_classes.tif"))).read(1)
            vh = (ah != 255)
            nh = max(1, int(vh.sum()))
            fb = 100.0 * float(((ah == 1) & vh).sum()) / nh
            tb = 100.0 * float((np.isin(ah, (1, 2)) & vh).sum()) / nh
            cl = 100.0 * float(((ah == 3) & vh).sum()) / nh
            all_fb.append(fb); all_tb.append(tb); all_cl.append(cl)
            if sc == sc_chip or sc_chip == "IMH01":
                strict_fb.append(fb); strict_tb.append(tb); strict_cl.append(cl)
    t3_summary[key] = {
        "v3_fresh_pct": round(v3_fb, 3), "v3_tot_pct": round(v3_tb, 3), "v3_cloud_pct": round(v3_cl, 2),
        "all9_tot_mean": round(float(np.mean(all_tb)), 3), "all9_tot_sd": round(float(np.std(all_tb)), 3),
        "all9_cloud_mean": round(float(np.mean(all_cl)), 2),
        "strict_tot_mean": round(float(np.mean(strict_tb)), 3), "strict_tot_sd": round(float(np.std(strict_tb)), 3),
        "strict_cloud_mean": round(float(np.mean(strict_cl)), 2),
    }
    r = t3_summary[key]
    print(f"  [Tier3] {key[:28]:28s} | v3 Tot={r['v3_tot_pct']:.3f}% Cld={r['v3_cloud_pct']:.2f}% | All9 Tot={r['all9_tot_mean']:.3f}±{r['all9_tot_sd']:.3f}% Cld={r['all9_cloud_mean']:.2f}% | UnseenSC Tot={r['strict_tot_mean']:.3f}±{r['strict_tot_sd']:.3f}% Cld={r['strict_cloud_mean']:.2f}%", flush=True)

# Tier 2 Serco L1B summary
refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))
t2_summary = {}

def find_s(d, scene):
    return sorted(Path(d).glob(f"*{scene}*classes.tif"))[0]

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    sc_s = scene[:5]
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls: continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    a3 = rasterio.open(find_s("results/serco_130_vs_140/run_v140", scene)).read(1)
    vf = int((a3 != 255).sum())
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
                    best_i3, best_axes = i3, (rows, cols, b3)
            if not best_axes:
                continue
            rows, cols, b3 = best_axes
            rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
            skey = f"{scene[:25]}__{rname}"
            all_iou, all_roi_px, all_full_px = [], [], []
            strict_iou, strict_roi_px = [], []
            for sc in SC_FOLDS:
                for seed in SEEDS:
                    ah = rasterio.open(find_s(serco_dirs[sc][seed], scene)).read(1)
                    bh = np.isin(lt.warp(ah, rows, cols, order=0, fill=255), (1, 2))
                    iou = float((bh & ref_pad).sum() / max(1, (bh | ref_pad).sum()))
                    all_iou.append(iou)
                    all_roi_px.append(int(bh.sum()))
                    all_full_px.append(int(np.isin(ah, (1, 2)).sum()))
                    if sc == sc_s or sc_s not in SC_FOLDS:
                        strict_iou.append(iou)
                        strict_roi_px.append(int(bh.sum()))
            t2_summary[skey] = {
                "v3_roi_iou": round(float(best_i3), 4),
                "v3_roi_px": int(b3.sum()),
                "v3_full_pct": round(100.0 * float(np.isin(a3, (1, 2)).sum()) / max(1, vf), 3),
                "all9_iou_mean": round(float(np.mean(all_iou)), 4),
                "all9_iou_sd": round(float(np.std(all_iou)), 4),
                "all9_roi_px_mean": round(float(np.mean(all_roi_px)), 1),
                "all9_full_pct_mean": round(100.0 * float(np.mean(all_full_px)) / max(1, vf), 3),
                "strict_iou_mean": round(float(np.mean(strict_iou)), 4),
                "strict_iou_sd": round(float(np.std(strict_iou)), 4),
                "strict_roi_px_mean": round(float(np.mean(strict_roi_px)), 1),
            }
            r = t2_summary[skey]
            print(f"  [Tier2] {skey:40s} | v3 IoU={r['v3_roi_iou']:.4f} (ROIpx={r['v3_roi_px']:,}) | All9 IoU={r['all9_iou_mean']:.4f}±{r['all9_iou_sd']:.4f} (ROIpx={r['all9_roi_px_mean']:,.0f}) | Strict IoU={r['strict_iou_mean']:.4f}±{r['strict_iou_sd']:.4f} (ROIpx={r['strict_roi_px_mean']:,.0f})", flush=True)

# Tier 1 summary across all 9 models
@torch.no_grad()
def eval_t1(net, loader):
    stats = {k: {"fi": 0, "fu": 0, "bi": 0, "bu": 0} for k in ("clean", "l1b", "haze")}
    fp = nb = 0
    for zc, zl, zh, y in loader:
        y = y.to(device, non_blocking=True); v = y >= 0
        gf = v & (y == 1); gb = v & ((y == 1) | (y == 2))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = {"clean": net(zc.to(device)).float().argmax(1),
                     "l1b":   net(zl.to(device)).float().argmax(1),
                     "haze":  net(zh.to(device)).float().argmax(1)}
        for k, pr in preds.items():
            pf = v & (pr == 1); pb = v & ((pr == 1) | (pr == 2))
            stats[k]["fi"] += int((gf & pf).sum()); stats[k]["fu"] += int((gf | pf).sum())
            stats[k]["bi"] += int((gb & pb).sum()); stats[k]["bu"] += int((gb | pb).sum())
        fp += int((v & ~gb & ((preds["haze"] == 1) | (preds["haze"] == 2))).sum())
        nb += int((v & ~gb).sum())
    out = {f"{k}_f": stats[k]["fi"]/max(1, stats[k]["fu"]) for k in ("clean","l1b","haze")}
    out.update({f"{k}_b": stats[k]["bi"]/max(1, stats[k]["bu"]) for k in ("clean","l1b","haze")})
    out["fpr"] = 100.0 * fp / max(1, nb)
    return out

t1_summary = {}
for sname, loader in [("Severe", val_severe_loader), ("Gentle-Rayleigh", val_gentle_loader)]:
    fres = []
    for sc in SC_FOLDS:
        for seed in SEEDS:
            name = f"scr3_drop_{sc}_s{seed}"
            ck = torch.load(OUT_MOD / name / f"{name}.pt", map_location="cpu", weights_only=False)
            net = runner.load_result(hits[0], device="cpu"); net.load_state_dict(ck["state"])
            fres.append(eval_t1(net.to(device).eval(), loader))
    ks = ["clean_f", "l1b_f", "haze_f", "clean_b", "l1b_b", "haze_b", "fpr"]
    avg = {k: round(float(np.mean([r[k] for r in fres])), 4) for k in ks}
    sd  = {k: round(float(np.std([r[k] for r in fres])), 4)  for k in ks}
    t1_summary[sname] = {"mean": avg, "sd": sd}
    print(f"  [Tier1] {sname:16s} | Cln(f)={avg['clean_f']:.4f}±{sd['clean_f']:.4f} L1B(f)={avg['l1b_f']:.4f}±{sd['l1b_f']:.4f} Haz(f)={avg['haze_f']:.4f}±{sd['haze_f']:.4f} | HazeFP={avg['fpr']:.3f}±{sd['fpr']:.3f}%", flush=True)

Path("results/grsl_exp2_screened3/exp2_summary.json").write_text(json.dumps({"tier1": t1_summary, "tier2": t2_summary, "tier3": t3_summary}, indent=2))
print("Saved -> results/grsl_exp2_screened3/exp2_summary.json", flush=True)
