"""GRSL Reviewer 2 Part 2:
  A. Objective physical TOA reflectance audit of IMH08 cloud pixels dropped by M-Phys-Strong (Obj. 1).
  B. 4-Fold Leave-One-Spacecraft-Out Commissioning Hard-Negative Adaptation (M-Comm-HN) (Obj. 2),
     evaluated identically via exact burnscar_app.py Myriad-IR pipeline on Tier 1, Tier 2, and Tier 3.
"""
import copy, glob, importlib.util, json, math, os, shutil, subprocess, sys, time, zipfile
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
OUT_MOD  = Path("models/onboard_tier2/grsl_comm_hn")
OUT_RES  = Path("results/grsl_comm_hn")
OUT_MOD.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

# ==============================================================================
# 1. LOAD ALL 5 LOOM v1 CHIPS WITH EXACT burnscar_app.py REGISTRATION & NORM
# ==============================================================================
print("=== 1. LOADING & REGISTERING LOOM v1 CHIPS (EXACT burnscar_app.py PARITY) ===", flush=True)
st = json.load(open(SETTINGS))
lib = ba.backend()
images, skipped, _ = ba.find_images("data/loom_v1", st, lib)

chips = []
for iid, layout, parts in images:
    img = ba.Image(iid, layout, parts, lib)
    if st.get("register", {}).get("enabled", True) and layout == "chips":
        img.shifts, img.profiles, _ = ba.band_offsets(img, st["register"])
    gain_1d, off_1d, _ = ba.calibration_of(img, st, None)
    gain = np.asarray(gain_1d, np.float32)[:, None, None]
    off  = np.asarray(off_1d,  np.float32)[:, None, None]
    nodata = img.nodata_values(st["nodata"])
    H, W = img.height, img.width
    C = len(img.parts)

    # Exact pass-1 Otsu joint p10-p90 stats
    pre_samples = []
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W]
        nod = np.zeros(blk.shape[1:], bool)
        for v in nodata:
            nod |= (blk == v).all(0)
        if img.last_pad is not None:
            nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        pre_samples.append(blk[:, ::8, ::8][:, ~nod[::8, ::8]])
    n_mu, n_sd, z_clip = ba._compute_joint_p10_p90_otsu(pre_samples, gain[:, 0, 0], off[:, 0, 0], st)

    # Exact pass-2 normalized float16 chip + calibrated reflectance subsample for cloud audit
    z_full = np.zeros((C, H, W), dtype=np.float16)
    val_full = np.zeros((H, W), dtype=bool)
    refl_ds = np.zeros((C, H // 4, W // 4), dtype=np.float32)  # 4x downsampled TOA reflectance for spectral audit
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W].astype(np.float32)
        nod = np.zeros((h, W), bool)
        for v in nodata:
            nod |= (blk == v).all(0)
        if img.last_pad is not None:
            nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        refl = blk * gain + off
        z = np.clip((refl - n_mu) / n_sd, -z_clip, z_clip)
        z[:, nod] = 0.0
        z_full[:, r0:r0+h, :] = z.astype(np.float16)
        val_full[r0:r0+h, :] = ~nod
        r_s = r0 // 4
        r_e = min(refl_ds.shape[1], (r0 + h) // 4)
        if r_e > r_s:
            refl_ds[:, r_s:r_e, :] = refl[:, :(r_e - r_s) * 4:4, :(refl_ds.shape[2] * 4):4]
    img.close()
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    sc = prod[:5]
    chips.append(dict(iid=iid, prod=prod, sc=sc, z=z_full, valid=val_full, refl_ds=refl_ds, H=H, W=W))
    print(f"  Loaded {iid:42s} | SC={sc} | shape=({C},{H},{W}) | valid={val_full.mean()*100:.1f}%", flush=True)

# ==============================================================================
# 2. OBJECTIVE SPECTRAL AUDIT OF IMH08 DROPPED CLOUDS (OBJECTION 1)
# ==============================================================================
print("\n=== 2. OBJECTIVE TOA REFLECTANCE AUDIT OF IMH08 DROPPED CLOUDS (OBJ. 1) ===", flush=True)
print("  Bands (0..6): B0=Blue, B1=Green, B2=Red, B3=RE1, B4=RE2, B5=RE3, B6=NIR (provisional TOA refl)")
v3_lmap  = {p.name: p for p in sorted(Path("results/v4_toa_eval/loom_v3").glob("*_classes.tif"))}
v4_lmap  = {p.name: p for p in sorted(Path("results/v4_toa_eval/loom_v4").glob("*_classes.tif"))}
v41_lmap = {p.name: p for p in sorted(Path("results/v4_1_eval/loom_v4_1").glob("*_classes.tif"))}

def find_chip_map(d, iid):
    # iid is like IMH08_..._chip-0; map name ends with _{iid}_classes.tif
    for k, p in d.items():
        if iid in k:
            return p
    return None

for ch in chips:
    if ch["sc"] != "IMH08":
        continue
    p3, p4 = find_chip_map(v3_lmap, ch["iid"]), find_chip_map(v4_lmap, ch["iid"])
    if not (p3 and p4):
        continue
    a3 = rasterio.open(p3).read(1)[::4, ::4][:ch["refl_ds"].shape[1], :ch["refl_ds"].shape[2]]
    a4 = rasterio.open(p4).read(1)[::4, ::4][:ch["refl_ds"].shape[1], :ch["refl_ds"].shape[2]]
    val = (a3 != 255) & (a4 != 255)
    r = ch["refl_ds"]
    vis = r[:3].mean(0)
    nir = r[6]
    # Flatness: std across RGB / mean RGB (clouds are spectrally flat white & bright)
    rgb_cv = r[:3].std(0) / np.maximum(vis, 1e-4)
    groups = [
        ("Agreed Cloud (v3=3 & v4=3)",      val & (a3 == 3) & (a4 == 3)),
        ("Dropped Cloud (v3=3 -> v4=clear)",val & (a3 == 3) & (a4 == 0)),
        ("Agreed Clear (v3=0 & v4=0)",      val & (a3 == 0) & (a4 == 0)),
        ("Agreed Water (v3=5 & v4=5)",      val & (a3 == 5) & (a4 == 5)),
    ]
    print(f"\n  Chip: {ch['iid']}")
    print(f"    {'Group':34s} | {'N(4x)':>8s} | {'Blue':>6s} {'Grn':>6s} {'Red':>6s} {'NIR':>6s} | {'VisMean':>7s} | {'RGB_CV':>6s} | {'Vis>0.25':>8s}")
    for gname, gm in groups:
        n = int(gm.sum())
        if n == 0:
            continue
        b0, b1, b2, b6 = [float(np.median(r[k][gm])) for k in (0, 1, 2, 6)]
        vm = float(np.median(vis[gm]))
        cv = float(np.median(rgb_cv[gm]))
        hi = 100.0 * float((vis[gm] > 0.25).mean())
        print(f"    {gname:34s} | {n:8,d} | {b0:6.3f} {b1:6.3f} {b2:6.3f} {b6:6.3f} | {vm:7.3f} | {cv:6.3f} | {hi:7.1f}%")

# ==============================================================================
# 3. PRE-MINE v3 FALSE-POSITIVE BURN COORDINATES ON EACH LOOM CHIP
# ==============================================================================
print("\n=== 3. MINING v3 TEACHER HARD-NEGATIVE COORDS PER SPACECRAFT ===", flush=True)
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
v3_teacher = runner.load_result(hits[0], device="cpu")
v3_teacher.load_state_dict(ckpt_meta["state"], strict=True)
v3_teacher = v3_teacher.to(device).eval()
for p in v3_teacher.parameters():
    p.requires_grad_(False)

for ch in chips:
    p3 = find_chip_map(v3_lmap, ch["iid"])
    a3 = rasterio.open(p3).read(1)
    fp_mask = np.isin(a3, (1, 2)) & ch["valid"]
    ys, xs = np.nonzero(fp_mask)
    # Keep up to 100k coordinates for fast O(1) hard-negative sampling
    if len(ys) > 100_000:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(ys), size=100_000, replace=False)
        ys, xs = ys[sel], xs[sel]
    ch["fp_ys"] = ys.astype(np.int32)
    ch["fp_xs"] = xs.astype(np.int32)
    print(f"  {ch['sc']} ({ch['iid'][-10:]}): {int(fp_mask.sum()):,} total v3 burn-FP px (indexed {len(ys):,})", flush=True)

# ==============================================================================
# 4. CLEAN v3-PARITY L1C BATCH PREP + HN PATCH SAMPLER
# ==============================================================================
scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
lut = torch.as_tensor(m_gentle.L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
q_levels = torch.tensor([m_gentle.P_LO / 100.0, m_gentle.P_HI / 100.0], device=device, dtype=torch.float32)

def prepare_v3_l1c_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc):
    """Exact M-Base (v3) clean scale-invariant L1C batch (NO destructive synthetic haze)."""
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    x = refl_i16.float() / m_gentle.P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == m_gentle.L.NODATA
    valid = (~nodata) & (x[:, 0] > 0)
    has_t = teacher_u8.ndim == 4

    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x, y, nodata, valid = [torch.rot90(t, k, (t.ndim - 2, t.ndim - 1)) for t in (x, y, nodata, valid)]
        if has_t:
            teacher_u8 = torch.rot90(teacher_u8, k, (2, 3))
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-1), y.flip(-1), nodata.flip(-1), valid.flip(-1)
        if has_t:
            teacher_u8 = teacher_u8.flip(-1)
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-2), y.flip(-2), nodata.flip(-2), valid.flip(-2)
        if has_t:
            teacher_u8 = teacher_u8.flip(-2)

    # Inter-band registration jitter matching v3 (65% batches, +-2 px)
    if torch.rand(1).item() < 0.65:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item())
            dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

    # Per-band gain/offset (scale-invariant) + tile/scene Otsu IQR blend + composition shift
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
    logp_t = (teacher_u8.float() * (-m_gentle.P.LOGP_MIN / 255.0) + m_gentle.P.LOGP_MIN) if has_t else None
    return z, y, logp_t

def sample_hn_batch(train_chips, batch_hn: int, rng: np.random.Generator, T: int = 256):
    """Sample fire-free onboard commissioning patches (60% hard-mined on v3 FPs, 40% uniform)."""
    zs = np.zeros((batch_hn, 7, T, T), dtype=np.float32)
    vs = np.zeros((batch_hn, T, T), dtype=bool)
    n_hard = int(round(batch_hn * 0.60))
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
        # D4 augmentation
        k = int(rng.integers(0, 4))
        if k:
            patch = np.rot90(patch, k, axes=(1, 2))
            vmask = np.rot90(vmask, k, axes=(0, 1))
        if rng.random() < 0.5:
            patch = patch[:, :, ::-1]
            vmask = vmask[:, ::-1]
        if rng.random() < 0.5:
            patch = patch[:, ::-1, :]
            vmask = vmask[::-1, :]
        # Mild radiometric jitter so adaptation generalizes across spacecraft
        sc_j = rng.uniform(0.94, 1.06, size=(7, 1, 1)).astype(np.float32)
        sh_j = rng.uniform(-0.08, 0.08, size=(7, 1, 1)).astype(np.float32)
        patch = np.clip(patch * sc_j + sh_j, -5.0, 5.0)
        patch[:, ~vmask] = 0.0
        zs[i] = patch
        vs[i] = vmask
    return torch.from_numpy(zs).to(device, non_blocking=True), torch.from_numpy(vs).to(device, non_blocking=True)

# ==============================================================================
# 5. TRAIN 4-FOLD LEAVE-ONE-SPACECRAFT-OUT M-Comm-HN MODELS (~3.5 MIN TOTAL)
# ==============================================================================
SC_FOLDS = ["IMH01", "IMH05", "IMH06", "IMH08"]
STEPS_PER_FOLD = 400
BATCH_L1C = 48
BATCH_HN  = 16
LR = 6.0e-5

train_loader = DataLoader(train_ds, batch_size=BATCH_L1C, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
loss_fn = m_gentle.SegLoss(dice_weight=1.0).to(device)
fold_xmls = {}

print(f"\n=== 4. TRAINING 4-FOLD LEAVE-ONE-SPACECRAFT-OUT M-Comm-HN ({STEPS_PER_FOLD} steps/fold) ===", flush=True)
t_all = time.time()
for fold_idx, holdout_sc in enumerate(SC_FOLDS):
    t0 = time.time()
    torch.manual_seed(100 + fold_idx)
    rng = np.random.default_rng(100 + fold_idx)
    tr_chips = [c for c in chips if c["sc"] != holdout_sc]

    model = runner.load_result(hits[0], device="cpu")
    model.load_state_dict(ckpt_meta["state"], strict=True)
    model = model.to(device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = m_gentle.warmup_cosine(opt, warmup_steps=40, total_steps=STEPS_PER_FOLD, floor=0.05)

    it = iter(train_loader)
    sup_acc = hn_acc = neg_acc = 0.0
    for step in range(1, STEPS_PER_FOLD + 1):
        try:
            refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc = next(it)
        except StopIteration:
            it = iter(train_loader)
            refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc = next(it)

        refl_i16   = refl_i16.to(device, non_blocking=True)
        msk_u8     = msk_u8.to(device, non_blocking=True)
        teacher_u8 = teacher_u8.to(device, non_blocking=True)
        mu_sc      = mu_sc.to(device, non_blocking=True)
        sd_sc      = sd_sc.to(device, non_blocking=True)

        # Supervised L1C branch (preserves Sites A-C burn recall & spectral boundaries)
        z_l1c, y_l1c, logp_t = prepare_v3_l1c_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc)
        z_hn, val_hn = sample_hn_batch(tr_chips, BATCH_HN, rng)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                t_logits_hn = v3_teacher(z_hn).float()
            p_t_hn = F.softmax(t_logits_hn, dim=1)
            # Build renormalized non-burn anchor target over {0:clear, 3:cloud, 4:shadow, 5:water}
            q_t = p_t_hn.clone()
            q_t[:, 1] = 0.0
            q_t[:, 2] = 0.0
            denom = q_t.sum(dim=1, keepdim=True)
            fallback = denom < 1e-4
            q_t = torch.where(fallback, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=device).view(1, 6, 1, 1), q_t / denom.clamp_min(1e-6))
            p_t_burn = p_t_hn[:, 1] + p_t_hn[:, 2]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits_l1c = model(z_l1c)
            logits_hn  = model(z_hn)

        # L1C supervised + KD loss
        l_sup = loss_fn(logits_l1c, y_l1c)
        val_l1c = y_l1c >= 0
        if logp_t is not None and val_l1c.any():
            kl_l1c = F.kl_div(F.log_softmax(logits_l1c.float(), dim=1), logp_t, log_target=True, reduction="none").sum(1)
            l_sup = l_sup + 0.50 * kl_l1c[val_l1c].mean()

        # Commissioning hard-negative loss: non-burn teacher anchor + focused negative-burn penalty
        logp_hn = F.log_softmax(logits_hn.float(), dim=1)
        p_hn    = logp_hn.exp()
        ce_anchor = -(q_t * logp_hn).sum(dim=1)
        p_burn_s  = (p_hn[:, 1] + p_hn[:, 2]).clamp(0.0, 1.0 - 1e-5)
        l_neg_px  = -torch.log(1.0 - p_burn_s)
        w_hard    = 1.0 + 3.0 * (p_t_burn > 0.10).float()

        nv = val_hn.float().sum().clamp_min(1.0)
        l_anchor = (ce_anchor * val_hn.float()).sum() / nv
        l_neg    = (w_hard * l_neg_px * val_hn.float()).sum() / nv
        l_hn     = 0.35 * l_anchor + 0.25 * l_neg

        loss = l_sup + l_hn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        sup_acc += float(l_sup.item())
        hn_acc  += float(l_anchor.item())
        neg_acc += float(l_neg.item())

    # Export Myriad-IR .xml/.bin
    name = f"comm_hn_drop_{holdout_sc}"
    _, rec = m_gentle.export_myriad_ir(model.state_dict(), ckpt_meta, CFG_PATH, OUT_MOD, name, dict(holdout_sc=holdout_sc, steps=STEPS_PER_FOLD))
    xml_path = str(OUT_MOD / name / f"{name}.xml")
    fold_xmls[holdout_sc] = xml_path
    print(f"  Fold drop-{holdout_sc} done in {time.time()-t0:.1f}s | L_sup={sup_acc/STEPS_PER_FOLD:.4f} L_anc={hn_acc/STEPS_PER_FOLD:.4f} L_neg={neg_acc/STEPS_PER_FOLD:.4f} | IR={xml_path}", flush=True)

print(f"Total 4-fold training + IR export time: {time.time()-t_all:.1f}s", flush=True)

# ==============================================================================
# 6. EVALUATE ALL 4 LOSO FOLDS THROUGH EXACT burnscar_app.py ON TIER 3 & TIER 2
# ==============================================================================
def run_app(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool = False):
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, APP,
        "--run_id", run_id,
        "--device", "0",
        "--cpu-threads", "8",
        "--model", model_xml,
        "--img-dir", img_dir,
        "--output-dir", str(out_dir),
        "--settings", SETTINGS,
        "--min-burn-px", "0",
        "--max-output-mb", "100000",
    ]
    if no_register:
        cmd.append("--no-register")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1000:], r.stderr[-1000:])
        raise RuntimeError(f"burnscar_app failed for {run_id}")
    zpaths = glob.glob(str(out_dir / "**/*.zip"), recursive=True)
    maps = {}
    with zipfile.ZipFile(zpaths[0]) as zf:
        sum_name = next(n for n in zf.namelist() if n.endswith("summary.json"))
        summary = json.loads(zf.read(sum_name))
        for rec in summary.get("images", []):
            mname = rec.get("map")
            if mname:
                member = next(x for x in zf.namelist() if x.endswith(mname))
                dst = out_dir / mname
                dst.write_bytes(zf.read(member))
                maps[rec["image"]] = dst
    return maps

print("\n=== 5. TIER 3 STRICT LEAVE-ONE-SPACECRAFT-OUT EVALUATION (EXACT burnscar_app.py) ===", flush=True)
# Run each fold ONLY on its held-out spacecraft's Loom folder!
loom_base = Path("data/loom_v1/heo-l1b_extracted/heo-l1b")
loso_loom_maps = {}
for sc in SC_FOLDS:
    sc_dir = next(loom_base.glob(f"{sc}*"))
    m = run_app(fold_xmls[sc], str(sc_dir), OUT_RES / f"loom_drop_{sc}", f"hn{sc[-2:]}", no_register=False)
    loso_loom_maps.update(m)

print(f"{'Loom Chip (Held-Out SC)':42s} | {'v3/v4/v41/CommHN Fresh%':>30s} | {'v3/v4/v41/CommHN TotB%':>30s} | {'v3/v4/v41/CommHN Cld%':>26s} | {'v3/CommHN Wat%':>15s}")
print("-" * 158)
for ch in chips:
    iid = ch["iid"]
    p3  = find_chip_map(v3_lmap, iid)
    p4  = find_chip_map(v4_lmap, iid)
    p41 = find_chip_map(v41_lmap, iid)
    phn = loso_loom_maps.get(iid)
    if phn is None:
        phn = next(v for k, v in loso_loom_maps.items() if iid in k or k in iid)
    arrs = [rasterio.open(p).read(1) for p in (p3, p4, p41, phn)]
    vals = [(a != 255) for a in arrs]
    ns   = [max(1, int(v.sum())) for v in vals]
    def p(i, c): return 100.0 * float(((arrs[i] == c) & vals[i]).sum()) / ns[i]
    def pb(i):   return 100.0 * float((np.isin(arrs[i], (1, 2)) & vals[i]).sum()) / ns[i]
    print(
        f"{iid[:42]:42s} | "
        f"{p(0,1):6.3f}/{p(1,1):6.3f}/{p(2,1):6.3f}/{p(3,1):6.3f}% | "
        f"{pb(0):6.3f}/{pb(1):6.3f}/{pb(2):6.3f}/{pb(3):6.3f}% | "
        f"{p(0,3):5.2f}/{p(1,3):5.2f}/{p(2,3):5.2f}/{p(3,3):5.2f}% | "
        f"{p(0,5):6.2f}/{p(3,5):6.2f}%"
    )

print("\n=== 6. TIER 2 SERCO GROUND L1B EVALUATION (ALL 4 LOSO FOLDS + BLOCK BOOTSTRAP vs v3) ===", flush=True)
serco_fold_dirs = {}
for sc in SC_FOLDS:
    d = OUT_RES / f"serco_drop_{sc}"
    run_app(fold_xmls[sc], "results/serco_130_vs_140/chips", d, f"s{sc[-2:]}", no_register=True)
    serco_fold_dirs[sc] = d

refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))

def find_serco_map(dirpath, scene):
    hits = sorted(Path(dirpath).glob(f"*{scene}*classes.tif"))
    return hits[0] if hits else None

def paired_bootstrap_vs_v3(b3, b_hn, ref, block=256, B=2000, seed=42):
    H, W = ref.shape
    i3_l, u3_l, ih_l, uh_l = [], [], [], []
    for r0 in range(0, H, block):
        for c0 in range(0, W, block):
            rf = ref[r0:r0+block, c0:c0+block]
            m3 = b3[r0:r0+block, c0:c0+block]
            mh = b_hn[r0:r0+block, c0:c0+block]
            if not (rf.any() or m3.any() or mh.any()):
                continue
            i3_l.append(int((m3 & rf).sum())); u3_l.append(int((m3 | rf).sum()))
            ih_l.append(int((mh & rf).sum())); uh_l.append(int((mh | rf).sum()))
    n_blk = len(i3_l)
    i3, u3 = np.array(i3_l, np.float64), np.array(u3_l, np.float64)
    ih, uh = np.array(ih_l, np.float64), np.array(uh_l, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(B, n_blk))
    s3 = i3[idx].sum(1) / np.maximum(1.0, u3[idx].sum(1))
    sh = ih[idx].sum(1) / np.maximum(1.0, uh[idx].sum(1))
    d = sh - s3
    p = min(1.0, 2.0 * min(float((d >= 0).mean()), float((d <= 0).mean())))
    return np.percentile(sh, [2.5, 97.5]), np.percentile(d, [2.5, 97.5]), p

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    sc_scene = scene[:5]
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls:
        continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc:
        continue
    a3 = rasterio.open(find_serco_map("results/serco_130_vs_140/run_v140", scene)).read(1)
    valid_full = int((a3 != 255).sum())
    fold_arrs = {sc: rasterio.open(find_serco_map(serco_fold_dirs[sc], scene)).read(1) for sc in SC_FOLDS}
    lat0, lon0 = rpc["LatOffset"], rpc["LonOffset"]
    for ref_p in refs:
        with rasterio.open(ref_p) as rds:
            b = rds.bounds
            if not (b.left - 0.15 <= lon0 <= b.right + 0.15 and b.bottom - 0.15 <= lat0 <= b.top + 0.15):
                continue
            ref_mask = (rds.read(1) == 1.0)
            H, W, T, crs = rds.height, rds.width, rds.transform, rds.crs
            pad = int(math.ceil(0.0025 / abs(T.a)))
            T_pad = T * Affine.translation(-pad, -pad)
            Hp, Wp = H + 2 * pad, W + 2 * pad
            ref_pad = np.zeros((Hp, Wp), dtype=bool)
            ref_pad[pad:pad + H, pad:pad + W] = ref_mask
            best_axes = None
            best_i3 = -1.0
            for axes in ("row=sample", "row=line"):
                rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
                if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5:
                    continue
                b3 = np.isin(lt.warp(a3, rows, cols, order=0, fill=255), (1, 2))
                i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
                if i3 > best_i3:
                    best_i3 = i3
                    best_axes = (rows, cols, b3)
            if best_axes is None:
                continue
            rows, cols, b3 = best_axes
            rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
            # Pick strict non-overlapping fold if scene's SC is in Loom, else report mean +- std across all 4 folds
            ious, full_bps, roi_bps = {}, {}, {}
            b_hns = {}
            for sc in SC_FOLDS:
                ah = fold_arrs[sc]
                bh = np.isin(lt.warp(ah, rows, cols, order=0, fill=255), (1, 2))
                b_hns[sc] = bh
                ious[sc] = float((bh & ref_pad).sum() / max(1, (bh | ref_pad).sum()))
                full_bps[sc] = int(np.isin(ah, (1, 2)).sum())
                roi_bps[sc]  = int(bh.sum())
            strict_sc = sc_scene if sc_scene in SC_FOLDS else "IMH08"
            mean_iou, std_iou = float(np.mean(list(ious.values()))), float(np.std(list(ious.values())))
            mean_fbp = float(np.mean(list(full_bps.values())))
            print(f"\nScene: {scene[:36]} ({sc_scene}) | Ref: {rname}")
            print(f"  Full-scene burn px: v3={int(np.isin(a3,(1,2)).sum()):,} ({100*np.isin(a3,(1,2)).sum()/valid_full:.3f}%) | CommHN 4-fold mean={mean_fbp:,.0f} ({100*mean_fbp/valid_full:.3f}%) | strict({strict_sc})={full_bps[strict_sc]:,} ({100*full_bps[strict_sc]/valid_full:.3f}%)")
            print(f"  ROI burn px       : v3={int(b3.sum()):,} | CommHN per-fold={roi_bps}")
            if best_i3 > 0.05:
                ci_h, ci_d, p_val = paired_bootstrap_vs_v3(b3, b_hns[strict_sc], ref_pad)
                print(f"  IoU: v3={best_i3:.4f} | CommHN 4-fold={mean_iou:.4f}±{std_iou:.4f} (folds: " + ", ".join(f"{k}:{v:.4f}" for k,v in ious.items()) + ")")
                print(f"  Strict fold (drop-{strict_sc}): IoU={ious[strict_sc]:.4f} [95% CI: {ci_h[0]:.4f}, {ci_h[1]:.4f}] | Delta={ious[strict_sc]-best_i3:+.4f} CI[{ci_d[0]:+.4f}, {ci_d[1]:+.4f}] p={p_val:.4f}")

# ==============================================================================
# 7. TIER 1 UNIFIED EVALUATION FOR M-Comm-HN (MEAN ACROSS 4 LOSO FOLDS)
# ==============================================================================
print("\n=== 7. TIER 1 BENCHMARK FOR M-Comm-HN (4-FOLD MEAN ON BOTH SUITES) ===", flush=True)
@torch.no_grad()
def eval_tier1(net, loader):
    stats = {k: {"fi": 0, "fu": 0, "bi": 0, "bu": 0} for k in ("clean", "l1b", "haze")}
    haze_fp = haze_nb = 0
    for batch in loader:
        z_c, z_l, z_h, y = batch[0], batch[1], batch[2], batch[3]
        y = y.to(device, non_blocking=True)
        valid = y >= 0
        gt_f = valid & (y == 1)
        gt_b = valid & ((y == 1) | (y == 2))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = {
                "clean": net(z_c.to(device, non_blocking=True)).float().argmax(1),
                "l1b":   net(z_l.to(device, non_blocking=True)).float().argmax(1),
                "haze":  net(z_h.to(device, non_blocking=True)).float().argmax(1),
            }
        for k, pr in preds.items():
            pr_f = valid & (pr == 1)
            pr_b = valid & ((pr == 1) | (pr == 2))
            stats[k]["fi"] += int((gt_f & pr_f).sum().item())
            stats[k]["fu"] += int((gt_f | pr_f).sum().item())
            stats[k]["bi"] += int((gt_b & pr_b).sum().item())
            stats[k]["bu"] += int((gt_b | pr_b).sum().item())
        nonburn = valid & ~gt_b
        pr_bh = valid & ((preds["haze"] == 1) | (preds["haze"] == 2))
        haze_fp += int((pr_bh & nonburn).sum().item())
        haze_nb += int(nonburn.sum().item())
    out = {}
    for k in ("clean", "l1b", "haze"):
        out[f"{k}_f"] = stats[k]["fi"] / max(1, stats[k]["fu"])
        out[f"{k}_b"] = stats[k]["bi"] / max(1, stats[k]["bu"])
    out["fpr"] = 100.0 * haze_fp / max(1, haze_nb)
    return out

suites = [
    ("Severe",          m_strong.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600)),
    ("Gentle-Rayleigh", m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600)),
]
for sname, ds in suites:
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    fold_res = []
    for sc in SC_FOLDS:
        pt = OUT_MOD / f"comm_hn_drop_{sc}" / f"comm_hn_drop_{sc}.pt"
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        net = runner.load_result(hits[0], device="cpu")
        net.load_state_dict(ck["state"], strict=True)
        fold_res.append(eval_tier1(net.to(device).eval(), loader))
    keys = ["clean_f", "l1b_f", "haze_f", "clean_b", "l1b_b", "haze_b", "fpr"]
    avg = {k: float(np.mean([r[k] for r in fold_res])) for k in keys}
    sd  = {k: float(np.std([r[k] for r in fold_res]))  for k in keys}
    print(f"  {sname:16s} | Cln(f)={avg['clean_f']:.4f}±{sd['clean_f']:.4f} L1B(f)={avg['l1b_f']:.4f}±{sd['l1b_f']:.4f} Haz(f)={avg['haze_f']:.4f}±{sd['haze_f']:.4f} | Cln(tot)={avg['clean_b']:.4f} L1B(tot)={avg['l1b_b']:.4f} Haz(tot)={avg['haze_b']:.4f} | HazeFP={avg['fpr']:.3f}±{sd['fpr']:.3f}%")
