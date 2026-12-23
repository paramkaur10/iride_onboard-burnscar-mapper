"""Stabilized, L1C-Guardrailed 4-Fold Leave-One-Spacecraft-Out M-Comm-HN:
  - Balanced HN loss (0.15 L_anchor + 0.06 L_neg) with high-confidence protection (p_t_burn < 0.85)
    so unscreened commissioning chips with potential real burns do not erode burn recall.
  - Strictly leakage-free checkpoint selection using ONLY Tier 1 L1C Clean IoU >= 0.595.
  - Collision-free Tier 3 (all 5 Loom v1 chips), Tier 2 (all 6 Serco L1B scenes + bootstrap CIs),
    and Tier 1 (Severe & Gentle-Rayleigh suites) via exact burnscar_app.py Myriad-IR pipeline.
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
OUT_MOD  = Path("models/onboard_tier2/grsl_comm_hn_v2")
OUT_RES  = Path("results/grsl_comm_hn_v2")
OUT_MOD.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

# 1. Load & register all 5 Loom v1 chips with exact burnscar_app.py parity
print("=== 1. LOADING & REGISTERING ALL 5 LOOM v1 CHIPS ===", flush=True)
st = json.load(open(SETTINGS))
lib = ba.backend()
images, _, _ = ba.find_images("data/loom_v1", st, lib)
v3_dir  = Path("results/v4_toa_eval/loom_v3")
v4_dir  = Path("results/v4_toa_eval/loom_v4")
v41_dir = Path("results/v4_1_eval/loom_v4_1")

chips = []
for iid, layout, parts in images:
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
        for v in nodata:
            nod |= (blk == v).all(0)
        if img.last_pad is not None:
            nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        pre.append(blk[:, ::8, ::8][:, ~nod[::8, ::8]])
    n_mu, n_sd, z_clip = ba._compute_joint_p10_p90_otsu(pre, gain[:, 0, 0], off[:, 0, 0], st)

    z_full = np.zeros((C, H, W), dtype=np.float16)
    val_full = np.zeros((H, W), dtype=bool)
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W].astype(np.float32)
        nod = np.zeros((h, W), bool)
        for v in nodata:
            nod |= (blk == v).all(0)
        if img.last_pad is not None:
            nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        z = np.clip(((blk * gain + off) - n_mu) / n_sd, -z_clip, z_clip)
        z[:, nod] = 0.0
        z_full[:, r0:r0+h, :] = z.astype(np.float16)
        val_full[r0:r0+h, :] = ~nod
    img.close()
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    sc = prod[:5]
    cid = iid.split("_")[-1]  # e.g. chip-0, chip-1, chip-6, chip-10
    p3 = next(v3_dir.glob(f"*{sc}*{cid}_classes.tif"))
    a3 = rasterio.open(p3).read(1)
    ys, xs = np.nonzero(np.isin(a3, (1, 2)) & val_full)
    if len(ys) > 100_000:
        sel = np.random.default_rng(0).choice(len(ys), size=100_000, replace=False)
        ys, xs = ys[sel], xs[sel]
    chips.append(dict(iid=iid, prod=prod, sc=sc, cid=cid, z=z_full, valid=val_full, H=H, W=W,
                      fp_ys=ys.astype(np.int32), fp_xs=xs.astype(np.int32)))
    print(f"  {sc} {cid:7s} | valid={val_full.mean()*100:.1f}% | v3_burn_idx={len(ys):,}", flush=True)

# 2. Setup teacher, L1C dataset, and Tier 1 Clean guardrail loader
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
v3_teacher = runner.load_result(hits[0], device="cpu")
v3_teacher.load_state_dict(ckpt_meta["state"], strict=True)
v3_teacher = v3_teacher.to(device).eval()
for p in v3_teacher.parameters():
    p.requires_grad_(False)

scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
val_gentle_ds = m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600)
val_severe_ds = m_strong.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600)
val_gentle_loader = DataLoader(val_gentle_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
val_severe_loader = DataLoader(val_severe_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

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

def prepare_v3_l1c_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc):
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
    logp_t = (teacher_u8.float() * (-m_gentle.P.LOGP_MIN / 255.0) + m_gentle.P.LOGP_MIN) if has_t else None
    return z, y, logp_t

def sample_hn_batch(train_chips, batch_hn: int, rng: np.random.Generator, T: int = 256):
    """35% hard-mined on v3 FPs, 65% uniform across training spacecraft."""
    zs = np.zeros((batch_hn, 7, T, T), dtype=np.float32)
    vs = np.zeros((batch_hn, T, T), dtype=bool)
    n_hard = int(round(batch_hn * 0.35))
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

# 3. Train 4-Fold LOSO M-Comm-HN (Guardrailed)
SC_FOLDS = ["IMH01", "IMH05", "IMH06", "IMH08"]
STEPS_PER_FOLD = 350
CKPT_STEPS = {150, 250, 350}
BATCH_L1C, BATCH_HN, LR = 48, 16, 3.0e-5
CLEAN_FLOOR = 0.595

train_loader = DataLoader(train_ds, batch_size=BATCH_L1C, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
loss_fn = m_gentle.SegLoss(dice_weight=1.0).to(device)
fold_xmls = {}

print(f"\n=== 2. TRAINING GUARDRAILED 4-FOLD LOSO M-Comm-HN ({STEPS_PER_FOLD} steps/fold, lr={LR}) ===", flush=True)
for fold_idx, holdout_sc in enumerate(SC_FOLDS):
    t0 = time.time()
    torch.manual_seed(200 + fold_idx)
    rng = np.random.default_rng(200 + fold_idx)
    tr_chips = [c for c in chips if c["sc"] != holdout_sc]

    model = runner.load_result(hits[0], device="cpu")
    model.load_state_dict(ckpt_meta["state"], strict=True)
    model = model.to(device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = m_gentle.warmup_cosine(opt, warmup_steps=35, total_steps=STEPS_PER_FOLD, floor=0.05)

    best_state = None
    best_step, best_clean = 0, 0.0
    fallback_state, fallback_step, fallback_clean = None, 0, -1.0

    it = iter(train_loader)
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

        z_l1c, y_l1c, logp_t = prepare_v3_l1c_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc)
        z_hn, val_hn = sample_hn_batch(tr_chips, BATCH_HN, rng)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                t_logits_hn = v3_teacher(z_hn).float()
            p_t_hn = F.softmax(t_logits_hn, dim=1)
            p_t_burn = p_t_hn[:, 1] + p_t_hn[:, 2]
            # Protect very high-confidence teacher burn detections (p_t_burn >= 0.85) on unscreened chips
            safe_hn = val_hn & (p_t_burn < 0.85)
            q_t = p_t_hn.clone()
            q_t[:, 1] = 0.0; q_t[:, 2] = 0.0
            denom = q_t.sum(dim=1, keepdim=True)
            q_t = torch.where(denom < 1e-4, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=device).view(1, 6, 1, 1), q_t / denom.clamp_min(1e-6))

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits_l1c = model(z_l1c)
            logits_hn  = model(z_hn)

        l_sup = loss_fn(logits_l1c, y_l1c)
        val_l1c = y_l1c >= 0
        if logp_t is not None and val_l1c.any():
            kl_l1c = F.kl_div(F.log_softmax(logits_l1c.float(), dim=1), logp_t, log_target=True, reduction="none").sum(1)
            l_sup = l_sup + 0.60 * kl_l1c[val_l1c].mean()

        logp_hn = F.log_softmax(logits_hn.float(), dim=1)
        p_hn = logp_hn.exp()
        ce_anchor = -(q_t * logp_hn).sum(dim=1)
        p_burn_s = (p_hn[:, 1] + p_hn[:, 2]).clamp(0.0, 1.0 - 1e-5)
        l_neg_px = -torch.log(1.0 - p_burn_s)

        ns = safe_hn.float().sum().clamp_min(1.0)
        l_anchor = (ce_anchor * safe_hn.float()).sum() / ns
        l_neg    = (l_neg_px * safe_hn.float()).sum() / ns
        loss = l_sup + 0.15 * l_anchor + 0.06 * l_neg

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
            print(f"    drop-{holdout_sc} step {step:3d}: L1C Clean(f)={cln:.4f}", flush=True)

    if best_state is None:
        best_state, best_step, best_clean = fallback_state, fallback_step, fallback_clean

    name = f"comm_hn_v2_drop_{holdout_sc}"
    m_gentle.export_myriad_ir(best_state, ckpt_meta, CFG_PATH, OUT_MOD, name,
                              dict(holdout_sc=holdout_sc, selected_step=best_step, val_clean_f=best_clean))
    fold_xmls[holdout_sc] = str(OUT_MOD / name / f"{name}.xml")
    print(f"  -> Fold drop-{holdout_sc} selected step={best_step} (Clean={best_clean:.4f}) in {time.time()-t0:.1f}s", flush=True)

# 4. Run exact burnscar_app.py on Tier 3 (held-out SC) & Tier 2 (all 6 Serco scenes)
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
        print(r.stdout[-800:], r.stderr[-800:])
        raise RuntimeError(f"burnscar_app failed for {run_id}")
    zpaths = glob.glob(str(out_dir / "**/*.zip"), recursive=True)
    with zipfile.ZipFile(zpaths[0]) as zf:
        summary = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
        for rec in summary.get("images", []):
            mname = rec.get("map")
            if mname:
                (out_dir / mname).write_bytes(zf.read(next(x for x in zf.namelist() if x.endswith(mname))))

print("\n=== 3. TIER 3 STRICT LEAVE-ONE-SPACECRAFT-OUT (COLLISION-FREE) ===", flush=True)
loom_base = Path("data/loom_v1/heo-l1b_extracted/heo-l1b")
for sc in SC_FOLDS:
    sc_dir = next(loom_base.glob(f"{sc}*"))
    run_app(fold_xmls[sc], str(sc_dir), OUT_RES / f"loom_drop_{sc}", f"h2{sc[-2:]}", no_register=False)

print(f"{'Chip':16s} | {'v3/v4/v41/CommHN Fresh%':>30s} | {'v3/v4/v41/CommHN TotB%':>30s} | {'v3/v4/v41/CommHN Cld%':>26s} | {'v3/CommHN Wat%':>15s}")
print("-" * 130)
for ch in chips:
    sc, cid = ch["sc"], ch["cid"]
    p3  = next(v3_dir.glob(f"*{sc}*{cid}_classes.tif"))
    p4  = next(v4_dir.glob(f"*{sc}*{cid}_classes.tif"))
    p41 = next(v41_dir.glob(f"*{sc}*{cid}_classes.tif"))
    phn = next((OUT_RES / f"loom_drop_{sc}").glob(f"*{cid}_classes.tif"))
    arrs = [rasterio.open(p).read(1) for p in (p3, p4, p41, phn)]
    vals = [(a != 255) for a in arrs]
    ns   = [max(1, int(v.sum())) for v in vals]
    def p(i, c): return 100.0 * float(((arrs[i] == c) & vals[i]).sum()) / ns[i]
    def pb(i):   return 100.0 * float((np.isin(arrs[i], (1, 2)) & vals[i]).sum()) / ns[i]
    print(f"{sc+' '+cid:16s} | {p(0,1):6.3f}/{p(1,1):6.3f}/{p(2,1):6.3f}/{p(3,1):6.3f}% | {pb(0):6.3f}/{pb(1):6.3f}/{pb(2):6.3f}/{pb(3):6.3f}% | {p(0,3):5.2f}/{p(1,3):5.2f}/{p(2,3):5.2f}/{p(3,3):5.2f}% | {p(0,5):6.2f}/{p(3,5):6.2f}%")

print("\n=== 4. TIER 2 SERCO GROUND L1B (ALL 4 LOSO FOLDS + BLOCK BOOTSTRAP vs v3) ===", flush=True)
serco_dirs = {}
for sc in SC_FOLDS:
    d = OUT_RES / f"serco_drop_{sc}"
    run_app(fold_xmls[sc], "results/serco_130_vs_140/chips", d, f"t2{sc[-2:]}", no_register=True)
    serco_dirs[sc] = d

refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))

def find_s(d, scene):
    return sorted(Path(d).glob(f"*{scene}*classes.tif"))[0]

def paired_bs(b3, bh, ref, block=256, B=2000, seed=42):
    H, W = ref.shape
    i3_l, u3_l, ih_l, uh_l = [], [], [], []
    for r0 in range(0, H, block):
        for c0 in range(0, W, block):
            rf = ref[r0:r0+block, c0:c0+block]
            m3 = b3[r0:r0+block, c0:c0+block]; mh = bh[r0:r0+block, c0:c0+block]
            if not (rf.any() or m3.any() or mh.any()):
                continue
            i3_l.append(int((m3 & rf).sum())); u3_l.append(int((m3 | rf).sum()))
            ih_l.append(int((mh & rf).sum())); uh_l.append(int((mh | rf).sum()))
    n = len(i3_l)
    i3, u3 = np.array(i3_l, np.float64), np.array(u3_l, np.float64)
    ih, uh = np.array(ih_l, np.float64), np.array(uh_l, np.float64)
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    s3 = i3[idx].sum(1) / np.maximum(1.0, u3[idx].sum(1))
    sh = ih[idx].sum(1) / np.maximum(1.0, uh[idx].sum(1))
    d = sh - s3
    p = min(1.0, 2.0 * min(float((d >= 0).mean()), float((d <= 0).mean())))
    return np.percentile(sh, [2.5, 97.5]), np.percentile(d, [2.5, 97.5]), p

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    sc_s = scene[:5]
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls:
        continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc:
        continue
    a3 = rasterio.open(find_s("results/serco_130_vs_140/run_v140", scene)).read(1)
    vf = int((a3 != 255).sum())
    farrs = {sc: rasterio.open(find_s(serco_dirs[sc], scene)).read(1) for sc in SC_FOLDS}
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
            ious, fbps, rbps, bhns = {}, {}, {}, {}
            for sc in SC_FOLDS:
                ah = farrs[sc]
                bh = np.isin(lt.warp(ah, rows, cols, order=0, fill=255), (1, 2))
                bhns[sc] = bh
                ious[sc] = float((bh & ref_pad).sum() / max(1, (bh | ref_pad).sum()))
                fbps[sc] = int(np.isin(ah, (1, 2)).sum())
                rbps[sc] = int(bh.sum())
            strict_sc = sc_s if sc_s in SC_FOLDS else "IMH08"
            m_fbp = float(np.mean(list(fbps.values())))
            print(f"\nScene: {scene[:36]} ({sc_s}) | Ref: {rname}")
            print(f"  Full-scene burn: v3={int(np.isin(a3,(1,2)).sum()):,} ({100*np.isin(a3,(1,2)).sum()/vf:.3f}%) | 4-fold mean={m_fbp:,.0f} ({100*m_fbp/vf:.3f}%) | strict({strict_sc})={fbps[strict_sc]:,} ({100*fbps[strict_sc]/vf:.3f}%)")
            print(f"  ROI burn px    : v3={int(b3.sum()):,} | folds={rbps}")
            if best_i3 > 0.05:
                ci_h, ci_d, pv = paired_bs(b3, bhns[strict_sc], ref_pad)
                print(f"  IoU: v3={best_i3:.4f} | 4-fold={np.mean(list(ious.values())):.4f}±{np.std(list(ious.values())):.4f} (" + ", ".join(f"{k}:{v:.4f}" for k,v in ious.items()) + ")")
                print(f"  Strict(drop-{strict_sc}): IoU={ious[strict_sc]:.4f} [95% CI: {ci_h[0]:.4f}, {ci_h[1]:.4f}] | Delta={ious[strict_sc]-best_i3:+.4f} CI[{ci_d[0]:+.4f}, {ci_d[1]:+.4f}] p={pv:.4f}")

# 5. Tier 1 Unified Benchmark for Guardrailed M-Comm-HN (4-Fold Mean ± SD)
print("\n=== 5. TIER 1 BENCHMARK FOR GUARDRAILED M-Comm-HN (4-FOLD MEAN ± SD) ===", flush=True)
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

for sname, loader in [("Severe", val_severe_loader), ("Gentle-Rayleigh", val_gentle_loader)]:
    fres = []
    for sc in SC_FOLDS:
        ck = torch.load(OUT_MOD / f"comm_hn_v2_drop_{sc}" / f"comm_hn_v2_drop_{sc}.pt", map_location="cpu", weights_only=False)
        net = runner.load_result(hits[0], device="cpu"); net.load_state_dict(ck["state"])
        fres.append(eval_t1(net.to(device).eval(), loader))
    ks = ["clean_f", "l1b_f", "haze_f", "clean_b", "l1b_b", "haze_b", "fpr"]
    avg = {k: float(np.mean([r[k] for r in fres])) for k in ks}
    sd  = {k: float(np.std([r[k] for r in fres]))  for k in ks}
    print(f"  {sname:16s} | Cln(f)={avg['clean_f']:.4f}±{sd['clean_f']:.4f} L1B(f)={avg['l1b_f']:.4f}±{sd['l1b_f']:.4f} Haz(f)={avg['haze_f']:.4f}±{sd['haze_f']:.4f} | Cln(tot)={avg['clean_b']:.4f} L1B(tot)={avg['l1b_b']:.4f} Haz(tot)={avg['haze_b']:.4f} | HazeFP={avg['fpr']:.3f}±{sd['fpr']:.3f}%")
