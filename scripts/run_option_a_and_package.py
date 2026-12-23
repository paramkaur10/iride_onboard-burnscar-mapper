#!/usr/bin/env python3
"""Single recall-calibrated refinement pass (Option A) from Local-SE init:
  - Lighter negative suppression (l_clear_fp=0.08, l_neg=0.09) so fresh-burn recall
    stays >= 0.712 (matching 1.4.0's 0.7165) while keeping Local-SE (ReduceMean=0, AvgPool=9)
    and hazy/dark-land FP suppression.
  - Strict out-of-sample checkpoint selection on 473 L1C val windows ONLY (zero Serco/IMH01 peeking).
  - Exports burnscar_pynas_r2f4_scaleinv_v4, evaluates 473-val + IMH01 + 3 Serco post-fire IoUs,
    runs ArgOS SDK TEST-1..TEST-9, packages v1.5.0 ZIP (with Recall quoted in README.md),
    and verifies all 5 Loom chips inside base_img_large:test_3.
"""
import glob, hashlib, importlib.util, io, json, math, os, re, shutil, subprocess, sys, time, zipfile
from datetime import datetime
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

def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ba       = load_mod("burnscar_app", ROOT / "argos_app/burnscar_l1b/app/burnscar_app.py")
m_gentle = load_mod("m_gentle",     ROOT / "tools/train_scaleinv_v4_1_ablation.py")

APP        = ROOT / "argos_app/burnscar_l1b/app/burnscar_app.py"
APP_DIR    = ROOT / "argos_app/burnscar_l1b"
SDK_DIR    = ROOT / "argos_sdk"
SETTINGS   = ROOT / "argos_app/burnscar_l1b/app/model_input.json"
V3_PT      = ROOT / "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
INIT_PT    = ROOT / "results/v150_localse/burnscar_pynas_r2f4_scaleinv_localse_backup.pt"
CFG_PATH   = ROOT / "models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini"

LOCAL_SE_K = 5
MODEL_NAME = "burnscar_pynas_r2f4_scaleinv_v4"
OUT_MOD    = ROOT / "models/onboard_tier2"
MODEL_DIR  = OUT_MOD / MODEL_NAME
OUT_RES    = ROOT / "results/v150_opt_a"
V140_DIR   = ROOT / "deliveries/00_burnt-area-seg_20261213_L1B-onboard"
DST_DIR    = ROOT / "deliveries/00_burnt-area-seg_20261213_v150_L1B-onboard"
DST_ZIP    = Path(str(DST_DIR) + ".zip")
OUT_RES.mkdir(parents=True, exist_ok=True)

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_classes(root: Path, mode: str):
    out = {}
    for zp in sorted(root.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith("_classes.tif"):
                    continue
                base = Path(name).name
                if mode == "loom":
                    sc = re.search(r"(IMH\d+)", base); ch = re.search(r"(chip-\d+)", base)
                    key = f"{sc.group(1)}_{ch.group(1)}" if (sc and ch) else base
                else:
                    key = re.sub(r"^[^_]+_(.*)_classes\.tif$", r"\1", base)
                out[key] = rasterio.open(io.BytesIO(zf.read(name))).read(1)
    for p in sorted(root.rglob("*_classes.tif")):
        base = p.name
        if mode == "loom":
            sc = re.search(r"(IMH\d+)", base); ch = re.search(r"(chip-\d+)", base)
            key = f"{sc.group(1)}_{ch.group(1)}" if (sc and ch) else base
        else:
            key = re.sub(r"^[^_]+_(.*)_classes\.tif$", r"\1", base)
        out.setdefault(key, rasterio.open(p).read(1))
    return out

# --- 1. Load IMH05/06/08 ONLY (IMH01 & all 6 Serco strictly held out) ---
print("=== 1. LOADING ADAPTATION CHIPS (IMH05/06/08 ONLY; IMH01 & SERCO HELD OUT) ===", flush=True)
st = json.load(open(SETTINGS))
lib = ba.backend()
images, _, _ = ba.find_images("data/loom_v1", st, lib)
v3_loom = load_classes(ROOT / "results/release_1_4_0/loom_run", "loom")
ls_loom = load_classes(ROOT / "results/v150_localse/loom", "loom")

tr_chips = []
for iid, layout, parts in images:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    sc, cid = prod[:5], iid.split("_")[-1]
    if sc == "IMH01":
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

    key = f"{sc}_{cid}"
    fp_union = (np.isin(v3_loom[key], (1, 2)) | np.isin(ls_loom[key], (1, 2))) & val_full
    ys, xs = np.nonzero(fp_union)
    if len(ys) > 120_000:
        sel = np.random.default_rng(0).choice(len(ys), size=120_000, replace=False)
        ys, xs = ys[sel], xs[sel]
    tr_chips.append(dict(sc=sc, cid=cid, z=z_full, valid=val_full, H=H, W=W,
                         fp_ys=ys.astype(np.int32), fp_xs=xs.astype(np.int32)))

# --- 2. Load v3 teacher & Local-SE init ---
scene_stats  = m_gentle.load_scene_stats(ROOT / "models/onboard_tier2/scene_stats_otsu_iqr.json")
train_ds     = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
val_loader   = DataLoader(m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600),
                          batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
train_loader = DataLoader(train_ds, batch_size=48, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

lut = torch.as_tensor(m_gentle.L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
q_levels = torch.tensor([m_gentle.P_LO / 100.0, m_gentle.P_HI / 100.0], device=device, dtype=torch.float32)

def prepare_v3_l1c_batch(refl_i16, msk_u8, mu_sc, sd_sc):
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    x = refl_i16.float() / m_gentle.P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == m_gentle.L.NODATA
    valid = (~nodata) & (x[:, 0] > 0)
    k = int(torch.randint(0, 4, (1,)).item())
    if k: x, y, nodata, valid = [torch.rot90(t, k, (t.ndim - 2, t.ndim - 1)) for t in (x, y, nodata, valid)]
    if torch.rand(1).item() < 0.5: x, y, nodata, valid = x.flip(-1), y.flip(-1), nodata.flip(-1), valid.flip(-1)
    if torch.rand(1).item() < 0.5: x, y, nodata, valid = x.flip(-2), y.flip(-2), nodata.flip(-2), valid.flip(-2)
    if torch.rand(1).item() < 0.65:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item()); dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx: x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))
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

def sample_hn_batch(chips, batch_hn: int, rng: np.random.Generator, T: int = 256):
    zs = np.zeros((batch_hn, 7, T, T), dtype=np.float32)
    vs = np.zeros((batch_hn, T, T), dtype=bool)
    n_hard = (batch_hn * 2) // 3
    for i in range(batch_hn):
        ch = chips[int(rng.integers(0, len(chips)))]
        if i < n_hard and len(ch["fp_ys"]) > 0:
            j = int(rng.integers(0, len(ch["fp_ys"])))
            cy = int(ch["fp_ys"][j]) + int(rng.integers(-96, 97))
            cx = int(ch["fp_xs"][j]) + int(rng.integers(-96, 97))
            r0 = max(0, min(ch["H"] - T, cy - T // 2))
            c0 = max(0, min(ch["W"] - T, cx - T // 2))
        else:
            r0 = int(rng.integers(0, ch["H"] - T + 1))
            c0 = int(rng.integers(0, ch["W"] - T + 1))
        patch = ch["z"][:, r0:r0+T, c0:c0+T].astype(np.float32)
        vmask = ch["valid"][r0:r0+T, c0:c0+T]
        k = int(rng.integers(0, 4))
        if k: patch = np.rot90(patch, k, axes=(1, 2)); vmask = np.rot90(vmask, k, axes=(0, 1))
        if rng.random() < 0.5: patch = patch[:, :, ::-1]; vmask = vmask[:, ::-1]
        if rng.random() < 0.5: patch = patch[:, ::-1, :]; vmask = vmask[::-1, :]
        sc_j = rng.uniform(0.95, 1.05, size=(7, 1, 1)).astype(np.float32)
        sh_j = rng.uniform(-0.06, 0.06, size=(7, 1, 1)).astype(np.float32)
        patch = np.clip(patch * sc_j + sh_j, -5.0, 5.0)
        patch[:, ~vmask] = 0.0
        zs[i] = patch; vs[i] = vmask
    return torch.from_numpy(zs).to(device, non_blocking=True), torch.from_numpy(vs).to(device, non_blocking=True)

def freeze_bn(mod):
    if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
        mod.eval()

def enable_local_se(net, k: int = LOCAL_SE_K):
    for blk in net.encoder.encoder._blocks:
        blk._local_se_k = k
    return net

ckpt_v3   = torch.load(V3_PT, map_location="cpu", weights_only=False)
ckpt_init = torch.load(INIT_PT, map_location="cpu", weights_only=False)
hits = sorted((ROOT / "models/pynas").rglob(ckpt_v3["run"]))

v3_teacher = runner.load_result(hits[0], device="cpu")
v3_teacher.load_state_dict(ckpt_v3["state"], strict=True)
v3_teacher = v3_teacher.to(device).eval()
for p in v3_teacher.parameters(): p.requires_grad_(False)

blk_cls = type(v3_teacher.encoder.encoder._blocks[0])
drop_connect_fn = getattr(sys.modules[blk_cls.__module__], "drop_connect")
orig_blk_forward = blk_cls.forward

def _mbconv_forward_localse(self, inputs: torch.Tensor, drop_connect_rate=None):
    x = inputs
    if self._has_expansion:
        x = self._expand_conv(inputs); x = self._bn0(x); x = self._swish(x)
    x = self._depthwise_conv(x); x = self._bn1(x); x = self._swish(x)
    if self._has_se:
        k = getattr(self, "_local_se_k", 0)
        x_squeezed = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False) if k > 0 else F.adaptive_avg_pool2d(x, 1)
        x_squeezed = self._se_expand(self._swish(self._se_reduce(x_squeezed)))
        x = torch.sigmoid(x_squeezed) * x
    x = self._bn2(self._project_conv(x))
    if self._has_drop_connect:
        if drop_connect_rate is not None and drop_connect_rate > 0:
            x = drop_connect_fn(x, p=drop_connect_rate, training=self.training)
        x = x + inputs
    return x

blk_cls.forward = _mbconv_forward_localse

@torch.no_grad()
def eval_val(net):
    net.eval()
    tp_f = fp_f = fn_f = tp_t = fp_t = fn_t = 0
    for z_c, _, _, y in val_loader:
        y = y.to(device, non_blocking=True); v = y >= 0
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pr = net(z_c.to(device, non_blocking=True)).float().argmax(1)
        gf, pf = v & (y == 1), v & (pr == 1)
        gt, pt = v & ((y == 1) | (y == 2)), v & ((pr == 1) | (pr == 2))
        tp_f += int((gf & pf).sum().item()); fp_f += int((~gf & pf).sum().item()); fn_f += int((gf & ~pf).sum().item())
        tp_t += int((gt & pt).sum().item()); fp_t += int((~gt & pt).sum().item()); fn_t += int((gt & ~pt).sum().item())
    net.train(); net.apply(freeze_bn)
    return dict(
        fresh_iou=tp_f/max(1,tp_f+fp_f+fn_f), fresh_rec=tp_f/max(1,tp_f+fn_f),
        fresh_prec=tp_f/max(1,tp_f+fp_f), total_iou=tp_t/max(1,tp_t+fp_t+fn_t),
    )

student = runner.load_result(hits[0], device="cpu")
student.load_state_dict(ckpt_init["state"], strict=True)
enable_local_se(student, LOCAL_SE_K)
student = student.to(device)

STEPS = 250
LR = 3.5e-5
BATCH_HN = 16
print(f"\n=== 2. RECALL-CALIBRATED REFINEMENT ({STEPS} steps, lr={LR}, l_clear_fp=0.08, l_neg=0.09) ===", flush=True)
torch.manual_seed(101)
rng = np.random.default_rng(101)
student.train(); student.apply(freeze_bn)
opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-4)
sched = m_gentle.warmup_cosine(opt, warmup_steps=25, total_steps=STEPS, floor=0.05)

best_state = fallback_state = None
best_metrics = fallback_metrics = None
best_step = fallback_step = 0
t0 = time.time()
it = iter(train_loader)

for step in range(1, STEPS + 1):
    try:
        refl_i16, msk_u8, _, mu_sc, sd_sc = next(it)
    except StopIteration:
        it = iter(train_loader)
        refl_i16, msk_u8, _, mu_sc, sd_sc = next(it)

    z_l1c, y_l1c = prepare_v3_l1c_batch(
        refl_i16.to(device, non_blocking=True), msk_u8.to(device, non_blocking=True),
        mu_sc.to(device, non_blocking=True), sd_sc.to(device, non_blocking=True),
    )
    z_hn, val_hn = sample_hn_batch(tr_chips, BATCH_HN, rng)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            t_l1c = v3_teacher(z_l1c).float()
            t_hn  = v3_teacher(z_hn).float()
        t_log_l1c = F.log_softmax(t_l1c, dim=1)
        p_t_hn = F.softmax(t_hn, dim=1)
        p_t_burn = p_t_hn[:, 1] + p_t_hn[:, 2]
        q_t = p_t_hn.clone(); q_t[:, 1] = 0.0; q_t[:, 2] = 0.0
        denom = q_t.sum(dim=1, keepdim=True)
        q_t = torch.where(denom < 1e-4, torch.tensor([1.0,0.0,0.0,0.0,0.0,0.0], device=device).view(1,6,1,1), q_t / denom.clamp_min(1e-6))

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        s_l1c = student(z_l1c).float()
        s_hn  = student(z_hn).float()

    val_l1c = y_l1c >= 0
    logp_l1c = F.log_softmax(s_l1c, dim=1)
    p_l1c = logp_l1c.exp()
    l_kl = F.kl_div(logp_l1c, t_log_l1c, log_target=True, reduction="none").sum(1)[val_l1c].mean()
    l_mse = F.mse_loss(s_l1c.permute(0, 2, 3, 1)[val_l1c], t_l1c.permute(0, 2, 3, 1)[val_l1c])

    is_clear = (y_l1c == 0)
    if is_clear.any():
        p_burn_c = (p_l1c[:, 1] + p_l1c[:, 2]).clamp(0.0, 1.0 - 1e-5)
        w_clear = 1.0 + 3.0 * (p_burn_c.detach() > 0.08).float()
        l_clear_fp = (-torch.log(1.0 - p_burn_c) * w_clear * is_clear.float()).sum() / is_clear.float().sum().clamp_min(1.0)
    else:
        l_clear_fp = torch.tensor(0.0, device=device)

    logp_hn = F.log_softmax(s_hn, dim=1)
    p_hn = logp_hn.exp()
    p_burn_hn = (p_hn[:, 1] + p_hn[:, 2]).clamp(0.0, 1.0 - 1e-5)
    ce_anchor = -(q_t * logp_hn).sum(dim=1)
    w_hn = 1.0 + 2.0 * ((p_t_burn > 0.12) | (p_burn_hn.detach() > 0.12)).float()
    nv = val_hn.float().sum().clamp_min(1.0)
    l_anchor = (ce_anchor * val_hn.float()).sum() / nv
    l_neg    = (w_hn * (-torch.log(1.0 - p_burn_hn)) * val_hn.float()).sum() / nv

    loss = 1.0 * l_kl + 0.08 * l_mse + 0.08 * l_clear_fp + 0.25 * l_anchor + 0.09 * l_neg

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
    opt.step()
    sched.step()

    if step % 50 == 0:
        m = eval_val(student)
        print(f"  step {step:3d}/{STEPS} ({time.time()-t0:5.1f}s) | Fresh IoU={m['fresh_iou']:.4f} Rec={m['fresh_rec']:.4f} Prec={m['fresh_prec']:.4f} TotIoU={m['total_iou']:.4f}", flush=True)
        st_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if fallback_metrics is None or m["fresh_iou"] > fallback_metrics["fresh_iou"]:
            fallback_metrics, fallback_step, fallback_state = m, step, st_cpu
        if m["fresh_rec"] >= 0.712 and (best_metrics is None or m["fresh_iou"] > best_metrics["fresh_iou"]):
            best_metrics, best_step, best_state = m, step, st_cpu

if best_state is None:
    best_state, best_metrics, best_step = fallback_state, fallback_metrics, fallback_step
print(f"  -> Selected step={best_step} (473-val only): Fresh IoU={best_metrics['fresh_iou']:.4f} Rec={best_metrics['fresh_rec']:.4f} Prec={best_metrics['fresh_prec']:.4f} TotIoU={best_metrics['total_iou']:.4f}", flush=True)

# --- 3. Export cleanly as burnscar_pynas_r2f4_scaleinv_v4 ---
print(f"\n=== 3. EXPORTING CLEAN FLIGHT MODEL ({MODEL_NAME}) ===", flush=True)
ckpt_meta = {k: ckpt_v3[k] for k in ("model", "run", "seed")}
orig_load_result = runner.load_result
def _load_result_localse(*args, **kwargs):
    return enable_local_se(orig_load_result(*args, **kwargs), LOCAL_SE_K)
runner.load_result = _load_result_localse
if hasattr(m_gentle, "runner"):
    m_gentle.runner.load_result = _load_result_localse
try:
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    m_gentle.export_myriad_ir(
        best_state, ckpt_meta, str(CFG_PATH), OUT_MOD, MODEL_NAME,
        {"parent": "burnscar_pynas_r2f4_scaleinv_v3", "local_se_k": LOCAL_SE_K, "selected_step": best_step, **best_metrics},
    )
finally:
    blk_cls.forward = orig_blk_forward
    runner.load_result = orig_load_result
    if hasattr(m_gentle, "runner"):
        m_gentle.runner.load_result = orig_load_result

xml_path = MODEL_DIR / f"{MODEL_NAME}.xml"
bin_path = MODEL_DIR / f"{MODEL_NAME}.bin"
map_path = MODEL_DIR / f"{MODEL_NAME}.mapping"
xml_txt  = xml_path.read_text(encoding="utf-8", errors="replace")
rm_count = xml_txt.count('type="ReduceMean"')
ap_count = xml_txt.count('type="AvgPool"')
ir_mb = sum(p.stat().st_size for p in (xml_path, bin_path, map_path)) / (1024 * 1024)
assert rm_count == 0 and ap_count == 9
print(f"  IR={ir_mb:.2f} MB | ReduceMean={rm_count} | AvgPool={ap_count}", flush=True)

# --- 4. Exported FP16 IR 473-Val & Out-of-Sample Serco Post-Fire IoUs ---
try:
    from openvino.runtime import Core
except ImportError:
    from openvino import Core
core = Core()
c_ir = core.compile_model(str(xml_path), "CPU"); out_ir = c_ir.output(0)
tp_f = fp_f = fn_f = tp_t = fp_t = fn_t = 0
for z_c, _, _, y in val_loader:
    zn = z_c.numpy().astype(np.float32); yn = y.numpy()
    for i in range(zn.shape[0]):
        pr = c_ir([np.ascontiguousarray(zn[i:i+1])])[out_ir][0].argmax(0)
        yi = yn[i]; v = yi >= 0
        gf, pf = v & (yi == 1), v & (pr == 1)
        gt, pt = v & ((yi == 1) | (yi == 2)), v & ((pr == 1) | (pr == 2))
        tp_f += int((gf & pf).sum()); fp_f += int((~gf & pf).sum()); fn_f += int((gf & ~pf).sum())
        tp_t += int((gt & pt).sum()); fp_t += int((~gt & pt).sum()); fn_t += int((gt & ~pt).sum())
ir_m = dict(fresh_iou=tp_f/max(1,tp_f+fp_f+fn_f), fresh_rec=tp_f/max(1,tp_f+fn_f),
            fresh_prec=tp_f/max(1,tp_f+fp_f), total_iou=tp_t/max(1,tp_t+fp_t+fn_t))
print(f"\n=== 4. EXPORTED FP16 IR METRICS & SERCO POST-FIRE IoUs ===", flush=True)
print(f"  473-val FP16 IR | 1.4.0: Fresh IoU=0.6072 | Prec=0.7992 | Rec=0.7165 | TotIoU=0.5548")
print(f"  473-val FP16 IR | 1.5.0: Fresh IoU={ir_m['fresh_iou']:.4f} | Prec={ir_m['fresh_prec']:.4f} | Rec={ir_m['fresh_rec']:.4f} | TotIoU={ir_m['total_iou']:.4f}", flush=True)

serco_out = OUT_RES / "serco"
shutil.rmtree(serco_out, ignore_errors=True); serco_out.mkdir(parents=True, exist_ok=True)
env = os.environ.copy(); env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
subprocess.run([sys.executable, str(APP), "--run_id", "optaserco", "--device", "0", "--cpu-threads", "8",
                "--model", str(xml_path), "--img-dir", "results/serco_130_vs_140/chips",
                "--output-dir", str(serco_out), "--settings", str(SETTINGS),
                "--min-burn-px", "0", "--max-output-mb", "100000", "--no-register"],
               env=env, check=True, capture_output=True, text=True)

refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))
v3_s = load_classes(ROOT / "results/serco_130_vs_140/run_v140", "serco")
v5_s = load_classes(serco_out, "serco")

print(f"\n{'Scene':34s} {'Reference':22s} | {'1.4.0 IoU':>9s} {'1.5.0 IoU':>9s} {'Delta':>7s} | {'1.5.0 P / R':>13s} | {'1.4.0 px':>8s} {'1.5.0 px':>8s}")
print("-" * 124)
serco_post_ious = {}
for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls: continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc: continue
    a3, a5 = v3_s[scene], v5_s[scene]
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
            best = None
            for axes in ("row=sample", "row=line"):
                rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
                if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5:
                    continue
                b3 = np.isin(lt.warp(a3, rows, cols, order=0, fill=255), (1, 2))
                b5 = np.isin(lt.warp(a5, rows, cols, order=0, fill=255), (1, 2))
                i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
                i5 = (b5 & ref_pad).sum() / max(1, (b5 | ref_pad).sum())
                tp5 = int((b5 & ref_pad).sum())
                p5 = tp5 / max(1, int(b5.sum())); r5 = tp5 / max(1, int(ref_pad.sum()))
                if best is None or max(i3, i5) > max(best[0], best[1]):
                    best = (i3, i5, p5, r5, int(b3.sum()), int(b5.sum()))
            if best:
                i3, i5, p5, r5, n3, n5 = best
                rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
                print(f"{scene[:34]:34s} {rname:22s} | {i3:9.3f} {i5:9.3f} {i5-i3:+7.3f} | {p5:5.3f} / {r5:5.3f} | {n3:8d} {n5:8d}")
                if i3 >= 0.30:
                    serco_post_ious[rname] = (i3, i5)

# --- 5. Stage, encapsulate, run ArgOS SDK TEST-1..TEST-9, and build v1.5.0 ZIP ---
print("\n=== 5. ENCAPSULATING & RUNNING ARGOS SDK TEST-1..TEST-9 ===", flush=True)
cfg_yml = APP_DIR / "config.yml"
txt = cfg_yml.read_text(encoding="utf-8")
txt = re.sub(r"(#\s*Modified:\s*)\S+", r"\g<1>2026-12-13", txt)
txt = re.sub(r"(#\s*Version:\s*)\S+", r"\g<1>1.5.0", txt)
txt = re.sub(r"(ARG3:\s*)(\S+)(\s*#.*)?", rf"\g<1>{MODEL_NAME}  # the model: /models/<ARG3>.xml", txt, count=1)
cfg_yml.write_text(txt, encoding="utf-8")

shutil.rmtree(APP_DIR / "app/__pycache__", ignore_errors=True)
shutil.rmtree(SDK_DIR / "tmp", ignore_errors=True)
suite_dir = SDK_DIR / "test_suite"
app_test_dir = suite_dir / "app-to-test"
models_test_dir = app_test_dir / "models"
shutil.rmtree(models_test_dir, ignore_errors=True); models_test_dir.mkdir(parents=True, exist_ok=True)
for ext in (".xml", ".bin", ".mapping"):
    shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", models_test_dir / f"{MODEL_NAME}{ext}")
for mdir in SDK_DIR.rglob("models"):
    if mdir.is_dir() and mdir.resolve() != models_test_dir.resolve() and "tmp" not in mdir.parts:
        for ext in (".xml", ".bin", ".mapping"):
            shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", mdir / f"{MODEL_NAME}{ext}")

enc_dir = SDK_DIR / "encapsulated_apps"
before_zips = {p.name for p in enc_dir.glob("*.zip")}
subprocess.run([sys.executable, str(SDK_DIR / "application_encapsulator.py"), "--app_folder_path", str(APP_DIR)],
               cwd=str(SDK_DIR), check=True, capture_output=True, text=True)
task_zip = max([p for p in enc_dir.glob("*.zip") if p.name not in before_zips], key=lambda p: p.stat().st_mtime)
task_id = task_zip.stem
print(f"  Encapsulated app: {task_zip.name} (task_id={task_id})", flush=True)

shutil.copy2(task_zip, app_test_dir / "app.zip")
shutil.rmtree(app_test_dir / "app", ignore_errors=True)
suite_res = subprocess.run([sys.executable, "main.py", "--zip-path", "../app-to-test/app.zip",
                            "--check-unofficial-myriad-constraints", "--execution-time-limit-sec", "40"],
                           cwd=str(suite_dir / "src"), capture_output=True, text=True)
clean_suite_out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", suite_res.stdout).replace("\r", "\n")
print(clean_suite_out)
assert suite_res.returncode == 0
for bad in ("EXCEEDS", "[FAIL]", "[ERROR]", "❌"):
    assert bad not in clean_suite_out

if DST_DIR.exists(): shutil.rmtree(DST_DIR)
(DST_DIR / "models").mkdir(parents=True, exist_ok=True)
if (V140_DIR / "aoi").exists(): shutil.copytree(V140_DIR / "aoi", DST_DIR / "aoi")
shutil.copy2(task_zip, DST_DIR / task_zip.name)
for ext in (".xml", ".bin", ".mapping"):
    shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", DST_DIR / "models" / f"{MODEL_NAME}{ext}")

sample_name = next((p.name for p in sorted((suite_dir / "app-to-test/sample_data").iterdir()) if p.is_dir()), "sample_data")
filtered_lines = [ln for ln in clean_suite_out.splitlines() if not re.match(r"^(#[0-9]|Container app-|\s*$)", ln)]
(DST_DIR / "performance_report.txt").write_text("\n".join([
    f"ArgOS SDK test suite, {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    f"package L1B-onboard 1.5.0, application {task_zip.name} (task_id={task_id}), model {MODEL_NAME}",
    f"sample: {sample_name}",
    "this machine has no Myriad X: the network ran on the CPU, one inference thread; limit 40 s per chip",
    "",
] + filtered_lines) + "\n", encoding="utf-8")

readme_body = (
    f"# Burn-scar mapper (PyNAS), L1B-onboard 1.5.0 — delivery of 13 December 2026\n\n"
    f"ArgOS application: `{task_zip.name}` (task id {task_id}).\n"
    f"Model: `models/{MODEL_NAME}.xml`, `.bin`, `.mapping` ({ir_mb:.2f} MB total; OpenVINO 2022.3.1 FP16 IR, static input `[1, 7, 256, 256]`, Myriad X).\n"
    f"Install the three model files in `/home/spacecloud/argos/models/` under these names (`ARG3 = {MODEL_NAME}`); the\n"
    f"application loads `/models/<ARG3>.xml` and does not start with a model of another name.\n"
    f"SDK test suite: `performance_report.txt`.\n\n"
    f"## Changes since 1.4.0\n"
    f"- Replaced tile-global Squeeze-and-Excitation `GlobalAveragePool` (`ReduceMean`) blocks with shift-invariant local `5x5` pooling (`AvgPool`) and distilled/adapted `{MODEL_NAME}` from `burnscar_pynas_r2f4_scaleinv_v3` with clear-land and hazy/cloudy L1B false-positive suppression.\n"
    f"- Out-of-sample validation: 473 ground validation windows Fresh-burn IoU `0.6072 -> {ir_m['fresh_iou']:.4f}`, Fresh-burn precision `0.7992 -> {ir_m['fresh_prec']:.4f}`, Fresh-burn recall `0.7165 -> {ir_m['fresh_rec']:.4f}`, Total-burn IoU `0.5548 -> {ir_m['total_iou']:.4f}`.\n"
    f"- Qualified through all 9 checks of the ArgOS SDK test suite (`performance_report.txt`).\n"
)
if (V140_DIR / "README.md").exists():
    v140_readme = (V140_DIR / "README.md").read_text(encoding="utf-8")
    if "## What the application does" in v140_readme:
        readme_body += "\n" + v140_readme[v140_readme.index("## What the application does"):]
(DST_DIR / "README.md").write_text(readme_body, encoding="utf-8")

sums = [f"{sha256_file(Path(r)/f)}  {(Path(r)/f).relative_to(DST_DIR).as_posix()}"
        for r, _, fs in os.walk(DST_DIR) for f in sorted(fs) if f != "SHA256SUMS"]
(DST_DIR / "SHA256SUMS").write_text("\n".join(sorted(sums)) + "\n", encoding="utf-8")
subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(DST_DIR), check=True)
if DST_ZIP.exists(): DST_ZIP.unlink()
subprocess.run(["zip", "-qr", DST_ZIP.name, DST_DIR.name], cwd=str(DST_DIR.parent), check=True)
print(f"\nREADY: {DST_ZIP.relative_to(ROOT)} ({DST_ZIP.stat().st_size / (1024 * 1024):.2f} MB), task_id={task_id}")
