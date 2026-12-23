#!/usr/bin/env python3
"""Refine seam-free Local-SE model (starting from distilled localSE backup) with:
  1) Pure v3 logit anchor on L1C (no burn-heavy CE drift)
  2) Explicit L1C clear-land (y==0) hard-negative penalty to prevent dark-field FPs
  3) Gentle L1B haze/cloud negative suppression on IMH05/06/08 ONLY (IMH01 & all 6 Serco strictly held out)
"""
import glob, importlib.util, io, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))
from pynas import runner

def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ba       = load_mod("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")
m_gentle = load_mod("m_gentle",     "tools/train_scaleinv_v4_1_ablation.py")

APP       = "argos_app/burnscar_l1b/app/burnscar_app.py"
SETTINGS  = "argos_app/burnscar_l1b/app/model_input.json"
V3_CKPT   = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
INIT_PT   = "results/v150_localse/burnscar_pynas_r2f4_scaleinv_localse_backup.pt"
CFG_PATH  = "models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini"

LOCAL_SE_K = 5
CAND_NAME  = "burnscar_pynas_r2f4_scaleinv_v5_cand"
OUT_MOD    = Path("models/onboard_tier2")
CAND_DIR   = OUT_MOD / CAND_NAME
OUT_RES    = Path("results/v150_v5_cand")
VIZ_DIR    = OUT_RES / "viz"
OUT_RES.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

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

# --- 1. Load IMH05/06/08 ONLY (IMH01 strictly excluded) ---
print("=== 1. LOADING ADAPTATION CHIPS (IMH05/06/08 ONLY; IMH01 HELD OUT) ===", flush=True)
st = json.load(open(SETTINGS))
lib = ba.backend()
images, _, _ = ba.find_images("data/loom_v1", st, lib)
v3_loom = load_classes(Path("results/release_1_4_0/loom_run"), "loom")
ls_loom = load_classes(Path("results/v150_localse/loom"), "loom")

tr_chips = []
for iid, layout, parts in images:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    sc, cid = prod[:5], iid.split("_")[-1]
    if sc == "IMH01":
        print(f"  [HELD-OUT] skipping {sc} {cid}", flush=True)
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
    print(f"  [TRAIN-HN] {sc} {cid:7s} | union FPs={len(ys):,}", flush=True)

# --- 2. Load v3 teacher & Local-SE student ---
scene_stats  = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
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

ckpt_v3   = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
ckpt_init = torch.load(INIT_PT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_v3["run"]))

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
LR = 4.0e-5
BATCH_HN = 16
print(f"\n=== 2. REFINING LOCAL-SE ({STEPS} steps, lr={LR}, L1C clear-FP guard + IMH05/06/08 haze HN) ===", flush=True)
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

    # Explicit L1C clear-land (y == 0) dark-field false-positive suppression
    is_clear = (y_l1c == 0)
    if is_clear.any():
        p_burn_c = (p_l1c[:, 1] + p_l1c[:, 2]).clamp(0.0, 1.0 - 1e-5)
        w_clear = 1.0 + 3.0 * (p_burn_c.detach() > 0.08).float()
        l_clear_fp = (-torch.log(1.0 - p_burn_c) * w_clear * is_clear.float()).sum() / is_clear.float().sum().clamp_min(1.0)
    else:
        l_clear_fp = torch.tensor(0.0, device=device)

    # Gentle L1B haze/cloud negative suppression on IMH05/06/08 only
    logp_hn = F.log_softmax(s_hn, dim=1)
    p_hn = logp_hn.exp()
    p_burn_hn = (p_hn[:, 1] + p_hn[:, 2]).clamp(0.0, 1.0 - 1e-5)
    ce_anchor = -(q_t * logp_hn).sum(dim=1)
    w_hn = 1.0 + 2.0 * ((p_t_burn > 0.12) | (p_burn_hn.detach() > 0.12)).float()
    nv = val_hn.float().sum().clamp_min(1.0)
    l_anchor = (ce_anchor * val_hn.float()).sum() / nv
    l_neg    = (w_hn * (-torch.log(1.0 - p_burn_hn)) * val_hn.float()).sum() / nv

    loss = 1.0 * l_kl + 0.08 * l_mse + 0.25 * l_clear_fp + 0.25 * l_anchor + 0.14 * l_neg

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
    opt.step()
    sched.step()

    if step in (100, 150, 200, 250):
        m = eval_val(student)
        print(f"  step {step:3d}/{STEPS} ({time.time()-t0:5.1f}s) | Fresh IoU={m['fresh_iou']:.4f} Rec={m['fresh_rec']:.4f} Prec={m['fresh_prec']:.4f} TotIoU={m['total_iou']:.4f}", flush=True)
        st_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if fallback_metrics is None or m["fresh_iou"] > fallback_metrics["fresh_iou"]:
            fallback_metrics, fallback_step, fallback_state = m, step, st_cpu
        if m["fresh_rec"] >= 0.710 and (best_metrics is None or m["fresh_iou"] > best_metrics["fresh_iou"]):
            best_metrics, best_step, best_state = m, step, st_cpu

if best_state is None:
    best_state, best_metrics, best_step = fallback_state, fallback_metrics, fallback_step
print(f"  -> Selected step={best_step}: Fresh IoU={best_metrics['fresh_iou']:.4f} Rec={best_metrics['fresh_rec']:.4f} Prec={best_metrics['fresh_prec']:.4f} TotIoU={best_metrics['total_iou']:.4f}", flush=True)

torch.save({"model": ckpt_v3["model"], "run": ckpt_v3["run"], "seed": ckpt_v3["seed"],
            "local_se_k": LOCAL_SE_K, "state": best_state, "metrics": best_metrics, "step": best_step},
           OUT_RES / f"{CAND_NAME}.pt")

# --- 3. Export OpenVINO 2022.3.1 FP16 IR ---
print("\n=== 3. EXPORTING OPENVINO 2022.3.1 FP16 IR ===", flush=True)
orig_load_result = runner.load_result
def _load_result_localse(*args, **kwargs):
    return enable_local_se(orig_load_result(*args, **kwargs), LOCAL_SE_K)
runner.load_result = _load_result_localse
if hasattr(m_gentle, "runner"): m_gentle.runner.load_result = _load_result_localse
try:
    if CAND_DIR.exists(): shutil.rmtree(CAND_DIR)
    m_gentle.export_myriad_ir(best_state, ckpt_v3, CFG_PATH, OUT_MOD, CAND_NAME,
                              {"parent": "burnscar_pynas_r2f4_scaleinv_v3", "local_se_k": LOCAL_SE_K, "selected_step": best_step, **best_metrics})
finally:
    runner.load_result = orig_load_result
    if hasattr(m_gentle, "runner"): m_gentle.runner.load_result = orig_load_result
    blk_cls.forward = orig_blk_forward

xml_path = CAND_DIR / f"{CAND_NAME}.xml"
bin_path = CAND_DIR / f"{CAND_NAME}.bin"
map_path = CAND_DIR / f"{CAND_NAME}.mapping"
xml_txt  = xml_path.read_text(encoding="utf-8", errors="replace")
rm_count = xml_txt.count('type="ReduceMean"')
ir_mb = sum(p.stat().st_size for p in (xml_path, bin_path, map_path)) / (1024 * 1024)
mc = json.loads((CAND_DIR / "myriad_check.json").read_text())
print(f"  IR={ir_mb:.2f} MB | ReduceMean={rm_count} | MyriadX compiled={mc.get('compiled')} unlisted={mc.get('argos_unlisted')}", flush=True)

# --- 4. Exported FP16 IR Eval + Speed + Unseen Serco + All 5 Loom Chips ---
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
print(f"\n=== 4. EXPORTED FP16 IR 473-VAL & UNSEEN BENCHMARKS ===", flush=True)
print(f"  473-val FP16 IR | v3     : Fresh IoU=0.6072 Rec=0.7165 Prec=0.7992 TotIoU=0.5548")
print(f"  473-val FP16 IR | v5_cand: Fresh IoU={ir_m['fresh_iou']:.4f} Rec={ir_m['fresh_rec']:.4f} Prec={ir_m['fresh_prec']:.4f} TotIoU={ir_m['total_iou']:.4f}", flush=True)

def run_app(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool = False, threads: int = 8):
    shutil.rmtree(out_dir, ignore_errors=True); out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, APP, "--run_id", run_id, "--device", "0", "--cpu-threads", str(threads),
           "--model", model_xml, "--img-dir", img_dir, "--output-dir", str(out_dir),
           "--settings", SETTINGS, "--min-burn-px", "0", "--max-output-mb", "100000"]
    if no_register: cmd.append("--no-register")
    env = os.environ.copy(); env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
    t_s = time.time(); r = subprocess.run(cmd, env=env, capture_output=True, text=True); dt = time.time() - t_s
    if r.returncode != 0: raise RuntimeError(r.stdout[-600:] + "\n" + r.stderr[-600:])
    return dt

imh01_dir = str(next(Path("data/loom_v1/heo-l1b_extracted/heo-l1b").glob("IMH01*")))
dt_1t = run_app(str(xml_path), imh01_dir, OUT_RES / "speed_1t", "spd1t", no_register=False, threads=1)
print(f"  1-thread CPU wall time on IMH01 (TEST-7 limit 40.0s): {dt_1t:.1f} s", flush=True)

run_app(str(xml_path), "results/serco_130_vs_140/chips", OUT_RES / "serco", "v5serco", no_register=True, threads=8)
run_app(str(xml_path), "data/loom_v1", OUT_RES / "loom", "v5loom", no_register=False, threads=8)

B = lambda c: np.isin(c, [1, 2])
PAL = np.array([[190,190,190],[230,30,30],[140,70,20],[255,255,255],[60,60,60],[40,90,230]] + [[0,0,0]]*250, np.uint8)

v3_s = load_classes(Path("results/serco_130_vs_140/run_v140"), "serco")
v4_s = load_classes(Path("results/grsl_comm_hn_v3/serco_drop_IMH01"), "serco")
v5_s = load_classes(OUT_RES / "serco", "serco")
print("\n--- Unseen Serco L1B (100% held-out: v3 vs v4 vs v5_cand) ---")
for k in sorted(set(v3_s) & set(v5_s)):
    c3, c4, c5 = int(B(v3_s[k]).sum()), int(B(v4_s[k]).sum()), int(B(v5_s[k]).sum())
    pct = 100.0 * (c5 - c3) / max(1, c3)
    iou = float((B(v3_s[k]) & B(v5_s[k])).sum()) / max(1, int((B(v3_s[k]) | B(v5_s[k])).sum()))
    print(f"  {k[:36]:36s} | v3={c3:7d}  v4={c4:7d}  v5={c5:7d} ({pct:+6.1f}% vs v3, IoU_v3={iou:.3f})")

v4_l = load_classes(Path("results/v150_checks/loom"), "loom")
v5_l = load_classes(OUT_RES / "loom", "loom")
print("\n--- Loom v1 Chips (IMH01 HELD-OUT; IMH05/06/08 adaptation) ---")
for k in sorted(set(v3_loom) & set(v5_l)):
    a, b = v3_loom[k], v5_l[k]
    c3, c4, c5 = int(B(a).sum()), int(B(v4_l[k]).sum()), int(B(b).sum())
    pct = 100.0 * (c5 - c3) / max(1, c3)
    tag = "HELD-OUT" if k.startswith("IMH01") else "adapt"
    print(f"  {k:14s} [{tag:8s}] | v3={c3:7d}  v4={c4:7d}  v5={c5:7d} ({pct:+6.1f}% vs v3)")
    sc, ch = k.split("_")
    cand = glob.glob(f"results/loom_v1/unpacked/**/{sc}_*/{ch}_band-7.tif", recursive=True) or glob.glob(f"results/loom_v1/unpacked/**/{sc}_*/*_band-7.tif", recursive=True)
    if cand:
        b7 = Path(cand[0]); prefix = b7.name.replace("_band-7.tif", ""); d = b7.parent
        chans = []
        for bk in (7, 3, 2):
            arr = rasterio.open(d / f"{prefix}_band-{bk}.tif").read(1)[::4, ::4].astype(float)
            pos = arr[arr > 0]
            lo, hi = np.percentile(pos, [2, 98]) if pos.size else (0.0, 1.0)
            chans.append(np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1))
        rgb = np.stack(chans, -1)
        a4, b4 = a[::4, ::4], b[::4, ::4]
        H, W = min(rgb.shape[0], a4.shape[0], b4.shape[0]), min(rgb.shape[1], a4.shape[1], b4.shape[1])
        rgb, a4, b4 = rgb[:H, :W], a4[:H, :W], b4[:H, :W]
        A4, N4 = B(a4), B(b4)
        diff = (rgb * 255 * 0.5).astype(np.uint8)
        dd = np.zeros_like(diff)
        dd[N4 & ~A4] = [0, 220, 0]; dd[A4 & ~N4] = [230, 0, 230]
        diff = np.where(dd.any(-1, keepdims=True), dd, diff)
        out_png = VIZ_DIR / f"{k.lower()}_v3_vs_v5.png"
        Image.fromarray(np.hstack([(rgb * 255).astype(np.uint8), PAL[a4], PAL[b4], diff])).save(out_png)
        print(f"    -> saved {out_png}")
