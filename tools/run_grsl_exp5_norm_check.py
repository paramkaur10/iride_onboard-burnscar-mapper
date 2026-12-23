#!/usr/bin/env python3
"""Test Otsu+IQR vs Unmasked IQR vs Fixed L1C scaling on IMH05_chip-6 (72% water) & IMH06/IMH08."""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
import torch
import torch.nn.functional as F

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))
from pynas import runner

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ba = load_mod("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")
SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
V3_CKPT  = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
st = json.load(open(SETTINGS))
lib = ba.backend()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
model = runner.load_result(hits[0], device="cpu")
model.load_state_dict(ckpt_meta["state"], strict=True)
model = model.to(device).eval()

def disk_kernel(r=10):
    yy, xx = np.ogrid[-r:r+1, -r:r+1]
    return (xx*xx + yy*yy) <= r*r

@torch.no_grad()
def eval_z(z_full, valid):
    _, H, W = z_full.shape
    prob_sum = np.zeros((6, H, W), dtype=np.float32)
    w_sum = np.zeros((H, W), dtype=np.float32)
    h1 = np.hanning(256).astype(np.float32); w2 = np.outer(h1, h1) + 1e-4
    ys = list(range(0, max(1, H - 256 + 1), 224))
    if ys[-1] != H - 256: ys.append(H - 256)
    xs = list(range(0, max(1, W - 256 + 1), 224))
    if xs[-1] != W - 256: xs.append(W - 256)
    coords = [(y, x) for y in ys for x in xs if valid[y:y+256, x:x+256].any()]
    for i in range(0, len(coords), 64):
        chunk = coords[i:i+64]
        batch = np.stack([z_full[:, y:y+256, x:x+256] for y, x in chunk], axis=0)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            probs = F.softmax(model(torch.from_numpy(batch).to(device)).float(), dim=1).cpu().numpy()
        for p, (y, x) in zip(probs, chunk):
            prob_sum[:, y:y+256, x:x+256] += p * w2
            w_sum[y:y+256, x:x+256] += w2
    cls = (prob_sum / np.maximum(w_sum[None], 1e-6)).argmax(0)
    cld = (cls == 3) & valid
    halo = binary_dilation(cld, structure=disk_kernel(10))
    burn = np.isin(cls, (1, 2)) & valid & (~halo)
    wat  = (cls == 5) & valid
    n = max(1, int(valid.sum()))
    return round(100.0 * burn.sum() / n, 3), round(100.0 * cld.sum() / n, 2), round(100.0 * wat.sum() / n, 2)

print("=== EXP 5: NORMALIZATION ABLATION ON RAW LOOM v1 CHIPS (M-Base) ===")
print(f"{'Chip':14s} | {'Otsu-IQR (B/C/W%)':22s} | {'Unmasked-IQR (B/C/W%)':22s} | {'Fixed-Refl-Stat (B/C/W%)':24s}")
print("-" * 92)
images, _, _ = ba.find_images("data/loom_v1", st, lib)
out = {}
for iid, layout, parts in images:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    key = f"{prod[:5]}_{iid.split('_')[-1]}"
    img = ba.Image(iid, layout, parts, lib)
    img.shifts, img.profiles, _ = ba.band_offsets(img, st["register"])
    gain_1d, off_1d, _ = ba.calibration_of(img, st, None)
    gain = np.asarray(gain_1d, np.float32)[:, None, None]
    off  = np.asarray(off_1d,  np.float32)[:, None, None]
    nodata = img.nodata_values(st["nodata"])
    H, W, C = img.height, img.width, len(img.parts)

    raw = np.zeros((C, H, W), dtype=np.float32)
    val = np.zeros((H, W), dtype=bool)
    pre = []
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W].astype(np.float32)
        nod = np.zeros((h, W), bool)
        for v in nodata: nod |= (blk == v).all(0)
        if img.last_pad is not None: nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        raw[:, r0:r0+h, :] = blk * gain + off
        val[r0:r0+h, :] = ~nod
        pre.append(blk[:, ::8, ::8][:, ~nod[::8, ::8]])
    img.close()

    # Mode 1: Otsu-IQR (flight setting)
    n_mu1, n_sd1, zc = ba._compute_joint_p10_p90_otsu(pre, gain[:, 0, 0], off[:, 0, 0], st)
    z1 = np.clip((raw - n_mu1) / n_sd1, -zc, zc); z1[:, ~val] = 0.0

    # Mode 2: Unmasked p10/p90 IQR (eta threshold = 2.0 disables Otsu water masking)
    st_no = dict(st, otsu_eta_thresh=2.0)
    n_mu2, n_sd2, _ = ba._compute_joint_p10_p90_otsu(pre, gain[:, 0, 0], off[:, 0, 0], st_no)
    z2 = np.clip((raw - n_mu2) / n_sd2, -zc, zc); z2[:, ~val] = 0.0

    # Mode 3: Fixed provisional TOA reflectance scaling (DN / 18.7 * pi * 1.15 / ESUN) + L1C mean/std
    esun = np.asarray(st["radiance"]["esun"], np.float32)[:, None, None]
    rad_g = np.asarray(st["radiance"]["gain"], np.float32)[:, None, None]
    refl_est = (raw * rad_g) * np.pi * float(st["radiance"]["u_default"]) / esun
    f_mu = np.asarray(st["mean"], np.float32)[:, None, None]
    f_sd = np.asarray(st["std"],  np.float32)[:, None, None]
    z3 = np.clip((refl_est - f_mu) / f_sd, -zc, zc); z3[:, ~val] = 0.0

    r1, r2, r3 = eval_z(z1, val), eval_z(z2, val), eval_z(z3, val)
    out[key] = {"otsu_iqr": r1, "unmasked_iqr": r2, "fixed_refl": r3}
    print(f"{key:14s} | {r1[0]:6.3f}/{r1[1]:5.2f}/{r1[2]:5.2f}% | {r2[0]:6.3f}/{r2[1]:5.2f}/{r2[2]:5.2f}% | {r3[0]:6.3f}/{r3[1]:5.2f}/{r3[2]:5.2f}%", flush=True)

Path("results/grsl_exp1/exp5_norm_ablation.json").write_text(json.dumps(out, indent=2))
print("Saved -> results/grsl_exp1/exp5_norm_ablation.json")
