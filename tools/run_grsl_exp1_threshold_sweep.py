#!/usr/bin/env python3
"""Exact M-Base (v3) burn-threshold sweep on GPU using burnscar_app.py preprocessing
across BOTH Tier 3 (all 5 Loom v1 chips) and Tier 2 (all 6 Serco ground L1B scenes).
"""
import glob, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from scipy.ndimage import binary_dilation
import torch
import torch.nn.functional as F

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

ba = load_mod("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")

SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
V3_CKPT  = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

st = json.load(open(SETTINGS))
lib = ba.backend()

# Load M-Base (v3) PyTorch model
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
model = runner.load_result(hits[0], device="cpu")
model.load_state_dict(ckpt_meta["state"], strict=True)
model = model.to(device).eval()


def disk_kernel(r: int):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def preprocess_with_app(iid, layout, parts, do_register: bool):
    img = ba.Image(iid, layout, parts, lib)
    if do_register and st.get("register", {}).get("enabled", True) and layout == "chips":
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

    z_full = np.zeros((C, H, W), dtype=np.float32)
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
        z_full[:, r0:r0 + h, :] = z
        val_full[r0:r0 + h, :] = ~nod
    img.close()
    return z_full, val_full


@torch.no_grad()
def infer_probs_gpu(z_full: np.ndarray, valid: np.ndarray, stride: int = 224, batch_size: int = 64):
    _, H, W = z_full.shape
    prob_sum = np.zeros((6, H, W), dtype=np.float32)
    w_sum = np.zeros((H, W), dtype=np.float32)
    h1 = np.hanning(256).astype(np.float32)
    w2 = np.outer(h1, h1) + 1e-4

    ys = list(range(0, max(1, H - 256 + 1), stride))
    if ys[-1] != H - 256:
        ys.append(H - 256)
    xs = list(range(0, max(1, W - 256 + 1), stride))
    if xs[-1] != W - 256:
        xs.append(W - 256)

    coords = [(y, x) for y in ys for x in xs if valid[y:y + 256, x:x + 256].any()]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([z_full[:, y:y + 256, x:x + 256] for y, x in chunk], axis=0)
        xt = torch.from_numpy(batch).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(xt).float()
        probs = F.softmax(logits, dim=1).cpu().numpy()
        for p, (y, x) in zip(probs, chunk):
            prob_sum[:, y:y + 256, x:x + 256] += p * w2
            w_sum[y:y + 256, x:x + 256] += w2

    return prob_sum / np.maximum(w_sum[None, :, :], 1e-6)


# Detect halo radius from settings (fallback 10 px)
halo_px = int(
    st.get("cloud_halo_px")
    or st.get("postprocess", {}).get("cloud_halo_px")
    or st.get("halo_px")
    or 10
)
print(f"Using halo_px={halo_px} | device={device}", flush=True)

out_all = {"halo_px": halo_px, "tier3_loom": {}, "tier2_serco": {}}

# ==============================================================================
# 1. TIER 3 LOOM v1 CHIPS (ALL 5 CHIPS)
# ==============================================================================
print("\n=== TIER 3: M-Base (v3) THRESHOLD SWEEP ON LOOM v1 CHIPS ===", flush=True)
images, _, _ = ba.find_images("data/loom_v1", st, lib)
for iid, layout, parts in images:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    key = f"{prod[:5]}_{iid.split('_')[-1]}"
    z_full, valid = preprocess_with_app(iid, layout, parts, do_register=True)
    probs = infer_probs_gpu(z_full, valid)
    cls = probs.argmax(axis=0)
    cloud = (cls == 3) & valid
    halo = binary_dilation(cloud, structure=disk_kernel(halo_px)) if halo_px > 0 else cloud
    n_val = int(valid.sum())
    p_fresh, p_old = probs[1], probs[2]
    p_burn = p_fresh + p_old

    rec = {
        "prod": prod,
        "valid_px": n_val,
        "cloud_pct": round(100.0 * float(cloud.sum()) / max(1, n_val), 3),
        "water_pct": round(100.0 * float(((cls == 5) & valid).sum()) / max(1, n_val), 3),
        "argmax_fresh_pct": round(100.0 * float(((cls == 1) & valid & (~halo)).sum()) / max(1, n_val), 4),
        "argmax_tot_pct": round(100.0 * float((np.isin(cls, (1, 2)) & valid & (~halo)).sum()) / max(1, n_val), 4),
        "sweep": {},
    }
    for tau in THRESHOLDS:
        pb = (p_burn >= tau) & valid & (~halo)
        pf = pb & (p_fresh >= p_old)
        rec["sweep"][f"{tau:.2f}"] = {
            "tot_burn_pct": round(100.0 * float(pb.sum()) / max(1, n_val), 4),
            "fresh_burn_pct": round(100.0 * float(pf.sum()) / max(1, n_val), 4),
            "tot_burn_px": int(pb.sum()),
        }
    out_all["tier3_loom"][key] = rec
    s = rec["sweep"]
    print(
        f"  {key:14s} | Cld={rec['cloud_pct']:5.2f}% | argmax(F/T)={rec['argmax_fresh_pct']:.3f}/{rec['argmax_tot_pct']:.3f}% | "
        f"t=0.50:{s['0.50']['tot_burn_pct']:.3f}% | t=0.70:{s['0.70']['tot_burn_pct']:.3f}% | "
        f"t=0.80:{s['0.80']['tot_burn_pct']:.3f}% | t=0.90:{s['0.90']['tot_burn_pct']:.3f}%",
        flush=True,
    )

# ==============================================================================
# 2. TIER 2 SERCO GROUND L1B SCENES (ALL 6 SCENES)
# ==============================================================================
print("\n=== TIER 2: M-Base (v3) THRESHOLD SWEEP ON SERCO GROUND L1B ===", flush=True)
refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls:
        continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc:
        continue
    imgs_s, _, _ = ba.find_images(l1b_dir, st, lib)
    if not imgs_s:
        print(f"  SKIP {scene}: ba.find_images found no image", flush=True)
        continue
    iid, layout, parts = imgs_s[0]
    z_full, valid = preprocess_with_app(iid, layout, parts, do_register=False)
    probs = infer_probs_gpu(z_full, valid)
    cls = probs.argmax(axis=0)
    cloud = (cls == 3) & valid
    halo = binary_dilation(cloud, structure=disk_kernel(halo_px)) if halo_px > 0 else cloud
    p_burn = (probs[1] + probs[2]).astype(np.float32)
    p_burn[~valid | halo] = 0.0
    cls_eff = cls.copy()
    cls_eff[halo & np.isin(cls_eff, (1, 2))] = 0
    cls_eff[~valid] = 255
    n_val_full = int(valid.sum())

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
                cov = ((rows >= 0) & (rows < cls_eff.shape[0]) & (cols >= 0) & (cols < cls_eff.shape[1])).mean()
                if cov < 0.5:
                    continue
                w_cls = lt.warp(cls_eff, rows, cols, order=0, fill=255)
                w_pb  = lt.warp(p_burn, rows, cols, order=0, fill=0.0)
                b_amx = np.isin(w_cls, (1, 2))
                iou_amx = (b_amx & ref_pad).sum() / max(1, (b_amx | ref_pad).sum())
                if best is None or iou_amx > best[0]:
                    best = (iou_amx, w_cls, w_pb, ref_pad)
            if not best:
                continue
            iou_amx, w_cls, w_pb, ref_pad = best
            roi_val = (w_cls != 255)
            rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
            skey = f"{scene[:25]}__{rname}"
            rec = {
                "scene": scene,
                "ref": rname,
                "full_valid_px": n_val_full,
                "argmax_roi_iou": round(float(iou_amx), 4),
                "argmax_roi_burn_px": int(np.isin(w_cls, (1, 2)).sum()),
                "argmax_full_burn_pct": round(100.0 * float(np.isin(cls_eff, (1, 2)).sum()) / max(1, n_val_full), 4),
                "sweep": {},
            }
            for tau in THRESHOLDS:
                b_roi = (w_pb >= tau) & roi_val
                tp = int((b_roi & ref_pad).sum())
                fp = int((b_roi & (~ref_pad)).sum())
                fn = int(((~b_roi) & ref_pad).sum())
                full_px = int(((p_burn >= tau) & valid).sum())
                rec["sweep"][f"{tau:.2f}"] = {
                    "roi_iou": round(tp / max(1, tp + fp + fn), 4),
                    "roi_prec": round(tp / max(1, tp + fp), 4),
                    "roi_rec": round(tp / max(1, tp + fn), 4),
                    "roi_burn_px": int(b_roi.sum()),
                    "full_burn_pct": round(100.0 * full_px / max(1, n_val_full), 4),
                }
            out_all["tier2_serco"][skey] = rec
            sw = rec["sweep"]
            print(
                f"  {skey:42s} | amx_IoU={rec['argmax_roi_iou']:.4f} (ROIpx={rec['argmax_roi_burn_px']:,}, full={rec['argmax_full_burn_pct']:.3f}%) | "
                f"t=0.50:{sw['0.50']['roi_iou']:.4f}({sw['0.50']['roi_burn_px']:,}) | "
                f"t=0.70:{sw['0.70']['roi_iou']:.4f}({sw['0.70']['roi_burn_px']:,}) | "
                f"t=0.80:{sw['0.80']['roi_iou']:.4f}({sw['0.80']['roi_burn_px']:,}) | "
                f"t=0.90:{sw['0.90']['roi_iou']:.4f}({sw['0.90']['roi_burn_px']:,})",
                flush=True,
            )

out_path = Path("results/grsl_exp1/exp1_exact_threshold_sweep.json")
out_path.write_text(json.dumps(out_all, indent=2))
print(f"\nSaved -> {out_path}", flush=True)
