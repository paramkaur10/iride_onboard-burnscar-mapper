#!/usr/bin/env python3
import glob, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from scipy.ndimage import binary_dilation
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

ba = load_mod("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")
m_gentle = load_mod("m_gentle", "tools/train_scaleinv_v4_1_ablation.py")

SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
V3_CKPT  = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
st = json.load(open(SETTINGS))
lib = ba.backend()

ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
model = runner.load_result(hits[0], device="cpu")
model.load_state_dict(ckpt_meta["state"], strict=True)
model = model.to(device).eval()

def disk_kernel(r: int):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r

# 1. TIER 1 THRESHOLD SWEEP (N=473 Gentle-Rayleigh suite)
print("=== 1. TIER 1 (N=473) M-Base THRESHOLD SWEEP ===", flush=True)
scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
val_ds = m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

t1_acc = {d: {t: {"tp": 0, "fp": 0, "fn": 0, "nb_fp": 0, "nb_tot": 0} for t in THRESHOLDS} for d in ("clean", "l1b", "haze")}
with torch.no_grad():
    for zc, zl, zh, y in val_loader:
        y = y.to(device)
        val = y >= 0
        gt_b = val & ((y == 1) | (y == 2))
        nonburn = val & (~gt_b)
        for dname, zin in (("clean", zc), ("l1b", zl), ("haze", zh)):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                probs = F.softmax(model(zin.to(device)).float(), dim=1)
            pb = probs[:, 1] + probs[:, 2]
            for t in THRESHOLDS:
                pr = val & (pb >= t)
                t1_acc[dname][t]["tp"] += int((pr & gt_b).sum().item())
                t1_acc[dname][t]["fp"] += int((pr & (~gt_b)).sum().item())
                t1_acc[dname][t]["fn"] += int(((~pr) & gt_b).sum().item())
                t1_acc[dname][t]["nb_fp"] += int((pr & nonburn).sum().item())
                t1_acc[dname][t]["nb_tot"] += int(nonburn.sum().item())

t1_out = {}
for t in THRESHOLDS:
    t1_out[f"{t:.2f}"] = {}
    for dname in ("clean", "l1b", "haze"):
        a = t1_acc[dname][t]
        iou = a["tp"] / max(1, a["tp"] + a["fp"] + a["fn"])
        rec = a["tp"] / max(1, a["tp"] + a["fn"])
        fpr = 100.0 * a["nb_fp"] / max(1, a["nb_tot"])
        t1_out[f"{t:.2f}"][dname] = {"tot_iou": round(iou, 4), "rec": round(rec, 4), "fpr_pct": round(fpr, 4)}
    c, l, h = t1_out[f"{t:.2f}"]["clean"], t1_out[f"{t:.2f}"]["l1b"], t1_out[f"{t:.2f}"]["haze"]
    print(f"  tau={t:.2f} | Clean IoU={c['tot_iou']:.4f} (Rec={c['rec']:.4f}) | L1B IoU={l['tot_iou']:.4f} | Haze IoU={h['tot_iou']:.4f} | HazeFPR={h['fpr_pct']:.3f}%", flush=True)

# 2. TIER 2 SERCO L1B THRESHOLD SWEEP (results/serco_130_vs_140/chips)
print("\n=== 2. TIER 2 SERCO GROUND L1B M-Base THRESHOLD SWEEP ===", flush=True)
imgs_s, _, _ = ba.find_images("results/serco_130_vs_140/chips", st, lib)
img_by_scene = {}
for iid, layout, parts in imgs_s:
    folder = os.path.basename(os.path.dirname(parts[0][0]))
    img_by_scene[folder] = (iid, layout, parts)

@torch.no_grad()
def infer_probs_gpu(z_full, valid, stride=224, batch_size=64):
    _, H, W = z_full.shape
    prob_sum = np.zeros((6, H, W), dtype=np.float32)
    w_sum = np.zeros((H, W), dtype=np.float32)
    h1 = np.hanning(256).astype(np.float32)
    w2 = np.outer(h1, h1) + 1e-4
    ys = list(range(0, max(1, H - 256 + 1), stride))
    if ys[-1] != H - 256: ys.append(H - 256)
    xs = list(range(0, max(1, W - 256 + 1), stride))
    if xs[-1] != W - 256: xs.append(W - 256)
    coords = [(y, x) for y in ys for x in xs if valid[y:y+256, x:x+256].any()]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i+batch_size]
        batch = np.stack([z_full[:, y:y+256, x:x+256] for y, x in chunk], axis=0)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            probs = F.softmax(model(torch.from_numpy(batch).to(device)).float(), dim=1).cpu().numpy()
        for p, (y, x) in zip(probs, chunk):
            prob_sum[:, y:y+256, x:x+256] += p * w2
            w_sum[y:y+256, x:x+256] += w2
    return prob_sum / np.maximum(w_sum[None, :, :], 1e-6)

refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))
t2_out = {}

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    if scene not in img_by_scene:
        print(f"  SKIP {scene}: not in chips", flush=True)
        continue
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    rpc = lt.metadata(xmls[0]).get("rpc")
    iid, layout, parts = img_by_scene[scene]
    img = ba.Image(iid, layout, parts, lib)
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
    z_full = np.zeros((C, H, W), dtype=np.float32)
    val_full = np.zeros((H, W), dtype=bool)
    for r0 in range(0, H, 256):
        h = min(256, H - r0)
        blk = img.rows(r0, h)[:, :, :W].astype(np.float32)
        nod = np.zeros((h, W), bool)
        for v in nodata: nod |= (blk == v).all(0)
        if img.last_pad is not None: nod |= img.last_pad[:, :W] | (blk == 0).any(0)
        z = np.clip(((blk * gain + off) - n_mu) / n_sd, -z_clip, z_clip)
        z[:, nod] = 0.0
        z_full[:, r0:r0+h, :] = z
        val_full[r0:r0+h, :] = ~nod
    img.close()

    probs = infer_probs_gpu(z_full, val_full)
    cls = probs.argmax(axis=0)
    halo = binary_dilation((cls == 3) & val_full, structure=disk_kernel(10))
    p_burn = (probs[1] + probs[2]).astype(np.float32)
    p_burn[~val_full | halo] = 0.0
    n_val_full = int(val_full.sum())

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
            best = None
            for axes in ("row=sample", "row=line"):
                rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
                if ((rows >= 0) & (rows < p_burn.shape[0]) & (cols >= 0) & (cols < p_burn.shape[1])).mean() < 0.5:
                    continue
                w_pb = lt.warp(p_burn, rows, cols, order=0, fill=-1.0)
                b50 = (w_pb >= 0.50)
                iou50 = (b50 & ref_pad).sum() / max(1, (b50 | ref_pad).sum())
                if best is None or iou50 > best[0]:
                    best = (iou50, w_pb, ref_pad)
            if not best:
                continue
            _, w_pb, ref_pad = best
            roi_val = (w_pb >= 0.0)
            rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
            skey = f"{scene[:25]}__{rname}"
            rec = {"scene": scene, "ref": rname, "sweep": {}}
            for t in THRESHOLDS:
                b_roi = (w_pb >= t) & roi_val
                tp = int((b_roi & ref_pad).sum())
                fp = int((b_roi & (~ref_pad)).sum())
                fn = int(((~b_roi) & ref_pad).sum())
                full_px = int((p_burn >= t).sum())
                rec["sweep"][f"{t:.2f}"] = {
                    "roi_iou": round(tp / max(1, tp + fp + fn), 4),
                    "roi_rec": round(tp / max(1, tp + fn), 4),
                    "roi_burn_px": int(b_roi.sum()),
                    "full_burn_pct": round(100.0 * full_px / max(1, n_val_full), 4),
                }
            t2_out[skey] = rec
            sw = rec["sweep"]
            print(
                f"  {skey:42s} | t=0.50:{sw['0.50']['roi_iou']:.4f}({sw['0.50']['roi_burn_px']:,}) | "
                f"t=0.70:{sw['0.70']['roi_iou']:.4f}({sw['0.70']['roi_burn_px']:,}) | "
                f"t=0.80:{sw['0.80']['roi_iou']:.4f}({sw['0.80']['roi_burn_px']:,}) | "
                f"t=0.90:{sw['0.90']['roi_iou']:.4f}({sw['0.90']['roi_burn_px']:,})",
                flush=True,
            )

Path("results/grsl_exp1/exp1_tier1_tier2_sweep.json").write_text(json.dumps({"tier1": t1_out, "tier2": t2_out}, indent=2))
print("Saved -> results/grsl_exp1/exp1_tier1_tier2_sweep.json", flush=True)
