import json, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "pyqnas/src")
sys.path.insert(0, "l1b_onboard_1_2_4")

import l1b_l1c_test as T
import tier2_l1b_stress as S
from finetune_scale_inv import load_base_model

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = True
device = torch.device("cuda")

base_cfg = json.loads(Path("argos_app/burnscar_l1b/app/model_input.json").read_text())
b_mean = np.asarray(base_cfg["mean"], np.float32)[:, None, None]
b_std = np.asarray(base_cfg["std"], np.float32)[:, None, None]
b_clip = float(base_cfg.get("clip", 1.2))

base_net, _ = load_base_model("models/onboard/burnscar_pynas_r2f4/burnscar_pynas_r2f4.pt", device)
t2_net, _ = load_base_model("models/onboard_tier2/burnscar_pynas_r2f4_scaleinv/burnscar_pynas_r2f4_scaleinv.pt", device)
base_net.float().eval()
t2_net.float().eval()

# Precision sanity check for upcoming training
x_test = torch.randn(16, 7, 256, 256, device=device)
def otsu_land_mask(nir_1d, eta_thresh=0.75):
    if nir_1d.size < 16:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    v = nir_1d[::max(1, nir_1d.size // 4096)]
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=128, range=(float(lo), float(hi)))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p); w1 = 1.0 - w0
    mu_t = np.sum(p * centers)
    mu0 = np.cumsum(p * centers) / np.maximum(w0, 1e-12)
    mu1 = (mu_t - np.cumsum(p * centers)) / np.maximum(w1, 1e-12)
    var_b = w0 * w1 * (mu0 - mu1) ** 2
    var_t = np.sum(p * (centers - mu_t) ** 2)
    idx = int(np.argmax(var_b))
    eta = float(var_b[idx] / max(var_t, 1e-12))
    if eta >= eta_thresh:
        keep = nir_1d >= float(centers[idx])
        if float(keep.mean()) >= 0.05:
            return keep, eta
    return np.ones(nir_1d.shape, dtype=bool), eta

def norm_stats(arr, valid, mode, stride=4):
    sub = arr[:, ::stride, ::stride]
    vsub = valid[::stride, ::stride]
    if mode == "A_no_otsu_joint":
        mu, sd = S.joint_p10_p90_fast(arr, valid, stride=stride)
        return mu, sd, -5.0, 8.0, 0.0, 1.0
    vals = sub[:, vsub].astype(np.float32)
    eta_thr = 0.55 if mode == "D_otsu55_joint" else 0.75
    keep, eta = otsu_land_mask(vals[-1], eta_thresh=eta_thr)
    land = vals[:, keep] if keep.any() else vals
    kept = float(keep.mean())
    lo = np.percentile(land, 10.0, axis=1)
    hi = np.percentile(land, 90.0, axis=1)
    if mode == "B_app_otsu_iqr":
        mu = 0.5 * (lo + hi)
        sd = np.maximum((hi - lo) / 2.563, 1e-4)
        return mu.astype(np.float32), sd.astype(np.float32), -5.0, 5.0, eta, kept
    joint = np.ones(land.shape[1], dtype=bool)
    for b in range(7):
        joint &= (land[b] > lo[b]) & (land[b] < hi[b])
    use_joint = int(joint.sum()) >= 512
    mu = np.zeros(7, np.float32); sd = np.ones(7, np.float32)
    for b in range(7):
        t = land[b, joint] if use_joint else land[b, (land[b] > lo[b]) & (land[b] < hi[b])]
        if t.size < 32:
            t = land[b]
        mu[b] = float(t.mean()); sd[b] = max(float(t.std()), 1e-4)
    return mu, sd, -5.0, 8.0, eta, kept

@torch.no_grad()
def infer_gpu(net, x_chw, valid, tile=256, bsz=16):
    _, H, W = x_chw.shape
    pred = np.full((H, W), 255, dtype=np.uint8)
    coords, tiles = [], []
    for r0 in range(0, H, tile):
        r1 = min(r0 + tile, H); rh = r1 - r0
        for c0 in range(0, W, tile):
            c1 = min(c0 + tile, W); cw = c1 - c0
            if not valid[r0:r1, c0:c1].any():
                continue
            buf = np.zeros((7, tile, tile), np.float32)
            buf[:, :rh, :cw] = x_chw[:, r0:r1, c0:c1]
            tiles.append(buf); coords.append((r0, r1, c0, c1, rh, cw))
    for i in range(0, len(tiles), bsz):
        bx = torch.from_numpy(np.stack(tiles[i:i+bsz])).to(device, dtype=torch.float32)
        out = net(bx).argmax(1).cpu().numpy().astype(np.uint8)
        for p, (r0, r1, c0, c1, rh, cw) in zip(out, coords[i:i+bsz]):
            pred[r0:r1, c0:c1] = p[:rh, :cw]
    pred[~valid] = 255
    return pred

t0 = time.time()
pairs = T.pairs("data/new_test_serco", None)
esun = None
rows = []
print("\n=== SCENE OTSU DIAGNOSTICS ===")
for key, z in pairs.items():
    with tempfile.TemporaryDirectory() as tmp:
        if esun is None:
            _, xc = T.unpack(z["1C"], Path(tmp, "1C"))
            esun = T.metadata(xc)["esun"]
        bb, xb = T.unpack(z["1B"], Path(tmp, "1B"))
        refl, extra = T.l1b_reflectance(bb, T.metadata(xb), esun)
    valid = refl[0] > 0
    x_base = (np.clip(refl, 0.0, b_clip) - b_mean) / b_std
    x_base[:, ~valid] = 0.0
    ref_map = infer_gpu(base_net, x_base, valid)
    ref_water = float(((ref_map == 5) & valid).sum() / max(valid.sum(), 1) * 100)
    ref_cloud = float(((ref_map == 3) & valid).sum() / max(valid.sum(), 1) * 100)

    e_vec = S.CCDB_ESUN
    u_raw = extra.get("u", extra.get("U", 1.18)) if isinstance(extra, dict) else (extra if np.isscalar(extra) else np.mean(extra))
    u_val = float(np.mean(u_raw)) if np.ndim(u_raw) > 0 else float(u_raw)
    rad = refl * (e_vec[:, None, None] / (np.pi * u_val))

    variants = [("unstretched", refl)]
    for name, (k, c) in S.STRETCH.items():
        v = np.clip(np.round(rad * np.asarray(k, np.float32)[:, None, None] + np.asarray(c, np.float32)[:, None, None]), 1, 65535).astype(np.float32)
        v[:, ~valid] = 0.0
        variants.append((name.split()[0], v))

    for vname, arr in variants:
        for mode in ("A_no_otsu_joint", "B_app_otsu_iqr", "C_otsu_joint", "D_otsu55_joint"):
            mu, sd, zlo, zhi, eta, kept = norm_stats(arr, valid, mode)
            if vname == "unstretched" and mode in ("C_otsu_joint", "D_otsu55_joint"):
                print(f"  {key} [{mode:14s}] water={ref_water:4.1f}% cloud={ref_cloud:4.1f}%  eta={eta:.3f}  kept={kept*100:5.1f}%")
            z_in = np.clip((arr - mu[:, None, None]) / sd[:, None, None], zlo, zhi)
            z_in[:, ~valid] = 0.0
            pm = infer_gpu(t2_net, z_in, valid)
            m = S.burn_metrics(ref_map, pm)
            rows.append(dict(scene=key, variant=vname, mode=mode, **m))

df = pd.DataFrame(rows)
print(f"\nDone in {time.time()-t0:.1f}s\n")
print("=== BURN IoU vs CALIBRATED REF ===")
print(df.pivot(index=["scene", "variant"], columns="mode", values="iou").round(3).to_string())
print("\n=== SAME-CLASS % vs CALIBRATED REF ===")
print((df.pivot(index=["scene", "variant"], columns="mode", values="same_cls") * 100).round(2).to_string())
print("\n=== PREDICTED BURN HA vs REF HA ===")
ref_ha = df[df["mode"] == "A_no_otsu_joint"].set_index(["scene", "variant"])["ref_ha"].round(1)
ha_tbl = df.pivot(index=["scene", "variant"], columns="mode", values="pred_ha").round(1)
ha_tbl.insert(0, "ref_ha", ref_ha)
print(ha_tbl.to_string())
