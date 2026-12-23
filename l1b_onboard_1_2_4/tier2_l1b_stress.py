"""Apples-to-apples OpenVINO FP16 benchmark on data/new_test_serco:
Compares Tier 2 (joint_p10_p90, zero calibration metadata) on unstretched L1B, Stretch A (IMH05-like),
and Stretch B (IMH01-like) directly against the ORIGINAL calibrated burnscar_pynas_r2f4.xml on proper L1B.

Run from repository root:
    python l1b_onboard_1_2_4/tier2_l1b_stress.py
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
import l1b_l1c_test as T  # noqa: E402

CCDB_ESUN = np.array([2081.0, 1815.0, 1555.0, 1424.0, 1286.0, 1181.0, 1027.0], dtype=np.float32)
STRETCH = {
    "A (IMH05-like)": ([11.8, 14.7, 22.5, 10.0, 11.0, 12.0, 30.3], [-234, -305, -586, -300, -320, -340, -812]),
    "B (IMH01-like)": ([6.8, 7.5, 8.5, 8.9, 9.6, 10.8, 13.8], [0, 0, 0, 0, 0, 0, 0]),
}
Z_MIN, Z_MAX = -5.0, 8.0
P_LO, P_HI = 10.0, 90.0


def load_ov_model(xml_path):
    try:
        from openvino.runtime import Core
    except ImportError:
        from openvino import Core
    core = Core()
    compiled = core.compile_model(str(xml_path), "CPU")
    return compiled


def joint_p10_p90_fast(arr, valid, stride=4):
    """Exact same <30ms / <5MB computation that will run on board in burnscar_app.py."""
    sub = arr[:, ::stride, ::stride]
    vsub = valid[::stride, ::stride]
    lo = np.zeros(7, dtype=np.float32)
    hi = np.zeros(7, dtype=np.float32)
    for b in range(7):
        v = sub[b][vsub]
        lo[b], hi[b] = np.percentile(v, [P_LO, P_HI])

    joint = vsub.copy()
    for b in range(7):
        joint &= (sub[b] > lo[b]) & (sub[b] < hi[b])

    use_joint = int(joint.sum()) >= 512
    mu = np.zeros(7, dtype=np.float32)
    sd = np.ones(7, dtype=np.float32)
    for b in range(7):
        m = joint if use_joint else (vsub & (sub[b] > lo[b]) & (sub[b] < hi[b]))
        t = sub[b][m]
        if t.size < 32:
            t = sub[b][vsub]
        mu[b] = float(t.mean())
        sd[b] = max(float(t.std()), 1e-4)
    return mu, sd


def infer_tiled(compiled, x_chw, valid, tile=256):
    """Static (1, 7, 256, 256) tiled inference matching ArgOS/Myriad X."""
    _, H, W = x_chw.shape
    pred = np.full((H, W), 255, dtype=np.uint8)
    out_layer = compiled.output(0)
    req = compiled.create_infer_request()

    for r0 in range(0, H, tile):
        r1 = min(r0 + tile, H)
        rh = r1 - r0
        for c0 in range(0, W, tile):
            c1 = min(c0 + tile, W)
            cw = c1 - c0
            if not valid[r0:r1, c0:c1].any():
                continue
            buf = np.zeros((1, 7, tile, tile), dtype=np.float32)
            buf[0, :, :rh, :cw] = x_chw[:, r0:r1, c0:c1]
            logits = req.infer({0: buf})[out_layer][0, :, :rh, :cw]
            pred[r0:r1, c0:c1] = logits.argmax(axis=0).astype(np.uint8)
    pred[~valid] = 255
    return pred


def burn_metrics(ref_map, pred_map, px_m=2.5):
    valid = (ref_map < 6) & (pred_map < 6)
    rb = (ref_map == 1) & valid
    pb = (pred_map == 1) & valid
    inter = int((rb & pb).sum())
    union = int((rb | pb).sum())
    rp, pp = int(rb.sum()), int(pb.sum())
    ha_per_px = (px_m * px_m) / 10000.0
    return dict(
        same_cls=float((ref_map[valid] == pred_map[valid]).mean()) if valid.any() else 0.0,
        iou=(inter / union) if union else (1.0 if rp == 0 and pp == 0 else 0.0),
        prec=(inter / pp) if pp else (1.0 if rp == 0 else 0.0),
        rec=(inter / rp) if rp else 1.0,
        ref_ha=rp * ha_per_px,
        pred_ha=pp * ha_per_px,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", default="data/new_test_serco")
    ap.add_argument("--out", default="results/l1b_tier2_stress")
    ap.add_argument("--base-model", default="deliveries/00_burnt-area-seg_20261019_L1C-flatsat/models/burnscar_pynas_r2f4.xml")
    ap.add_argument("--base-settings", default="argos_app/burnscar_l1b/app/model_input.json")
    ap.add_argument("--tier2-model", default="models/onboard_tier2/burnscar_pynas_r2f4_scaleinv/burnscar_pynas_r2f4_scaleinv.xml")
    ap.add_argument("--only")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads(Path(a.base_settings).read_text())
    b_mean = np.asarray(base_cfg["mean"], np.float32)[:, None, None]
    b_std = np.asarray(base_cfg["std"], np.float32)[:, None, None]
    b_clip = float(base_cfg.get("clip", 1.2))

    base_ov = load_ov_model(a.base_model)
    t2_ov = load_ov_model(a.tier2_model)

    P = T.pairs(a.folder, a.only)
    esun = None
    rows = []
    t0 = time.time()

    for key, z in P.items():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            if esun is None:
                _, xc = T.unpack(z["1C"], Path(tmp, "1C"))
                esun = T.metadata(xc)["esun"]
            bb, xb = T.unpack(z["1B"], Path(tmp, "1B"))
            refl, extra = T.l1b_reflectance(bb, T.metadata(xb), esun)

        valid = refl[0] > 0
        # 1. Calibrated baseline map
        x_base = (np.clip(refl, 0.0, b_clip) - b_mean) / b_std
        x_base[:, ~valid] = 0.0
        ref_map = infer_tiled(base_ov, x_base, valid)

        # 2. Tier 2 on unstretched L1B (zero calibration used)
        mu0, sd0 = joint_p10_p90_fast(refl, valid)
        z0 = np.clip((refl - mu0[:, None, None]) / sd0[:, None, None], Z_MIN, Z_MAX)
        z0[:, ~valid] = 0.0
        t2_clean = infer_tiled(t2_ov, z0, valid)
        m0 = burn_metrics(ref_map, t2_clean)
        rows.append(dict(scene=key, variant="Tier2_unstretched_vs_Calib", **m0))
        print(
            f"\n==== {key} (Calib proper L1B: {m0['ref_ha']:.1f} ha) ====\n"
            f"  Tier2 unstretched vs Calib : IoU {m0['iou']:.3f}  P {m0['prec']:.3f}  R {m0['rec']:.3f}  "
            f"area {m0['pred_ha']:.1f} ha  same {m0['same_cls']*100:.2f}%",
            flush=True,
        )

        # 3. Tier 2 on Stretch A (IMH05-like) & Stretch B (IMH01-like)
        if isinstance(esun, dict):
            keys = ["B", "G", "R", "RE1", "RE2", "RE3", "NIR"]
            vals = [esun.get(k, esun.get(k.lower())) for k in keys]
            if all(v is not None for v in vals):
                e_vec = np.asarray(vals, np.float32)
            else:
                num_vals = [float(v) for v in esun.values() if isinstance(v, (int, float, np.number))]
                e_vec = np.asarray(num_vals[1:8] if len(num_vals) == 8 else num_vals[:7], np.float32)
                if e_vec.size != 7:
                    e_vec = CCDB_ESUN
        else:
            arr_e = np.asarray(esun, dtype=object).ravel()
            try:
                f_e = np.asarray(arr_e, dtype=np.float32)
                e_vec = f_e[1:8] if f_e.size == 8 else (f_e if f_e.size == 7 else CCDB_ESUN)
            except (TypeError, ValueError):
                e_vec = CCDB_ESUN

        if isinstance(extra, dict):
            u_raw = extra.get("u", extra.get("U", 1.18))
            u_val = float(np.mean(u_raw)) if np.ndim(u_raw) > 0 else float(u_raw)
        elif np.isscalar(extra):
            u_val = float(extra)
        else:
            try:
                u_val = float(np.mean(extra))
            except Exception:
                u_val = 1.18
        rad = refl * (e_vec[:, None, None] / (np.pi * u_val))

        for name, (k, c) in STRETCH.items():
            v_raw = rad * np.asarray(k, np.float32)[:, None, None] + np.asarray(c, np.float32)[:, None, None]
            clip_pct = float((v_raw[:, valid] < 1.0).mean() * 100.0)
            v = np.clip(np.round(v_raw), 1, 65535).astype(np.float32)
            v[:, ~valid] = 0.0
            mu, sd = joint_p10_p90_fast(v, valid)
            zv = np.clip((v - mu[:, None, None]) / sd[:, None, None], Z_MIN, Z_MAX)
            zv[:, ~valid] = 0.0
            t2_str = infer_tiled(t2_ov, zv, valid)

            mc = burn_metrics(ref_map, t2_str)
            ms = burn_metrics(t2_clean, t2_str)
            rows.append(dict(scene=key, variant=f"Tier2_{name}_vs_Calib", **mc))
            print(
                f"  Tier2 {name:14s} vs Calib : IoU {mc['iou']:.3f}  P {mc['prec']:.3f}  R {mc['rec']:.3f}  "
                f"area {mc['pred_ha']:.1f} ha  (vs unstretched Tier2 IoU {ms['iou']:.3f}, {clip_pct:.1f}% clipped@1)",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(out / "tier2_vs_calibrated.csv", index=False)
    print(f"\nDone in {(time.time() - t0)/60:.1f} min. Saved {out / 'tier2_vs_calibrated.csv'}")
    print("\nSummary (fresh-burn IoU vs original calibrated L1B model):")
    print(df.pivot(index="scene", columns="variant", values="iou").round(3).to_string())


if __name__ == "__main__":
    main()