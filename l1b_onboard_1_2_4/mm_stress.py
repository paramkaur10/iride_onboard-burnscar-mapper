"""Tier 1 test: per-chip moment matching instead of a radiometric calibration, with the frozen network.

Run from the repository root (where l1b_l1c_test.py is):
    python l1b_onboard_1_2_4/mm_stress.py
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
import l1b_l1c_test as T  # noqa: E402

NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
CCDB_ESUN = np.array([2081.0, 1815.0, 1555.0, 1424.0, 1286.0, 1181.0, 1027.0], dtype=np.float32)

# on-board value per unit RADIANCE and offset, per band (IMH05 2026 and IMH01 2025)
STRETCH = {
    "A (IMH05-like)": ([11.8, 14.7, 22.5, 10.0, 11.0, 12.0, 30.3], [-234, -305, -586, -300, -320, -340, -812]),
    "B (IMH01-like)": ([6.8, 7.5, 8.5, 8.9, 9.6, 10.8, 13.8], [0, 0, 0, 0, 0, 0, 0]),
}
STATS = {}          # acquisition -> dict(trim=(mu, sd), med=(median, iqr)) per band
CURRENT = {"key": None}


def _esun_vec(esun):
    if isinstance(esun, (list, tuple, np.ndarray)):
        arr = np.asarray(esun, dtype=np.float32).ravel()
        if arr.size == 7:
            return arr
        if arr.size == 8:
            return arr[1:8]
    return CCDB_ESUN


def robust_stats(x, valid):
    out = {"trim": [], "med": []}
    for b in range(x.shape[0]):
        v = x[b][valid]
        lo, hi = np.percentile(v, [15, 75])
        t = v[(v >= lo) & (v <= hi)]
        out["trim"].append((float(t.mean()), float(t.std())))
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        out["med"].append((float(q50), float(q75 - q25)))
    return out


def reference(key, kind, land_only=True):
    others = [k for k in STATS if k != key]
    if land_only:
        land = [k for k in others if STATS[k]["trim"][6][0] >= 0.15]  # exclude water-dominated scenes
        if land:
            others = land
    return np.mean(np.array([STATS[k][kind] for k in others]), axis=0)  # (7, 2)


def matched(x, valid, ref, kind):
    s = robust_stats(x, valid)[kind]
    out = np.zeros_like(x, dtype=np.float32)
    for b in range(x.shape[0]):
        m, d = s[b]
        out[b] = (x[b] - m) / max(d, 1e-9) * ref[b, 1] + ref[b, 0]
    np.clip(out, 0.0001, None, out=out)
    out[:, ~valid] = 0
    return out


def mm_variants(refl, md, esun, u, sigma=None):
    key = CURRENT["key"]
    valid = refl[0] > 0
    yield "proper conversion", "baseline", refl

    ref_t = reference(key, "trim", land_only=True)
    ref_m = reference(key, "med", land_only=True)
    yield "MM 15-75 (land ref)", "moment matching", matched(refl, valid, ref_t, "trim")
    yield "MM median/IQR (land ref)", "moment matching", matched(refl, valid, ref_m, "med")

    s = robust_stats(refl, valid)["trim"]
    g = np.zeros_like(refl, dtype=np.float32)
    for b in range(7):
        g[b] = refl[b] / max(s[b][0], 1e-9) * ref_t[b, 0]
    g[:, ~valid] = 0
    yield "gain only (land ref)", "gain only", g

    # Convert reflectance -> radiance before applying on-board (k, c)
    e_vec = _esun_vec(esun)
    u_val = float(u) if np.ndim(u) == 0 else float(np.mean(u))
    rad = refl * (e_vec[:, None, None] / (np.pi * u_val))

    for name, (k, c) in STRETCH.items():
        v_raw = rad * np.asarray(k, np.float32)[:, None, None] + np.asarray(c, np.float32)[:, None, None]
        clip_pct = float((v_raw[:, valid] < 1.0).mean() * 100.0)
        v = np.clip(np.round(v_raw), 1, 65535).astype(np.float32)
        v[:, ~valid] = 0
        print(f"  {key} stretch {name}: {clip_pct:.2f}% valid px clipped at 1", flush=True)
        yield f"MM 15-75 after stretch {name}", "moment matching after stretch", matched(v, valid, ref_t, "trim")

    a = np.array([ref_t[b, 1] / max(s[b][1], 1e-9) for b in range(7)])
    off = np.array([ref_t[b, 0] - a[b] * s[b][0] for b in range(7)])
    print(
        f"  {key}: MM gain (land ref) {dict(zip(NAMES, a.round(3)))}, "
        f"offset {dict(zip(NAMES, off.round(4)))}; NIR/red gain ratio {a[6] / a[2]:.3f}",
        flush=True,
    )


def prepass(folder, out, only):
    import rasterio  # noqa: F401
    P = T.pairs(folder, only)
    esun = None
    for key, z in P.items():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            if esun is None:
                _, xc = T.unpack(z["1C"], Path(tmp, "1C"))
                esun = T.metadata(xc)["esun"]
            bb, xb = T.unpack(z["1B"], Path(tmp, "1B"))
            refl, _ = T.l1b_reflectance(bb, T.metadata(xb), esun)
        valid = refl[0] > 0
        STATS[key] = robust_stats(refl, valid)
        land_tag = "LAND" if STATS[key]["trim"][6][0] >= 0.15 else "WATER"
        print(
            f"  stats {key} [{land_tag}]: trimmed mean "
            + ", ".join(f"{n} {m:.3f}" for n, (m, _) in zip(NAMES, STATS[key]["trim"])),
            flush=True,
        )
    return P


def summarise(out):
    d = pd.read_csv(out / "stress.csv")
    base = d[d.variant == "proper conversion"].set_index("scene").burn_ha
    big = set(base[base >= 5].index)
    rows = []
    for (grp, v), G in d.groupby(["group", "variant"], sort=False):
        rows.append(
            dict(
                group=grp,
                variant=v,
                pooled=G.burn_inter_px.sum() / max(G.burn_union_px.sum(), 1),
                worst=G[G.scene.isin(big)].burn_iou.min(),
                mean_big=G[G.scene.isin(big)].burn_iou.mean(),
                area=G.burn_ha.sum() / G.burn_ha_proper.sum(),
            )
        )
    V = pd.DataFrame(rows)
    V.to_csv(out / "mm_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nfresh-burn IoU against proper conversion (worst / mean: acquisitions >= 5 ha):\n" + V.round(3).to_string(index=False))
    per = d.pivot_table(index="scene", columns="variant", values="burn_iou")
    print("\nper acquisition:\n" + per.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco")
    ap.add_argument("--out", default="results/l1b_mm_v2")
    ap.add_argument("--only")
    ap.add_argument("--model")
    ap.add_argument("--settings")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summary_only:
        summarise(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    T.BURN = (1,)
    print("pre-pass: robust statistics of the properly converted L1B of every acquisition", flush=True)
    prepass(a.folder, out, a.only)
    T.stress_variants = mm_variants
    orig = T.stress

    def stress(key, *args, **kw):
        CURRENT["key"] = key
        return orig(key, *args, **kw)

    T.stress = stress
    net = T.load_network(".", a.model, a.settings)
    t0 = time.time()
    T.run(a.folder, out, net, ".", a.only, do_stress=True, sigma=None)
    print(f"\ndone in {(time.time() - t0) / 60:.0f} min", flush=True)
    summarise(out)


if __name__ == "__main__":
    main()