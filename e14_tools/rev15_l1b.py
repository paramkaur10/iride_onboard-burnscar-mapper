"""Revision batch, part 1 (the L1B test once more, CPU, ~40 min):

  a) NIR-to-red tolerance: red or NIR alone x (1 +- 1, 2, 3, 4 %) against the map of the properly converted L1B, so
     the calibration requirement becomes one number (the curves of Fig. 5 start at 5 %);
  b) placement by chip matching, tested instead of inferred: the L1B placed with its RPCs alone, then moved by one
     shift measured on small chips (2.5 km) against a reference image at 10 m, and the offset left against the L1C
     measured over the whole image. References: Sentinel-2 L2A B08 of another date (the closest clear one within
     45 days, Earth Search), and the L1C of the same acquisition degraded to 10 m (the best case). Also the RPCs
     alone and the full registration of the paper, for comparison.

Run from the repository root (where l1b_l1c_test.py is), in the paper_fill environment:
    python e14_tools/rev15_l1b.py          # -> results/rev15/l1b/{stress.csv, chip_placement.csv}
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "paper_fill"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l1b_l1c_test as T  # noqa: E402
from e1_fresh_l1b import load_sigma  # noqa: E402

STEPS = (0.01, 0.02, 0.03, 0.04)
CHIP = 1024                     # L1C pixels (2.5 m): a 2.56 km chip
F = 4                           # 2.5 m -> 10 m


def ratio_variants(refl, md, esun, u, sigma=None):
    yield "proper conversion", "baseline", refl
    for k, name in ((2, "red"), (6, "nir")):
        for p in STEPS:
            for g in (1 - p, 1 + p):
                x = refl.copy()
                x[k] *= np.float32(g)
                yield f"gain {name} x{g:.2f}", "NIR/red", x


def _down(a, f=F):
    H, W = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:H, :W].reshape(H // f, f, W // f, f).mean((1, 3))


def _chip_shift(ref, mov, valid, centres):
    """Median (dy, dx) in L1C pixels over the chips at centres, with ref(r, c) ~ mov(r + dy, c + dx), measured at
    10 m on gradient images; and the chips used."""
    est = []
    for (rc, cc) in centres:
        r0, c0 = int(rc - CHIP // 2), int(cc - CHIP // 2)
        if r0 < 0 or c0 < 0 or r0 + CHIP > ref.shape[0] or c0 + CHIP > ref.shape[1]:
            continue
        v = valid[r0:r0 + CHIP, c0:c0 + CHIP]
        if v.mean() < 0.95:
            continue
        a = _down(np.nan_to_num(ref[r0:r0 + CHIP, c0:c0 + CHIP]).astype(np.float32))
        b = _down(mov[r0:r0 + CHIP, c0:c0 + CHIP].astype(np.float32))
        dy, dx, p = T.phase_shift(T.grad(a), T.grad(b))
        if p >= 0.05:
            est.append((dy * F, dx * F, p))
    if not est:
        return None, 0
    e = np.asarray(est)
    return (float(np.median(e[:, 0])), float(np.median(e[:, 1]))), len(e)


def _left(l1c_nir, l1c_valid, l1b_nir, rows, cols, px):
    """Offset left between the placed L1B and the L1C, over the whole image (median and 95th percentile, m)."""
    mov = T.warp(l1b_nir, rows, cols)
    fdy, fdx, share, res = T.displacement(l1c_nir, mov, l1c_valid & (mov > 0))
    d = np.hypot(fdy, fdx)[l1c_valid & (mov > 0)]
    return dict(left_median_m=float(np.median(d) * px) if d.size else np.nan,
                left_p95_m=float(np.percentile(d, 95) * px) if d.size else np.nan, windows_matched=share)


def _sentinel2_nir(Tr, crs, shape, t, log):
    """Sentinel-2 L2A B08 on the L1C grid (nearest), the closest date to t (not the same day) with >= 80 % clear
    pixels over the area, within 45 days; (array or None, item id, days apart)."""
    try:
        from pystac_client import Client
        import rasterio
        from rasterio.warp import transform_bounds
        import s2 as S2
    except Exception as e:
        log(f"  Sentinel-2 not available ({e})")
        return None, None, None
    H, W = shape
    b = (Tr.c, Tr.f + H * Tr.e, Tr.c + W * Tr.a, Tr.f)
    b4326 = transform_bounds(crs, "EPSG:4326", *b, densify_pts=21)
    cli = Client.open(S2.STAC)
    s = cli.search(collections=["sentinel-2-l2a"], bbox=b4326,
                   datetime=f"{t - pd.Timedelta(days=45):%Y-%m-%d}/{t + pd.Timedelta(days=45):%Y-%m-%d}",
                   query={"eo:cloud_cover": {"lt": 30}}, max_items=100)
    items = sorted(S2.items_of(s), key=lambda it: abs(pd.Timestamp(it.datetime).tz_convert(None) - t))
    for it in items:
        days = (pd.Timestamp(it.datetime).tz_convert(None) - t).total_seconds() / 86400
        if abs(days) < 1:
            continue
        with rasterio.Env(**S2.GDAL_ENV):
            cs, _ = S2.clear_share(it, b4326)
            if cs < 0.8:
                continue
            a, _, _ = S2.read_band(it, "nir", b4326, grid=(Tr, (H, W), crs))
        a = a.astype(np.float32)
        a[a == 0] = np.nan
        return a, it.id, round(days, 1)
    return None, None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco")
    ap.add_argument("--out", default="results/rev15/l1b")
    ap.add_argument("--only")
    ap.add_argument("--model")
    ap.add_argument("--settings")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T.BURN = (1,)
    sigma, _ = load_sigma(["results/paper_prep2/noise_sigma_l1b.json"])
    rows, cur = [], {}
    run_one, place = T.run_one, T.place_l1b

    def log(m):
        print(m, flush=True)

    def run_one_(key, *args, **kw):
        cur["key"] = key
        return run_one(key, *args, **kw)

    def place_(l1c_nir, l1c_valid, Tr, crs, l1b_nir, rpc, h):
        rr, cc, geo = place(l1c_nir, l1c_valid, Tr, crs, l1b_nir, rpc, h)
        key = cur.get("key")
        try:
            px = abs(Tr.a)
            H, W = l1c_nir.shape
            r0, c0 = T.l1c_to_l1b(Tr, crs, (H, W), rpc, h, geo["axes"])
            mov0 = T.warp(l1b_nir, r0, c0)
            rec = dict(scene=key)
            for k, v in _left(l1c_nir, l1c_valid, l1b_nir, r0, c0, px).items():
                rec[f"rpc_{k}"] = v
            for k, v in _left(l1c_nir, l1c_valid, l1b_nir, rr, cc, px).items():
                rec[f"registered_{k}"] = v
            centres = [(H * fy, W * fx) for fy in (0.3, 0.5, 0.7) for fx in (0.3, 0.5, 0.7)]
            refs = {"L1C at 10 m (same date)": l1c_nir.astype(np.float32)}
            m = re.search(r"(\d{8}T\d{6})", str(key))
            if m:
                s2, sid, days = _sentinel2_nir(Tr, crs, (H, W), pd.Timestamp(m.group(1)), log)
                rec.update(s2_item=sid, s2_days=days)
                if s2 is not None:
                    refs["Sentinel-2 B08 (other date)"] = s2
            for name, ref in refs.items():
                tag = "s2" if name.startswith("Sentinel") else "l1c10"
                valid = l1c_valid & (mov0 > 0) & np.isfinite(ref)
                for how, cs in (("one chip", centres[4:5]), ("nine chips", centres)):
                    sh, n = _chip_shift(ref, mov0, valid, cs)
                    k2 = f"{tag}_{'1' if how == 'one chip' else '9'}chip"
                    if sh is None:
                        rec[f"{k2}_chips"] = 0
                        continue
                    r1, c1 = T.shift_fields(r0, c0, np.full((H, W), sh[0], np.float32),
                                            np.full((H, W), sh[1], np.float32))
                    rec[f"{k2}_chips"] = n
                    for k, v in _left(l1c_nir, l1c_valid, l1b_nir, r1, c1, px).items():
                        rec[f"{k2}_{k}"] = v
            log("  placement: RPCs alone {:.0f} m; one chip vs Sentinel-2 {} m; vs L1C at 10 m {} m; registered {:.1f} m"
                .format(rec.get("rpc_left_median_m", np.nan), f"{rec.get('s2_1chip_left_median_m', np.nan):.1f}",
                        f"{rec.get('l1c10_1chip_left_median_m', np.nan):.1f}",
                        rec.get("registered_left_median_m", np.nan)))
        except Exception as e:
            traceback.print_exc()
            rec = dict(scene=key, error=repr(e)[:300])
        rows.append(rec)
        pd.DataFrame(rows).to_csv(out / "chip_placement.csv", index=False)
        return rr, cc, geo

    T.run_one, T.place_l1b, T.stress_variants = run_one_, place_, ratio_variants
    net = T.load_network(".", a.model, a.settings)
    t0 = time.time()
    T.run(a.folder, out, net, ".", a.only, do_stress=True, sigma=sigma)
    print(f"\ndone in {(time.time() - t0) / 3600:.1f} h", flush=True)
    # summaries
    d = pd.read_csv(out / "stress.csv")
    base = d[d.variant == "proper conversion"].set_index("scene").burn_ha
    big = set(base[base >= 5].index)
    S = []
    for v, G in d.groupby("variant", sort=False):
        S.append(dict(variant=v, pooled=G.burn_inter_px.sum() / G.burn_union_px.sum(),
                      worst=G[G.scene.isin(big)].burn_iou.min(), area=G.burn_ha.sum() / G.burn_ha_proper.sum()))
    S = pd.DataFrame(S)
    S.to_csv(out / "nir_red_summary.csv", index=False)
    print("\nNIR/red tolerance (worst: acquisitions with >= 5 ha):\n" + S.round(3).to_string(index=False))
    if rows:
        P = pd.DataFrame(rows)
        cols = [c for c in P.columns if c.endswith("left_median_m") or c.endswith("left_p95_m") or c in ("scene", "s2_days")]
        print("\nplacement, offset left against the L1C (m):\n" + P[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
