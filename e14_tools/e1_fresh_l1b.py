"""E1: the L1B test again, with the burn class of the paper (fresh burn only), and the geolocation error of the L1B
when it is placed with its RPCs alone.

Run from the repository root (where l1b_l1c_test.py is), in the paper_fill environment, CPU only:
    python e14_tools/e1_fresh_l1b.py                       # data/new_test_serco -> results/l1b_fresh

It is the same run as the L1B test of paper_prep2 (the flown network, stress test with the measured L1B noise), with
two changes:
  * burn = fresh burn (class 1) in every comparison, as in the paper since v12 (before: fresh or old, classes 1-2);
  * each placement of an L1B on the L1C grid is recorded in placement_rpc.csv: the shift the RPCs alone leave
    (global, at the image centre) and the full displacement field that the placement applies (relief included),
    in metres. This is the geolocation error of a map made on board from L1B and placed with its RPCs.

Writes results/l1b_fresh/: summary.csv, stress.csv, placement_rpc.csv, the maps on the L1C grid and the panels.
Then:  PAPER_FILL_BURN=1 python paper_fill/run.py --out results/paper_fill_fresh --l1b-maps results/l1b_fresh \
           --stress results/l1b_fresh/stress.csv --stages l1b,figures,tables --draft ~/jag_e14
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
import l1b_l1c_test as T  # noqa: E402

NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
GSD_L1B = 2.85        # m, the L1B pixel (2.85 x 2.84 m in the metadata of the six acquisitions)


def load_sigma(paths):
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        try:
            r = json.load(open(p))
            s = r.get("sigma", r)
            v = np.asarray([float(s[n]) for n in NAMES], np.float32)
            if np.all(np.isfinite(v)) and np.all(v > 0):
                return v, str(p)
        except Exception:
            pass
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco", help="the L1B and L1C zips")
    ap.add_argument("--out", default="results/l1b_fresh")
    ap.add_argument("--only", help="only the acquisitions whose name contains this")
    ap.add_argument("--burn", default="1", help="burn classes, comma separated (default 1: fresh burn)")
    ap.add_argument("--sigma", help="L1B noise per band (JSON); default that of paper_prep2")
    ap.add_argument("--no-stress", action="store_true", help="Table 7 and the placement only (about a third of the time)")
    ap.add_argument("--model")
    ap.add_argument("--settings")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T.BURN = tuple(int(c) for c in a.burn.split(","))
    print(f"burn = classes {T.BURN}", flush=True)

    sigma, src = (None, None) if a.no_stress else load_sigma(
        ([a.sigma] if a.sigma else []) + ["results/paper_prep2/noise_sigma_l1b.json",
                                          "results/paper_prep2/l1b_flown/stress_noise_sigma.json",
                                          "results/paper_prep/stress_noise_sigma.json"])
    if not a.no_stress:
        print(f"L1B noise for the stress test: {src}" if src else
              "no measured L1B noise found: the stress test without the variants in multiples of it", flush=True)

    cur, rows = {}, []
    run_one, place = T.run_one, T.place_l1b

    def run_one_(key, *args, **kw):
        cur["key"] = key
        return run_one(key, *args, **kw)

    def place_(l1c_nir, l1c_valid, Tr, crs, l1b_nir, rpc, h):
        rr, cc, geo = place(l1c_nir, l1c_valid, Tr, crs, l1b_nir, rpc, h)
        try:
            from rasterio.warp import transform as warp_xy
            px = abs(Tr.a)
            dy, dx = geo["global_shift"]
            H, W = l1c_nir.shape
            step = 64
            R, C = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
            x, y = Tr.c + (C + 0.5) * Tr.a, Tr.f + (R + 0.5) * Tr.e
            lon, lat = warp_xy(crs, "EPSG:4326", x.ravel().tolist(), y.ravel().tolist())
            line, samp = T.rpc_image(rpc, np.asarray(lon), np.asarray(lat), h)
            r0, c0 = T.to_rowcol(line.reshape(R.shape), samp.reshape(R.shape), geo["axes"])
            ok = l1c_valid[R, C]
            d = np.hypot(rr[R, C] - r0, cc[R, C] - c0)[ok] * GSD_L1B
            rec = dict(scene=cur.get("key"), axes=geo["axes"], peak=geo["global_peak"], l1c_px_m=px,
                       rpc_shift_dy_px=dy, rpc_shift_dx_px=dx, rpc_shift_m=float(np.hypot(dy, dx) * px),
                       displacement_median_m=float(np.median(d)) if d.size else np.nan,
                       displacement_p95_m=float(np.percentile(d, 95)) if d.size else np.nan,
                       displacement_max_m=float(d.max()) if d.size else np.nan,
                       height_used_m=float(h), patches_ok=geo["patches_ok"],
                       residual_after_placement_m=float(geo["residual_px"] * px))
            print(f"  RPC alone: shift {rec['rpc_shift_m']:.1f} m at the centre; displacement applied "
                  f"{rec['displacement_median_m']:.1f} m median, {rec['displacement_p95_m']:.1f} m p95 "
                  f"(relief at a constant height of {h:.0f} m included)", flush=True)
        except Exception as e:
            rec = dict(scene=cur.get("key"), error=repr(e))
            print(f"  placement not recorded ({e})", flush=True)
        rows.append(rec)
        pd.DataFrame(rows).to_csv(out / "placement_rpc.csv", index=False)
        return rr, cc, geo

    T.run_one, T.place_l1b = run_one_, place_
    net = T.load_network(".", a.model, a.settings)
    t0 = time.time()
    T.run(a.folder, out, net, ".", a.only, do_stress=not a.no_stress, sigma=sigma)
    if rows:
        D = pd.DataFrame(rows)
        if "rpc_shift_m" in D:
            print("\ngeolocation of the L1B with its RPCs alone (against the L1C):\n"
                  + D[[c for c in ("scene", "rpc_shift_m", "displacement_median_m", "displacement_p95_m",
                                   "residual_after_placement_m") if c in D]].round(1).to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 3600:.1f} h: {out}", flush=True)


if __name__ == "__main__":
    main()
