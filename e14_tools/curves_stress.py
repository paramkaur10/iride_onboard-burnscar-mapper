"""Stress curves: the map of the L1B when its input is degraded, on finer grids than the stress test of E1, so the
tolerances can be read as curves (inter-band calibration, band alignment, noise).

Run from the repository root (where l1b_l1c_test.py is), in the paper_fill environment, CPU only (~1-1.5 h):
    python e14_tools/curves_stress.py                    # data/new_test_serco -> results/l1b_curves

Same run as e1_fresh_l1b.py (fresh burn, the flown network, the measured L1B noise), with these variants in place of
those of the stress test; each is compared with the map of the properly converted L1B on the same grid:
  * gain on all bands together: x 0.80 ... 1.20 in steps of 0.05 (a common radiometric error);
  * gain on one band: each of the seven bands x 0.90, 0.95, 1.05, 1.10 (an inter-band calibration error);
  * gain on NIR, on red, and on the three red-edge bands together: x 0.80, 0.85, 1.15, 1.20;
  * band alignment: the red edge (three bands together) or NIR moved along the rows by 0.25 ... 3 px (bilinear, as the
    sub-pixel shifts of the paper), and every band moved by 0.5 px (the blur of the bilinear shift alone, a control);
  * noise: 1, 2, 3, 4, 6, 8 x the measured L1B noise.
Writes results/l1b_curves/: stress.csv (one row per acquisition and variant), summary.csv, the panels.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l1b_l1c_test as T  # noqa: E402
from e1_fresh_l1b import NAMES, load_sigma  # noqa: E402

GAINS_ALL = (0.80, 0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 1.20)
GAINS_ONE = (0.90, 0.95, 1.05, 1.10)
GAINS_GROUP = (0.80, 0.85, 1.15, 1.20)
GROUPS = {"NIR": (6,), "red": (2,), "red edge": (3, 4, 5)}
SHIFTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
NOISE = (1, 2, 3, 4, 6, 8)


def _nodata(x, refl):
    x[:, refl[0] == 0] = 0
    return x


def curve_variants(refl, md, esun, u, sigma=None):
    yield "proper conversion", "baseline", refl
    for g in GAINS_ALL:
        yield f"gain all x{g:.2f}", "gain all", refl * np.float32(g)
    for k, n in enumerate(NAMES):
        for g in GAINS_ONE:
            x = refl.copy()
            x[k] *= np.float32(g)
            yield f"gain {n} x{g:.2f}", "gain one band", x
    for n, ks in GROUPS.items():
        for g in GAINS_GROUP:
            x = refl.copy()
            for k in ks:
                x[k] *= np.float32(g)
            yield f"gain {n} x{g:.2f}", "gain one band", x
    for n, ks in (("red edge", (3, 4, 5)), ("NIR", (6,))):
        for s in SHIFTS:
            x = refl.copy()
            for k in ks:
                x[k] = ndimage.shift(refl[k], (s, 0), order=1, mode="nearest")
            yield f"offset {n} {s:g} px", "band offset", _nodata(x, refl)
    x = np.stack([ndimage.shift(refl[k], (0.5, 0), order=1, mode="nearest") for k in range(7)])
    yield "offset all 0.5 px (blur only)", "band offset", _nodata(x, refl)
    if sigma is not None:
        rng = np.random.default_rng(0)
        s = np.asarray(sigma, np.float32)[:, None, None]
        for k in NOISE:
            x = rng.standard_normal(refl.shape, dtype=np.float32)
            x *= np.float32(k) * s
            x += refl
            np.clip(x, 0.0001, None, out=x)
            yield f"noise {k} x measured", "noise", _nodata(x, refl)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco", help="the L1B and L1C zips")
    ap.add_argument("--out", default="results/l1b_curves")
    ap.add_argument("--only", help="only the acquisitions whose name contains this")
    ap.add_argument("--burn", default="1", help="burn classes, comma separated (default 1: fresh burn)")
    ap.add_argument("--sigma", help="L1B noise per band (JSON); default that of paper_prep2")
    ap.add_argument("--model")
    ap.add_argument("--settings")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T.BURN = tuple(int(c) for c in a.burn.split(","))
    sigma, src = load_sigma(([a.sigma] if a.sigma else []) + ["results/paper_prep2/noise_sigma_l1b.json",
                                                              "results/paper_prep2/l1b_flown/stress_noise_sigma.json",
                                                              "results/paper_prep/stress_noise_sigma.json"])
    print(f"burn = classes {T.BURN}; L1B noise: {src or 'not found (noise variants left out)'}", flush=True)
    n = sum(1 for _ in curve_variants(np.zeros((7, 2, 2), np.float32), None, None, 1.0, sigma))
    print(f"{n} variants per acquisition", flush=True)
    T.stress_variants = curve_variants
    net = T.load_network(".", a.model, a.settings)
    t0 = time.time()
    T.run(a.folder, out, net, ".", a.only, do_stress=True, sigma=sigma)
    print(f"\ndone in {(time.time() - t0) / 3600:.1f} h: {out}/stress.csv", flush=True)


if __name__ == "__main__":
    main()
