"""Combined stress test: the departures the on-board input carries at the same time, against the map of the properly
converted L1B. Each departure was tolerated alone; does the network tolerate them together?

  * registration left after the app's on-board registration: every band moved against red by a sub-pixel amount in a
    random direction, fixed per band (blue, green 0.25 px; red edge and NIR 0.5 px, "typical", or 1 px, "worst" -
    the median and 90th percentile left on the Loom v1 chips after the app's registration were 0.3 and about 1 px);
  * the red edge at full resolution, as on board: its noise doubled (sqrt(3) x the measured L1B noise added);
  * a calibration error on every band at once, independent between bands: gain 1 + e, e uniform in [-L, +L] for
    L = 2, 3 and 5 %, five draws each (the same draws with and without the other departures, so they pair up).

Run from the repository root (where l1b_l1c_test.py is), in the paper_fill environment, CPU only (~45 min):
    python e14_tools/combined_stress.py                    # data/new_test_serco -> results/l1b_combined
Writes results/l1b_combined/: stress.csv, combined_summary.csv, and prints the summary.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l1b_l1c_test as T  # noqa: E402
from e1_fresh_l1b import load_sigma  # noqa: E402

LEVELS = (0.02, 0.03, 0.05)
DRAWS = 5
SHIFT = {"typical": {0: 0.25, 1: 0.25, 3: 0.5, 4: 0.5, 5: 0.5, 6: 0.5},
         "worst": {0: 0.25, 1: 0.25, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0}}


def _gains(level, i):
    rng = np.random.default_rng(1000 + i)
    return 1 + level * rng.uniform(-1, 1, 7)


def _moved(refl, amounts, seed=7):
    rng = np.random.default_rng(seed)
    x = refl.copy()
    for k, a in amounts.items():
        ang = rng.uniform(0, 2 * math.pi)
        x[k] = ndimage.shift(refl[k], (a * math.sin(ang), a * math.cos(ang)), order=1, mode="nearest")
    x[:, refl[0] == 0] = 0
    return x


def _red_edge_noise(x, refl, sigma, seed=11):
    if sigma is None:
        return x
    rng = np.random.default_rng(seed)
    s = np.asarray(sigma, np.float32)[3:6, None, None]
    add = rng.standard_normal((3,) + refl.shape[1:], dtype=np.float32) * np.float32(math.sqrt(3.0)) * s
    x[3:6] += add
    np.clip(x, 0.0001, None, out=x)
    x[:, refl[0] == 0] = 0
    return x


def combined_variants(refl, md, esun, u, sigma=None):
    yield "proper conversion", "baseline", refl
    onboard = {}
    for name, amounts in SHIFT.items():
        x = _red_edge_noise(_moved(refl, amounts), refl, sigma)
        onboard[name] = x
        yield f"registration {name} + red-edge noise", "on-board input, no calibration error", x
    for L in LEVELS:
        for i in range(DRAWS):
            g = _gains(L, i).astype(np.float32)[:, None, None]
            yield f"calibration {L:.0%} draw {i}", f"calibration {L:.0%} alone", refl * g
            yield f"typical + calibration {L:.0%} draw {i}", f"on-board typical + calibration {L:.0%}", onboard["typical"] * g
    for i in range(DRAWS):
        g = _gains(0.05, i).astype(np.float32)[:, None, None]
        yield f"worst + calibration 5% draw {i}", "on-board worst + calibration 5%", onboard["worst"] * g


def summarise(out):
    d = pd.read_csv(out / "stress.csv")
    base = d[d.variant == "proper conversion"].set_index("scene").burn_ha
    big = set(base[base >= 5].index)
    rows = []
    for (grp, v), G in d.groupby(["group", "variant"], sort=False):
        rows.append(dict(group=grp, variant=v, pooled=G.burn_inter_px.sum() / G.burn_union_px.sum(),
                         worst=G[G.scene.isin(big)].burn_iou.min(), area=G.burn_ha.sum() / G.burn_ha_proper.sum()))
    V = pd.DataFrame(rows)
    S = V.groupby("group", sort=False).agg(variants=("variant", "count"), pooled_mean=("pooled", "mean"),
                                           pooled_min=("pooled", "min"), worst_mean=("worst", "mean"),
                                           worst_min=("worst", "min"), area_min=("area", "min"),
                                           area_max=("area", "max"),
                                           draws_at_090=("worst", lambda w: f"{int((w >= 0.9).sum())}/{len(w)}"))
    V.to_csv(out / "combined_variants.csv", index=False)
    S.to_csv(out / "combined_summary.csv")
    pd.set_option("display.width", 200)
    print("\ncombined stress test (fresh-burn IoU against the proper conversion; worst: the worst of the acquisitions "
          "with >= 5 ha; draws_at_090: draws whose worst acquisition stays at 0.90 or above):\n"
          + S.round(3).to_string())
    for L in LEVELS:
        g = np.array([_gains(L, i) for i in range(DRAWS)])
        print(f"calibration {L:.0%}: NIR/red ratio error of the draws: "
              + ", ".join(f"{100 * (r - 1):+.1f}%" for r in g[:, 6] / g[:, 2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco")
    ap.add_argument("--out", default="results/l1b_combined")
    ap.add_argument("--only")
    ap.add_argument("--sigma")
    ap.add_argument("--model")
    ap.add_argument("--settings")
    ap.add_argument("--summary-only", action="store_true", help="only print the summary of an earlier run")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summary_only:
        summarise(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    T.BURN = (1,)
    sigma, src = load_sigma(([a.sigma] if a.sigma else []) + ["results/paper_prep2/noise_sigma_l1b.json",
                                                              "results/paper_prep2/l1b_flown/stress_noise_sigma.json",
                                                              "results/paper_prep/stress_noise_sigma.json"])
    print(f"burn = fresh; L1B noise: {src or 'not found (no red-edge noise added)'}", flush=True)
    n = sum(1 for _ in combined_variants(np.zeros((7, 4, 4), np.float32), None, None, 1.0, sigma))
    print(f"{n} variants per acquisition", flush=True)
    T.stress_variants = combined_variants
    net = T.load_network(".", a.model, a.settings)
    t0 = time.time()
    T.run(a.folder, out, net, ".", a.only, do_stress=True, sigma=sigma)
    print(f"\ndone in {(time.time() - t0) / 3600:.1f} h", flush=True)
    summarise(out)


if __name__ == "__main__":
    main()
