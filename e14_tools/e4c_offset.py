"""E4c: is the flatsat map moved against the ground run? (The VPU computes the resize layers with the asymmetric
convention, E4b; that moves features by a fraction of a pixel at each resize layer.) Per flatsat scene: the shift
(rows, cols, up to +-20 px) of the flatsat map that best matches the ground run, by burn IoU and by share of pixels
alike. CPU, a few minutes. Run from the repository root:
    PAPER_FILL_BURN=1 python e14_tools/e4c_offset.py   -> results/paper_fill_fresh/upsample/flatsat_offset.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "paper_fill")
sys.path.insert(0, ".")
import burnscar.flatsat_report as FR  # noqa: E402
from common import BURN  # noqa: E402
from extra import _burn_agree, _shift  # noqa: E402


def main():
    try:
        from burnscar import labels as L
    except Exception:
        L = None
    run_dir = Path("results/flatsat_20261123")
    fl = FR.load_run(sorted(run_dir.glob("service_argos_*.zip"))[0], run_dir)
    gdir = next(p for p in (Path("deliveries/flatsat_dryrun/output/L1C-flatsat"), Path("results/argos_record")) if p.exists())
    ground = FR.ground_maps(gdir, fl["summary"].get("version"))
    rows = []
    for tag in fl["chips"].tag.unique():
        sc = FR.assemble(fl, tag, "data", ground, L)
        if sc is None or sc.get("ground") is None:
            continue
        g, p = sc["ground"], sc["pred"]
        m = (g < 6) & (p < 6)
        anyb = (np.isin(g, BURN) | np.isin(p, BURN)) & m
        if not anyb.any():
            continue
        rr, cc = np.where(anyb.any(1))[0], np.where(anyb.any(0))[0]
        r0, r1 = max(0, rr[0] - 40), min(g.shape[0], rr[-1] + 41)
        c0, c1 = max(0, cc[0] - 40), min(g.shape[1], cc[-1] + 41)
        g, p = g[r0:r1, c0:c1], p[r0:r1, c0:c1]
        best = None
        for dy in range(-20, 21):
            for dx in range(-20, 21):
                q = _shift(p, dy, dx)
                iou = _burn_agree(g, q)["iou"]
                both = (g < 6) & (q < 6)
                same = float((g[both] == q[both]).mean())
                if best is None or iou > best[2]:
                    best = (dy, dx, iou, same)
        a0 = _burn_agree(g, p)["iou"]
        both = (g < 6) & (p < 6)
        rows.append(dict(scene=tag, iou_as_is=a0, same_as_is=float((g[both] == p[both]).mean()),
                         best_dy_px=best[0], best_dx_px=best[1], iou_at_best=best[2], same_at_best=best[3]))
        print(f"{tag}: burn IoU {a0:.3f} as is, {best[2]:.3f} with the flatsat map moved by ({best[0]}, {best[1]}) px",
              flush=True)
    D = pd.DataFrame(rows)
    out = Path("results/paper_fill_fresh/upsample")
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "flatsat_offset.csv", index=False)
    print("\n" + D.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
