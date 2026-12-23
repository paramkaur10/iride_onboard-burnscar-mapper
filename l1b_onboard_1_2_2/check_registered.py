"""Acceptance check of the band registration of the L1B-onboard app (1.2.2+) on the Loom v1 chips: the app registers
each chip as it would on board, then the bands as the network would see them are measured again, against red and
against their spectral neighbour, on a 7 x 7 grid of 512 px windows (denser than the app's own measurement). What is
left should be within about 1 px. A few minutes on a CPU. From the repository root:

    python l1b_onboard_1_2_2/check_registered.py      # -> results/l1b_1_2_2/registered_residuals.csv
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(sys.argv[1] if len(sys.argv) > 1 else "argos_app/burnscar_l1b/app/burnscar_app.py")
IMG = Path(sys.argv[2] if len(sys.argv) > 2 else "results/loom_v1/unpacked")
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "results/l1b_1_2_2")
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
PAIRS = [(0, 2), (1, 2), (3, 2), (4, 3), (5, 4), (6, 5), (4, 2), (5, 2), (6, 2)]


def main():
    spec = importlib.util.spec_from_file_location("burnscar_app", APP)
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    st = json.load(open(APP.parent / "model_input.json"))
    lib = A.backend()
    roots = sorted({p.parent.parent for p in IMG.rglob("chip-*_band-1.tif")})
    images, seen = [], set()
    for r in roots:
        for x in A.find_images(str(r), st, lib)[0]:
            if x[0] not in seen:
                seen.add(x[0])
                images.append(x)
    rows = []
    for iid, layout, parts in images:
        img = A.Image(iid, layout, parts, lib)
        short = iid.split("_")[0] + "_" + iid.rsplit("_", 1)[1]
        for mode in ("as stored", "registered"):
            if mode == "registered":
                img.shifts, img.profiles, _ = A.band_offsets(img, st["register"])
            H, W, n, g = img.height, img.width, 512, 7
            for gr in range(g):
                r0 = int(np.clip(H * (gr + 0.5) / g - n / 2, 0, H - n))
                blk = img.rows(r0, n) if mode == "registered" else img.raw_rows(r0, n)
                for gc in range(g):
                    c0 = int(np.clip(W * (gc + 0.5) / g - n / 2, 0, W - n))
                    win = blk[:, :, c0:c0 + n]
                    if (win == 0).any(0).mean() > 0.02:
                        continue
                    grad = {}
                    for k, ref in PAIRS:
                        for q in (k, ref):
                            if q not in grad:
                                grad[q] = A._grad(win[q].astype(np.float32))
                        dy, dx, pk = A._phase(grad[ref], grad[k])
                        rows.append(dict(image=short, mode=mode, band=NAMES[k], against=NAMES[ref], r0=r0, c0=c0,
                                         dy=dy, dx=dx, peak=pk))
            print(f"{short}: {mode} measured", flush=True)
        img.close()
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "registered_residuals.csv", index=False)
    D = D[D.peak >= 0.03].copy()
    D["err"] = np.hypot(D.dy, D.dx)
    S = D.groupby(["image", "band", "against", "mode"]).agg(
        windows=("err", "size"), median_px=("err", "median"), p90_px=("err", lambda e: np.percentile(e, 90)),
        max_px=("err", "max")).round(2).reset_index()
    T = S.pivot_table(index=["image", "band", "against"], columns="mode", values=["median_px", "p90_px"]).round(1)
    pd.set_option("display.width", 200)
    print("\noffset left between the bands, in px (windows with a correlation peak >= 0.03), before and after the "
          "app's registration:\n" + T.to_string())
    R = S[S["mode"] == "registered"]
    print(f"\nafter registration: median offset {R.median_px.median():.2f} px; windows within 1 px: "
          f"{(D[D['mode'] == 'registered'].err <= 1).mean():.0%}, within 2 px: "
          f"{(D[D['mode'] == 'registered'].err <= 2).mean():.0%}")
    print(f"{OUT}/registered_residuals.csv")


if __name__ == "__main__":
    main()
