"""What scale are the Loom v1 L1B values in? Argotec: the on-board L1B values are top-of-atmosphere radiance, already
calibrated by the preprocessor. This prints, per chip and band, the stored values (1st, 50th, 99th percentile) and the
TOA reflectance they give, rho = pi * L * U / E_sun, if L = value x k for k = 1, 0.1 and 0.01 (W m-2 sr-1 um-1), with U
from the time in the product name and the sun at the chip centre (as the app computes them). The right k gives
plausible reflectance: dark water or shadow ~0.02-0.05, vegetation NIR ~0.25-0.45, visible bands ~0.04-0.20, and
clouds or bright soil up to ~0.6-0.9 at the 99th percentile. Seconds; from the repository root:
    python l1b_onboard_1_2_2/loom_scale.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

APP = Path("argos_app/burnscar_l1b/app/burnscar_app.py")
IMG = Path("results/loom_v1/unpacked")
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]


def main():
    spec = importlib.util.spec_from_file_location("burnscar_app", APP)
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    st = json.load(open(APP.parent / "model_input.json"))
    E = np.asarray(st["radiance"]["esun"] if "radiance" in st else st["esun"], np.float64)
    lib = A.backend()
    seen = set()
    for root in sorted({p.parent.parent for p in IMG.rglob("chip-*_band-1.tif")}):
        for iid, layout, parts in A.find_images(str(root), st, lib)[0]:
            if iid in seen:
                continue
            seen.add(iid)
            img = A.Image(iid, layout, parts, lib)
            info = A.acquisition(img)
            u = info.get("u", np.nan)
            H = img.height
            blk = np.concatenate([img.raw_rows(r0, 256) for r0 in range(0, H - 256 + 1, 512)], axis=1)
            short = iid.split("_")[0] + "_" + iid.rsplit("_", 1)[1]
            print(f"\n{short}: {info.get('time_utc')}, sun {info.get('sun_elevation', float('nan')):.1f} deg, U {u:.3f}")
            print(f"{'band':5s} {'p1':>7s} {'median':>7s} {'p99':>7s} {'max':>6s} | reflectance (p1 / median / p99) if L = value x k:"
                  f"  k=1  |  k=0.1  |  k=0.01")
            for k in range(7):
                v = blk[k].astype(np.float64)
                v = v[v > 0]
                q = np.percentile(v, [1, 50, 99]) if v.size else [np.nan] * 3
                row = []
                for s in (1.0, 0.1, 0.01):
                    r = np.pi * np.asarray(q) * s * u / E[k]
                    row.append("/".join(f"{x:.3f}" for x in r))
                print(f"{NAMES[k]:5s} {q[0]:7.0f} {q[1]:7.0f} {q[2]:7.0f} {v.max() if v.size else 0:6.0f} | " + "  |  ".join(row))
            img.close()


if __name__ == "__main__":
    main()
