"""Band offsets of the Loom v1 chips, window by window, measured as the L1B-onboard 1.2.0 app does (3 x 3 windows of
384 px against red) and on denser grids, to see why the app and loom_v1_check differ on IMH08 chip-0 (red edge 2:
app +15/+5, check +8/+6). Minutes, CPU. From the repository root:
    python e14_tools/diag_offsets.py            # -> results/l1b_1_2_0/diag_offsets_windows.csv, diag_offsets.csv
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path("argos_app/burnscar_l1b/app/burnscar_app.py")
SETTINGS = APP.parent / "model_input.json"
IMG = Path("results/loom_v1/unpacked")
OUT = Path("results/l1b_1_2_0")
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
GRIDS = ((3, 384), (5, 384), (5, 512), (7, 512))
CHAIN = {3: 2, 4: 3, 5: 4, 6: 5}            # each red-edge band and NIR against its spectral neighbour


def load_app():
    spec = importlib.util.spec_from_file_location("burnscar_app", APP)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def windows(A, img, grid, n, pairs):
    H, W = img.height, img.width
    n = min(n, H, W)
    rows = []
    for gr in range(grid):
        r0 = int(np.clip(H * (gr + 0.5) / grid - n / 2, 0, H - n))
        blk = img.raw_rows(r0, n)
        for gc in range(grid):
            c0 = int(np.clip(W * (gc + 0.5) / grid - n / 2, 0, W - n))
            win = blk[:, :, c0:c0 + n]
            if (win == 0).any(0).mean() > 0.02:
                continue
            g = {k: A._grad(win[k].astype(np.float32)) for k in set(sum(pairs, ()))}
            for k, ref in pairs:
                dy, dx, pk = A._phase(g[ref], g[k])
                rows.append(dict(band=NAMES[k], against=NAMES[ref], r0=r0, c0=c0, dy=dy, dx=dx, peak=pk))
    return rows


def main():
    A = load_app()
    st = json.load(open(SETTINGS))
    lib = A.backend()
    roots = sorted({p.parent.parent for p in IMG.rglob("chip-*_band-1.tif")})
    images = []
    for r in roots:
        found, _, _ = A.find_images(str(r), st, lib)
        images += [x for x in found if x[0] not in {i[0] for i in images}]
    print(f"{len(images)} images")
    W, S = [], []
    for iid, layout, parts in images:
        img = A.Image(iid, layout, parts, lib)
        t = re.search(r"\d{8}T\d{6}", iid)
        short = f"{iid[:5]}_{t.group(0)}_{iid.rsplit('_', 1)[1]}" if t else iid
        for grid, n in GRIDS:
            for how, pairs in (("vs red", [(k, 2) for k in range(7) if k != 2]), ("chain", list(CHAIN.items()))):
                rows = windows(A, img, grid, n, pairs)
                for x in rows:
                    x.update(image=short, grid=f"{grid}x{grid}/{n}", how=how)
                W += rows
                D = pd.DataFrame(rows)
                if not len(D):
                    continue
                for b, G in D[D.peak >= 0.05].groupby("band", sort=False):
                    dy, dx = G.dy.median(), G.dx.median()
                    w = G.peak / G.peak.sum()
                    S.append(dict(image=short, grid=f"{grid}x{grid}/{n}", how=how, band=b, windows=len(G),
                                  dy=round(dy, 1), dx=round(dx, 1),
                                  spread=round(1.4826 * max((G.dy - dy).abs().median(), (G.dx - dx).abs().median()), 1),
                                  dy_wmean=round(float((w * G.dy).sum()), 1), dx_wmean=round(float((w * G.dx).sum()), 1),
                                  peak=round(G.peak.median(), 3)))
        img.close()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(W).to_csv(OUT / "diag_offsets_windows.csv", index=False)
    S = pd.DataFrame(S)
    S.to_csv(OUT / "diag_offsets.csv", index=False)
    # chained offsets against red: re1 = re1/red, re2 = re2/re1 + re1/red, ...
    C = []
    for (im, g), G in S[S.how == "chain"].groupby(["image", "grid"], sort=False):
        base = S[(S.image == im) & (S.grid == g) & (S.how == "vs red") & (S.band == "re1")]
        if not len(base):
            continue
        y, x = float(base.dy.iloc[0]), float(base.dx.iloc[0])
        for b in ("re2", "re3", "nir"):
            h = G[G.band == b]
            if not len(h):
                break
            y, x = y + float(h.dy.iloc[0]), x + float(h.dx.iloc[0])
            C.append(dict(image=im, grid=g, band=b, dy_chain=round(y, 1), dx_chain=round(x, 1)))
    pd.set_option("display.width", 200)
    V = S[S.how == "vs red"].pivot_table(index=["image", "band"], columns="grid", values=["dy", "dx", "spread"],
                                         aggfunc="first")
    print("\nagainst red, median of the windows (dy, dx) and spread, by grid of windows:")
    for (im, b), r in V.iterrows():
        print(f"{im:34s} {b:5s} " + "  ".join(f"{g}: {r[('dy', g)]:+5.1f}/{r[('dx', g)]:+5.1f} ({r[('spread', g)]:.1f})"
                                              for g in [f'{a}x{a}/{n}' for a, n in GRIDS] if ('dy', g) in r))
    if C:
        print("\nchained through the neighbouring bands (re1 vs red, re2 vs re1, re3 vs re2, nir vs re3):")
        print(pd.DataFrame(C).to_string(index=False))
    print(f"\n{OUT}/diag_offsets.csv, {OUT}/diag_offsets_windows.csv")


if __name__ == "__main__":
    main()
