#!/usr/bin/env python3
"""Figures for the validation slides, and one zip with everything the slides need.

For each SVC validation fire (Monterosso Calabro, Acri, Ricadi), on the 2.5 m grid of the post-fire L1C, cropped
around the SVC burnt area (no titles, no axes; small crops enlarged without smoothing):
  <fire>_pre.png         true colour before the fire (pre-fire L1C, same stretch as after)
  <fire>_post.png        true colour after the fire
  <fire>_post_svc.png    after the fire, the SVC burnt area outlined in cyan
  <fire>_vs_svc_l1b.png  network on L1B against SVC: both yellow, SVC only cyan, network only magenta
  <fire>_vs_svc_l1c.png  the same for the network on L1C
  <fire>_scene.png       the whole post-fire scene, the crop framed in orange
Then it copies the logos, the figures and tables of the L1B and SVC tests and the flatsat report into the same
folder and zips it: results/deck_figures.zip.

Run from the repository, after l1b_l1c_test.py and serco_compare.py:
    python deck_figures.py
"""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from serco_compare import BURN, EVENTS, files, l1c_zip, mask_from, read_map

YELLOW, CYAN, MAGENTA, ORANGE = (np.array(c, np.float32) / 255 for c in
                                 ((255, 214, 0), (0, 229, 255), (255, 0, 255), (217, 83, 30)))


def band_names(zpath):
    names = {}
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            m = re.search(r"\.B(\d\d)\.tif$", n)
            if m and "IMG_DATA" in n:
                names[int(m.group(1))] = n
    return names


def rgb_raw(zpath, T, crs, shape):
    """Bands 3, 2, 1 of an L1C on the grid (T, crs, shape), bilinear; 0 where there is no data."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    names = band_names(zpath)
    out = np.zeros((3,) + tuple(shape), np.float32)
    for k, b in enumerate((3, 2, 1)):
        with rasterio.open(f"/vsizip/{Path(zpath).resolve()}/{names[b]}") as d:
            reproject(rasterio.band(d, 1), out[k], dst_transform=T, dst_crs=crs, src_nodata=0, dst_nodata=0,
                      resampling=Resampling.bilinear)
    return out


def stretch(a, lo=None, hi=None):
    valid = (a > 0).all(0)
    if lo is None:
        lo, hi = np.percentile(a[:, valid], [2, 98], axis=1) if valid.any() else (np.zeros(3), np.ones(3))
    out = np.clip((a - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1) ** 0.9
    out[:, ~valid] = 1.0
    return np.moveaxis(out, 0, -1), (lo, hi)


def enlarge(a, f):
    return a.repeat(f, 0).repeat(f, 1) if f > 1 else a


def edge(m, w):
    return m & ~ndimage.binary_erosion(m, iterations=w)


def write(img, path):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path, optimize=True)


def one(name, ev, a, maps, prod, out):
    from affine import Affine
    from rasterio.windows import Window, transform as wtransform
    tag = name.replace(" ", "_")
    mc, grid = read_map(maps / f"{ev['post']}_map_from_l1c.tif")
    H, W, T, crs = grid
    svc = mask_from(prod, grid, [1.0])
    if not svc.any():
        print(f"  {name}: no SVC burnt area in the post-fire image, skipped")
        return
    rr, cc = np.nonzero(svc)
    px = abs(T.a)
    side = int(max(rr.max() - rr.min(), cc.max() - cc.min()) * 1.3 + 2 * a.margin / px)
    side = min(side, H, W)
    r0 = int(np.clip((rr.min() + rr.max()) / 2 - side / 2, 0, H - side))
    c0 = int(np.clip((cc.min() + cc.max()) / 2 - side / 2, 0, W - side))
    sl = (slice(r0, r0 + side), slice(c0, c0 + side))
    Tc = wtransform(Window(c0, r0, side, side), T)
    post_zip, pre_zip = l1c_zip(a.data, ev["post"]), l1c_zip(a.data, ev["pre"])
    f = max(1, int(np.ceil(a.min_px / side)))
    post, (lo, hi) = stretch(rgb_raw(post_zip, Tc, crs, (side, side)))
    P = enlarge(post, f)
    write(P, out / f"{tag}_post.png")
    if pre_zip:
        write(enlarge(stretch(rgb_raw(pre_zip, Tc, crs, (side, side)), lo, hi)[0], f), out / f"{tag}_pre.png")
    s = enlarge(svc[sl], f)
    w = 3 if P.shape[0] <= 1600 else 4
    Q = P.copy()
    Q[edge(s, w)] = CYAN
    write(Q, out / f"{tag}_post_svc.png")
    bg = np.repeat(0.35 + 0.55 * P.mean(-1, keepdims=True), 3, -1)
    for key, fname in (("l1b", f"{ev['post']}_map_from_l1b_on_l1c_grid.tif"), ("l1c", f"{ev['post']}_map_from_l1c.tif")):
        p = maps / fname
        if not p.exists():
            continue
        m = (mc if key == "l1c" else read_map(p, grid)[0])[sl]
        n = enlarge(np.isin(m, BURN), f)
        img = bg.copy()
        img[s & n], img[s & ~n], img[~s & n] = YELLOW, CYAN, MAGENTA
        write(img, out / f"{tag}_vs_svc_{key}.png")
    k = 8                                                           # the whole scene at 20 m, the crop framed
    sc, _ = stretch(rgb_raw(post_zip, T * Affine.scale(k), crs, (H // k, W // k)))
    y0, x0, y1, x1 = r0 // k, c0 // k, (r0 + side) // k, (c0 + side) // k
    for t in range(3):
        sc[max(y0 - t, 0):y1 + t + 1, [max(x0 - t, 0), min(x1 + t, sc.shape[1] - 1)]] = ORANGE
        sc[[max(y0 - t, 0), min(y1 + t, sc.shape[0] - 1)], max(x0 - t, 0):x1 + t + 1] = ORANGE
    write(sc, out / f"{tag}_scene.png")
    print(f"  {name}: crop {side * px / 1000:.2f} km across ({side} px, shown x{f}), files {tag}_*.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", nargs="+", default=["data/tresult_test_serco/vector"], help="the SVC vector products")
    ap.add_argument("--maps", default="results/l1b_l1c_test_v2", help="maps of l1b_l1c_test.py")
    ap.add_argument("--data", default="data/new_test_serco", help="the L1C zips")
    ap.add_argument("--margin", type=float, default=300.0, help="metres around the SVC burnt area")
    ap.add_argument("--min-px", type=int, default=900, help="small crops are enlarged to at least this many pixels")
    ap.add_argument("--out", default="results/deck_figures")
    a = ap.parse_args()
    out, maps = Path(a.out), Path(a.maps)
    out.mkdir(parents=True, exist_ok=True)
    prod = files(a.product)
    for name, ev in EVENTS.items():
        one(name, ev, a, maps, prod, out)
    extra = {"logos": sorted(Path("docs/logos").glob("*.png")),
             "l1b_test": [*sorted(maps.glob("*_l1b_vs_l1c.png")), *sorted(maps.glob("*_stress.png"))]
             + [maps / n for n in ("stress_summary.png", "stress.csv", "summary.csv", "coefficients.json")],
             "svc_compare": [*sorted(Path("results/serco_compare").glob("*.png")),
                             *sorted(Path("results/serco_compare").glob("*.csv"))],
             "flatsat": sorted(Path("results").glob("flatsat_*/**/*.pdf"))}
    for sub, ps in extra.items():
        d = out / sub
        d.mkdir(exist_ok=True)
        n = 0
        for p in ps:
            if p.exists():
                shutil.copy2(p, d / p.name)
                n += 1
        print(f"  {sub}: {n} file(s)")
    z = shutil.make_archive(str(out), "zip", out)
    print(f"\n{z}: {Path(z).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
