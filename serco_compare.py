#!/usr/bin/env python3
"""Burnt areas found by the network against the S4-08 burnt area maps VHR (dGEMI on Hawk pre/post pairs) for the three
validation fires, and against the reference polygons and the EFFIS perimeters when given.

Per fire, on the 2.5 m grid of the post-fire L1C:
  maps     network, post-fire image only: the map from L1C and the map from L1B (outputs of l1b_l1c_test.py);
           network, post minus pre: burnt in the post-fire map and not burnt in the pre-fire map (a change product,
           like S4-08); the S4-08 product itself when there is a reference to compare it with.
  against  the S4-08 product, the reference polygons (--reference), the EFFIS perimeter of the fire (--effis).
  area     the S4-08 product, the reference and the EFFIS perimeter of the fire, widened by --buffer metres.
Measures: areas (ha); area accuracy 100 x (1 - |A - A_ref| / A_ref); omission and commission in ha and in % of the
reference area; IoU, precision, recall and F1 of the pixels. Burnt = fresh or old burn.

Run from the repository, after l1b_l1c_test.py:
    python serco_compare.py --product <folder or files> [--reference <files>] [--effis <file>]
Inputs can be vector files (.shp, .gpkg, .geojson, zipped shapefiles) or rasters (.tif; burnt = --burn-values), in
any CRS; a folder is searched for all of them. Results: results/serco_compare/ (keep them out of git).
"""
import argparse
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

EVENTS = {
    "Monterosso Calabro": dict(effis=636254, fire="2026-08-14", pre="IMH04_20260727T122441", post="IMH03_20260824T122543"),
    "Acri": dict(effis=562306, fire="2026-07-21", pre="IMH04_20260716T122525", post="IMH03_20260813T122658"),
    "Ricadi": dict(effis=595860, fire="2026-07-30", pre="IMH06_20260718T122612", post="IMH08_20260815T122819"),
}
BURN = (1, 2)
VECTOR = {".shp", ".gpkg", ".geojson", ".json", ".kml", ".zip"}
RASTER = {".tif", ".tiff"}
COLOURS = {"S4-08 product": "#ffd400", "reference": "#00e5ff", "EFFIS": "#ffffff"}


# ---- inputs -----------------------------------------------------------------------------------------------------------
def files(args):
    out = []
    for a in args or []:
        p = Path(a)
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in VECTOR | RASTER and not q.name.startswith("."))
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    return out


def read_vector(p, crs=None, quiet=False):
    """[(geometry as GeoJSON in crs, properties)] of a vector file; None if it cannot be read as one."""
    try:
        import geopandas as gpd
    except ImportError:
        raise SystemExit("geopandas is needed to read vector files: pip install geopandas")
    try:
        g = gpd.read_file(f"zip://{p.resolve()}" if p.suffix.lower() == ".zip" else p)
    except Exception as e:
        if not quiet:
            print(f"  skipped {p.name}: not a vector file ({str(e)[:80]})")
        return None
    if "geometry" not in g or g.empty:
        return None
    if g.crs is None:
        g = g.set_crs(4326)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if crs is not None:
        g = g.to_crs(crs.to_wkt())
    props = g.drop(columns="geometry").to_dict("records")
    return [(geom.__geo_interface__, pr) for geom, pr in zip(g.geometry, props)], g


def describe(label, paths):
    """What is in the input files (to set --burn-values, or to see the attributes)."""
    import rasterio
    print(f"{label}: {len(paths)} file(s)")
    for p in paths:
        if p.suffix.lower() in RASTER:
            with rasterio.open(p) as d:
                a = d.read(1, out_shape=(min(d.height, 1024), min(d.width, 1024)))
                vals, n = np.unique(a, return_counts=True)
                top = ", ".join(f"{v:g}: {c}" for v, c in sorted(zip(vals, n), key=lambda t: -t[1])[:8])
                print(f"  {p.name}: raster {d.width} x {d.height}, {d.crs}, {abs(d.transform.a):g} m, nodata {d.nodata}; "
                      f"values (sample: count) {top}")
        else:
            r = read_vector(p, quiet=True)
            if r is None:
                print(f"  {p.name}: not readable as vector, skipped")
                continue
            _, g = r
            cols = [c for c in g.columns if c != "geometry"]
            small = {c: sorted(map(str, g[c].dropna().unique()))[:6] for c in cols if g[c].nunique() <= 6}
            print(f"  {p.name}: {len(g)} feature(s), {g.crs.to_string() if g.crs else 'no CRS (taken as WGS 84)'}, "
                  f"{', '.join(g.geom_type.unique())}; attributes {cols}" + (f"; few values: {small}" if small else ""))


def mask_from(paths, grid, burn_values, keep=None):
    """Burnt mask on grid (H, W, transform, crs) from vector/raster files; keep(properties) selects features."""
    import rasterio
    from rasterio import features
    from rasterio.warp import reproject, Resampling
    H, W, T, crs = grid
    m = np.zeros((H, W), bool)
    for p in paths:
        if p.suffix.lower() in RASTER:
            with rasterio.open(p) as d:
                src, st, sc, nd = d.read(1).astype(np.float32), d.transform, d.crs, d.nodata
            dst = np.full((H, W), -9999, np.float32)
            reproject(src, dst, src_transform=st, src_crs=sc, src_nodata=nd, dst_transform=T, dst_crs=crs,
                      dst_nodata=-9999, resampling=Resampling.nearest)
            m |= np.isin(dst, burn_values)
        else:
            r = read_vector(p, crs, quiet=True)
            if r is None:
                continue
            sel = [(geom, 1) for geom, pr in r[0] if keep is None or keep(pr)]
            if sel:
                m |= features.rasterize(sel, out_shape=(H, W), transform=T, fill=0, dtype="uint8").astype(bool)
    return m


def attr_keep(spec):
    """--keep FIELD=V1,V2: only the features whose attribute FIELD has one of the values."""
    if not spec:
        return None
    field, vals = spec.split("=", 1)
    vals = {v.strip() for v in vals.split(",")}

    def keep(pr):
        v = pr.get(field.strip())
        return v is not None and (str(v) in vals or str(v).split(".")[0] in vals)
    return keep


def effis_keep(fid):
    def keep(pr):
        return any(str(v).split(".")[0] == str(fid) for k, v in pr.items() if "id" in str(k).lower())
    return keep


def read_map(path, grid=None):
    """A class map; reprojected (nearest) onto grid when given. Returns (map, grid)."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    with rasterio.open(path) as d:
        a = d.read(1)
        if grid is None:
            return a, (d.height, d.width, d.transform, d.crs)
        H, W, T, crs = grid
        dst = np.full((H, W), 255, np.uint8)
        reproject(a, dst, src_transform=d.transform, src_crs=d.crs, src_nodata=255, dst_transform=T, dst_crs=crs,
                  dst_nodata=255, resampling=Resampling.nearest)
        return dst, grid


def l1c_zip(data, key):
    m = re.match(r"(IMH\d\d)_(\d{8}T\d{6})$", key)
    hits = sorted(Path(data).glob(f"{m.group(1)}_1CST__*_{m.group(2)}_*.zip")) if m and Path(data).is_dir() else []
    return hits[0] if hits else None


def rgb_crop(zpath, sl):
    """True colour of the L1C (bands 3, 2, 1 at 2.5 m: the grid of the maps) inside the window sl."""
    import rasterio
    from rasterio.windows import Window
    names = {}
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            m = re.search(r"\.B(\d\d)\.tif$", n)
            if m and "IMG_DATA" in n:
                names[int(m.group(1))] = n
    w = Window(sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start)
    a = []
    for b in (3, 2, 1):
        with rasterio.open(f"/vsizip/{Path(zpath).resolve()}/{names[b]}") as d:
            a.append(d.read(1, window=w, boundless=True, fill_value=0).astype(np.float32))
    a = np.stack(a)
    valid = (a > 0).all(0)
    out = np.ones(a.shape, np.float32)
    for k in range(3):
        v = a[k][valid]
        lo, hi = np.percentile(v, [2, 98]) if v.size else (0, 1)
        out[k] = np.clip((a[k] - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.9
    out[:, ~valid] = 1.0
    return np.moveaxis(out, 0, -1)


# ---- measures ---------------------------------------------------------------------------------------------------------
def measures(a, r, px_ha):
    """Map a against reference r (boolean, same area): the measures of the validation report and the pixel overlap."""
    A, R = a.sum() * px_ha, r.sum() * px_ha
    tp = (a & r).sum() * px_ha
    om, co = R - tp, A - tp
    nan = float("nan")
    return dict(area_ha=A, ref_ha=R, area_accuracy=100 * (1 - abs(A - R) / R) if R else nan,
                omission_ha=om, commission_ha=co, omission_pct=100 * om / R if R else nan,
                commission_pct=100 * co / R if R else nan, iou=tp / (A + R - tp) if A + R - tp else nan,
                precision=tp / A if A else nan, recall=tp / R if R else nan, f1=2 * tp / (A + R) if A + R else nan,
                tp_ha=tp)


# ---- figure -------------------------------------------------------------------------------------------------------------
def figure(path, title, rgb, layers, outlines):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    f = max(1, math.ceil(max(rgb.shape[:2]) / 1400))
    rgb = rgb[::f, ::f]
    n = len(layers) + 1
    fig, ax = plt.subplots(1, n, figsize=(4.4 * n, 4.4 * rgb.shape[0] / rgb.shape[1] + 1.3))
    ax[0].imshow(rgb, interpolation="nearest")
    ax[0].set_title("(a) post-fire image (L1C)", fontsize=10, loc="left")
    fill = {1: to_rgba("#d7191c", 0.75), 2: to_rgba("#7b3f00", 0.75)}
    for k, (a, (name, cls)) in enumerate(zip(ax[1:], layers.items())):
        a.imshow(rgb, interpolation="nearest")
        over = np.zeros(cls[::f, ::f].shape + (4,))
        for v, c in fill.items():
            over[cls[::f, ::f] == v] = c
        a.imshow(over, interpolation="nearest")
        a.set_title(f"({chr(98 + k)}) {name}", fontsize=10, loc="left")
    for a in ax:
        for name, m in outlines.items():
            if m[::f, ::f].any():
                a.contour(m[::f, ::f].astype(float), levels=[0.5], colors=[COLOURS[name]], linewidths=1.1,
                          linestyles="--" if name == "EFFIS" else "-")
        a.set_xticks([]); a.set_yticks([])
    h = [Patch(color="#d7191c", label="network: fresh burn"), Patch(color="#7b3f00", label="network: old burn")]
    h += [Line2D([], [], color=COLOURS[k] if k != "EFFIS" else "#555555", ls="--" if k == "EFFIS" else "-",
                 label=f"{k} (outline)") for k in outlines]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


# ---- one fire ---------------------------------------------------------------------------------------------------------
def one(name, ev, a, maps, prod_files, ref_files, effis_files, out):
    post_c = maps / f"{ev['post']}_map_from_l1c.tif"
    if not post_c.exists():
        print(f"  {post_c} not found: run l1b_l1c_test.py first (or set --maps)")
        return [], {}
    mc, grid = read_map(post_c)
    H, W, T, crs = grid
    px = abs(T.a)
    px_ha = abs(T.a * T.e) / 1e4
    post_b_path = maps / f"{ev['post']}_map_from_l1b_on_l1c_grid.tif"
    mb = read_map(post_b_path, grid)[0] if post_b_path.exists() else None
    pre_path = maps / f"{ev['pre']}_map_from_l1c.tif"
    mp = read_map(pre_path, grid)[0] if pre_path.exists() else None
    bv = [float(v) for v in a.burn_values.split(",")]
    against = {"S4-08 product": mask_from(prod_files, grid, bv, keep=attr_keep(a.keep))}
    if ref_files:
        against["reference"] = mask_from(ref_files, grid, bv, keep=attr_keep(a.keep_reference))
    if effis_files:
        e = mask_from(effis_files, grid, bv, keep=effis_keep(ev["effis"]))
        if e.any():
            against["EFFIS"] = e
        else:
            print(f"  EFFIS {ev['effis']} not found in {[p.name for p in effis_files]} (no attribute with that id)")
    for k, m in against.items():
        print(f"  {k}: {m.sum() * px_ha:.2f} ha in the post-fire image")
    union = np.zeros((H, W), bool)
    for m in against.values():
        union |= m
    if not union.any():
        print("  nothing of this fire in the post-fire image: check the inputs")
        return [], {}
    rr, cc = np.nonzero(union)
    b = int(math.ceil(a.buffer / px)) + 4
    sl = (slice(max(rr.min() - b, 0), min(rr.max() + b + 1, H)), slice(max(cc.min() - b, 0), min(cc.max() + b + 1, W)))
    aoi = ndimage.distance_transform_edt(~union[sl]) * px <= a.buffer
    burn_c = np.isin(mc, BURN)
    nets = {"network L1C, post image": burn_c}
    if mb is not None:
        nets["network L1B, post image"] = np.isin(mb, BURN)
    if mp is not None:
        pre_burn = ndimage.binary_dilation(np.isin(mp[sl], BURN), iterations=2)
        new = np.zeros((H, W), bool)
        new[sl] = burn_c[sl] & ~pre_burn
        nets["network L1C, post minus pre"] = new
    rows = []
    for an, am in against.items():
        r = am[sl] & aoi
        cands = dict(nets)
        if an != "S4-08 product":
            cands["S4-08 product"] = against["S4-08 product"]
        for mn, mm in cands.items():
            rows.append(dict(event=name, against=an, map=mn, **measures(mm[sl] & aoi, r, px_ha)))
    c = mc[sl][aoi]
    lab, nobj = ndimage.label(burn_c)
    inside = np.unique(lab[sl][aoi & burn_c[sl]])
    info = dict(event=name, effis=ev["effis"], fire=ev["fire"], pre=ev["pre"], post=ev["post"],
                area_of_fire_ha=aoi.sum() * px_ha,
                network_fresh_ha=(c == 1).sum() * px_ha, network_old_ha=(c == 2).sum() * px_ha,
                cloud_or_shadow_pct=100 * np.isin(c, (3, 4)).mean(), nodata_pct=100 * (c == 255).mean(),
                pre_image_burn_ha=(np.isin(mp[sl][aoi], BURN).sum() * px_ha) if mp is not None else np.nan,
                network_burn_rest_of_image_ha=(burn_c.sum() - (burn_c[sl] & aoi).sum()) * px_ha,
                network_objects_rest_of_image=int(nobj - len(inside[inside > 0])))
    # figure
    zp = l1c_zip(a.data, ev["post"])
    rgb = rgb_crop(zp, sl) if zp else np.full(aoi.shape + (3,), 0.85, np.float32)
    layers = {k: np.where(m[sl], mc[sl] if k != "network L1C, post minus pre" else 1, 0).astype(np.uint8)
              for k, m in nets.items()}
    if mb is not None:
        layers["network L1B, post image"] = np.where(np.isin(mb[sl], BURN), mb[sl], 0).astype(np.uint8)
    figure(out / f"{name.replace(' ', '_')}.png",
           f"{name} (EFFIS {ev['effis']}, {ev['fire']}): post {ev['post']}, pre {ev['pre']}",
           rgb, layers, {k: m[sl] for k, m in against.items()})
    return rows, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", nargs="+", required=True, help="the S4-08 burnt area maps VHR (files or folders)")
    ap.add_argument("--reference", nargs="*", help="the reference polygons of the validation (files or folders)")
    ap.add_argument("--effis", nargs="*", help="EFFIS burnt areas (the fires are selected by their id)")
    ap.add_argument("--maps", help="maps of l1b_l1c_test.py (default results/l1b_l1c_test_v2, else results/l1b_l1c_test)")
    ap.add_argument("--data", default="data/new_test_serco", help="the L1C zips (for the true-colour background)")
    ap.add_argument("--buffer", type=float, default=200.0, help="metres around the fire for the comparison")
    ap.add_argument("--burn-values", default="1", help="values meaning burnt in raster inputs, e.g. 1 or 1,2")
    ap.add_argument("--keep", help="vector product: only features with FIELD=VALUE[,VALUE] (e.g. a burnt class)")
    ap.add_argument("--keep-reference", help="the same for the reference polygons")
    ap.add_argument("--only", help="only the fire whose name contains this")
    ap.add_argument("--out", default="results/serco_compare")
    a = ap.parse_args()
    maps = Path(a.maps) if a.maps else next((Path(p) for p in ("results/l1b_l1c_test_v2", "results/l1b_l1c_test")
                                             if Path(p).is_dir()), Path("results/l1b_l1c_test_v2"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prod, ref, eff = files(a.product), files(a.reference), files(a.effis)
    describe("S4-08 product", prod)
    if ref:
        describe("reference", ref)
    print(f"maps: {maps}\n")
    rows, infos = [], []
    for name, ev in EVENTS.items():
        if a.only and a.only.lower() not in name.lower():
            continue
        print(f"==== {name}")
        r, i = one(name, ev, a, maps, prod, ref, eff, out)
        rows += r
        if i:
            infos.append(i)
    if not rows:
        return
    d = pd.DataFrame(rows)
    d.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(infos).to_csv(out / "fires.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["area_ha", "ref_ha", "area_accuracy", "omission_pct", "commission_pct", "iou", "f1"]
    print("\n" + d.set_index(["against", "map", "event"])[cols].sort_index().round(2).to_string())
    d["om_com_pct"] = (d.omission_pct + d.commission_pct) / 2
    g = d.groupby(["against", "map"])
    over = pd.DataFrame({"area_accuracy_mean": g.area_accuracy.mean(),
                         "omission_commission_mean_pct": g.om_com_pct.mean(),
                         "iou_pooled": g.tp_ha.sum() / (g.area_ha.sum() + g.ref_ha.sum() - g.tp_ha.sum()),
                         "f1_pooled": 2 * g.tp_ha.sum() / (g.area_ha.sum() + g.ref_ha.sum())})
    over.to_csv(out / "overall.csv")
    print("\nall fires (accuracy and errors: mean of the fires, as in the validation report; IoU, F1: pooled)\n"
          + over.round(3).to_string())
    print("\n" + pd.DataFrame(infos).set_index("event").T.to_string())
    print(f"\nresults: {out}/comparison.csv, overall.csv, fires.csv and one figure per fire")


if __name__ == "__main__":
    main()
