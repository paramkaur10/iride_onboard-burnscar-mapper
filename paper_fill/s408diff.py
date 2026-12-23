"""Stage s408diff (CPU, minutes): where our maps and the S4-08 product differ, pixel by pixel, and why.

S4-08 is made from the same HEO pre- and post-fire pair as our maps, by change detection with manual refinement: it
maps what changed between the two dates, possibly above a severity threshold. Our network maps the post-fire image
alone. For each of the three S4-08 fires, on the grid of the post-fire L1C (as Table 6 and fireref), the stage compares
our maps (from L1B and from L1C, patches >= --mmu ha) with S4-08 (--product):

  classes    both burnt | ours only | S4-08 only | both unburnt, within --ratio-buffer m of either map; our cloud,
             shadow and no-data pixels are left out
  where      distance to the S4-08 outline in pixels: differences within 1-2 px are where the outline is drawn
             (vectorisation, geolocation); the rest are patches that one map has and the other has not
  what       the HEO pre- and post-fire L1C on the same grid: NDVI, red-edge NDVI (NDRE: NIR and red edge 1), GEMI,
             BAI, NIR, and their change from pre to post; our class (fresh or old burn); the provider's reference
             (--fire-reference, drawn on Sentinel-2 super-resolution); the Sentinel-2 dNBR of the s2 stage, if it ran
             for the fire areas
  threshold  along each change index, how S4-08, our maps and the reference switch from unburnt to burnt, away from
             the S4-08 outline (> 3 px): the index value where half of the pixels are mapped burnt (logistic fit), the
             width of the switch (10 to 90 %) and the AUC. A severity threshold in S4-08 would show as a later and
             sharper switch than ours and the reference's, with "ours only" pixels at low severity.

HEO has no SWIR band, so S4-08 cannot compute the Sentinel-2 dNBR on these images. The Sentinel-2 dNBR here measures
the severity of each pixel class independently.

Writes, in s408diff/:
  <fire>_<map>_classes.tif   1 both unburnt, 2 both burnt, 3 ours only, 4 S4-08 only, 0 not compared (open in QGIS
                             over the HEO images)
  <fire>_<map>_patches.gpkg  each patch of "ours only" and "S4-08 only": area, distance to the outline (kind
                             "outline" if it lies within 2 px of it, else "patch"), share inside the reference, mean
                             index values, our main class
  pixels.csv                 per fire, map and class: area, share within 1, 2, 3 px of the outline, share inside the
                             reference, our fresh/old share, median index values
  thresholds.csv             per fire and pooled, per labelling and index: 50 % point, switch width, AUC
and figures/fig_s408_diff.pdf (per fire: image, classes, change in NDVI, index by class) and
figures/fig_s408_threshold.pdf (share mapped burnt along each index).
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, optimize, stats

from common import BURN, NODATA, UNSEEN, log, mmu_filter, put_numbers, to_gpkg, write_tif

CLASS_NAMES = {1: "both unburnt", 2: "both burnt", 3: "ours only", 4: "S4-08 only"}
CLASS_COLOURS = {1: (0.88, 0.88, 0.88), 2: (1.0, 0.84, 0.0), 3: (1.0, 0.0, 1.0), 4: (0.0, 0.9, 1.0)}
BANDS = dict(blue=0, green=1, red=2, re1=3, re2=4, re3=5, nir=6)
VARS = {"dndvi": "NDVI, pre minus post", "dndre": "NDRE, pre minus post", "dgemi": "GEMI, pre minus post",
        "dnir": "NIR, pre minus post", "lbai": "BAI after the fire (log10)", "s2dnbr": "Sentinel-2 dNBR"}
LABELLINGS = ["S4-08", "Ours, L1B", "Ours, L1C", "Reference"]


def indices(r):
    """NDVI, NDRE, GEMI, BAI and NIR of a (7, H, W) reflectance stack."""
    red, nir, re1 = r[BANDS["red"]], r[BANDS["nir"]], r[BANDS["re1"]]
    with np.errstate(all="ignore"):
        eta = (2 * (nir ** 2 - red ** 2) + 1.5 * nir + 0.5 * red) / (nir + red + 0.5)
        return dict(ndvi=(nir - red) / (nir + red), ndre=(nir - re1) / (nir + re1),
                    gemi=eta * (1 - 0.25 * eta) - (red - 0.125) / (1 - red),
                    bai=1 / ((0.1 - red) ** 2 + (0.06 - nir) ** 2), nir=nir)


def l1c_on(TL, zpath, Tw, shape, crs, tmp):
    """Reflectance (bands, H, W) of an L1C product on the grid (Tw, shape, crs); NaN where it has no data."""
    from rasterio.warp import Resampling, reproject
    bc, xc = TL.unpack(zpath, Path(tmp))
    q = float(TL.metadata(xc).get("quantification", 4094.0))
    dn, T, c = TL.l1c_stack(bc)
    out = np.zeros((dn.shape[0],) + tuple(shape), np.float32)
    for k in range(dn.shape[0]):
        reproject(dn[k].astype(np.float32), out[k], src_transform=T, src_crs=c, dst_transform=Tw, dst_crs=crs,
                  src_nodata=0, dst_nodata=0, resampling=Resampling.bilinear)
    out /= q
    out[:, (out == 0).all(0)] = np.nan
    return out


def float_on(path, Tw, shape, crs):
    """A float raster on the grid (Tw, shape, crs), bilinear; NaN where it has no data."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    out = np.full(tuple(shape), np.nan, np.float32)
    with rasterio.open(path) as d:
        reproject(rasterio.band(d, 1), out, dst_transform=Tw, dst_crs=crs, dst_nodata=np.nan,
                  src_nodata=d.nodata if d.nodata is not None else np.nan, resampling=Resampling.bilinear)
    return out


def logistic(x, y):
    """50 % point, 10-90 % width and AUC of the binary labels y along x."""
    ok = np.isfinite(x)
    x, y = x[ok], y[ok].astype(float)
    if len(x) < 50 or y.min() == y.max():
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(x, [0.5, 99.5])
    x = np.clip(x, lo, hi)
    auc = (stats.rankdata(x)[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
    sd = max(np.std(x), 1e-6)

    def nll(p):
        z = (x - p[0]) / (np.exp(p[1]) * sd)
        return np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))
    p0 = [0.5 * (np.median(x[y == 1]) + np.median(x[y == 0])), np.log(0.25)]
    res = optimize.minimize(nll, p0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3, maxiter=2000))
    return float(res.x[0]), float(2 * np.log(9) * np.exp(res.x[1]) * sd), float(auc)


def binned(x, y, n=25, least=30):
    """Share of y in equal bins of x between its 1st and 99th percentiles: (bin centres, shares)."""
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if len(x) < least * 5:
        return np.array([]), np.array([])
    edges = np.linspace(*np.percentile(x, [1, 99]), n + 1)
    k = np.digitize(x, edges[1:-1])
    cnt = np.bincount(k, minlength=n)
    share = np.bincount(k, weights=y, minlength=n) / np.maximum(cnt, 1)
    keep = cnt >= least
    return (0.5 * (edges[:-1] + edges[1:]))[keep], share[keep]


def near_patches(b, seed, px, dist_m):
    """The patches of b that come within dist_m of seed."""
    lab, n = ndimage.label(b, structure=np.ones((3, 3), bool))
    if not n:
        return b
    near = ndimage.distance_transform_edt(~seed) * px <= dist_m
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[near & b])] = True
    keep[0] = False
    return keep[lab]


def patches(codes, dist, ref, m, V, Tw, crs, px2, fire, mapname):
    """GeoDataFrame of the patches of 'ours only' and 'S4-08 only'."""
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import shape as shp
    from shapely.ops import unary_union
    recs, geoms = [], []

    def mean(v, lab, idx):
        f = np.isfinite(v)
        n = ndimage.sum(f, lab, idx)
        with np.errstate(all="ignore"):
            return np.where(n > 0, ndimage.sum(np.where(f, v, 0), lab, idx) / np.maximum(n, 1), np.nan)
    for code in (3, 4):
        lab, n = ndimage.label(codes == code, structure=np.ones((3, 3), bool))
        if not n:
            continue
        idx = np.arange(1, n + 1)
        size = ndimage.sum(np.ones(lab.shape), lab, idx)
        dmax, dmin = ndimage.maximum(dist, lab, idx), ndimage.minimum(dist, lab, idx)
        refs = ndimage.mean(ref.astype(float), lab, idx)
        fresh, old = ndimage.mean((m == 1).astype(float), lab, idx), ndimage.mean((m == 2).astype(float), lab, idx)
        means = {k: mean(V[k], lab, idx) for k in V}
        polys = {}
        for g, v in features.shapes(lab.astype(np.int32), mask=lab > 0, transform=Tw):
            polys.setdefault(int(v), []).append(shp(g))
        for i in idx:
            geoms.append(unary_union(polys[i]))
            recs.append(dict(fire=fire, map=mapname, cls=CLASS_NAMES[code], area_ha=size[i - 1] * px2 / 1e4,
                             max_dist_px=float(dmax[i - 1]), min_dist_px=float(dmin[i - 1]),
                             kind="outline" if dmax[i - 1] <= 2 else "patch", ref_share=float(refs[i - 1]),
                             fresh_share=float(fresh[i - 1]), old_share=float(old[i - 1]),
                             **{k: float(means[k][i - 1]) for k in V}))
    return gpd.GeoDataFrame(recs, geometry=geoms, crs=crs) if recs else None


def run(ctx):
    import l1b_l1c_test as TL
    import serco_compare as SC
    from rasterio.windows import Window, transform as wt
    a, out = ctx.a, ctx.d("s408diff")
    pdir = ctx.p(a.product)
    prod = SC.files([str(pdir / "vector")]) if (pdir / "vector").is_dir() else (SC.files([str(pdir)]) if pdir.exists() else [])
    if not prod:
        log(f"no S4-08 product in {pdir}: stage skipped")
        return
    refs = SC.files([str(ctx.p(a.fire_reference))]) if a.fire_reference and ctx.p(a.fire_reference).exists() else []
    P = TL.pairs(ctx.p(a.l1b_folder))
    md = ctx.p(a.l1b_maps)
    rows, trows, samples, figs = [], [], [], []
    for name, ev in SC.EVENTS.items():
        fc, fb = md / f"{ev['post']}_map_from_l1c.tif", md / f"{ev['post']}_map_from_l1b_on_l1c_grid.tif"
        if not (fc.exists() and ev["post"] in P and ev["pre"] in P):
            log(f"{name}: map {fc.name} or the L1C of {ev['post']} / {ev['pre']} missing")
            continue
        mc, grid = SC.read_map(fc)
        H, W, T, crs = grid
        px, px2 = abs(T.a), abs(T.a * T.e)
        svc = SC.mask_from(prod, grid, [1.0])
        word = name.split()[0].lower()
        rf = [p for p in refs if word in p.name.lower()]
        ref = SC.mask_from(rf, grid, [1.0]) if rf else np.zeros((H, W), bool)
        if not svc.any():
            log(f"{name}: no S4-08 polygon on the grid of {ev['post']}")
            continue
        rr, cc = np.nonzero(svc | ref)
        pad = int(np.ceil((500 + a.ratio_buffer) / px)) + 4
        r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, H)
        c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, W)
        sl, shw = (slice(r0, r1), slice(c0, c1)), (r1 - r0, c1 - c0)
        Tw = wt(Window(c0, r0, c1 - c0, r1 - r0), T)
        s, rw = svc[sl], ref[sl]
        maps = {"Ours, L1C": mc[sl]}
        if fb.exists():
            maps["Ours, L1B"] = SC.read_map(fb, grid)[0][sl]
        with tempfile.TemporaryDirectory(dir=ctx.out) as tmp:
            post = l1c_on(TL, P[ev["post"]]["1C"], Tw, shw, crs, Path(tmp) / "post")
            pre = l1c_on(TL, P[ev["pre"]]["1C"], Tw, shw, crs, Path(tmp) / "pre")
        Ia, Ib = indices(pre), indices(post)
        with np.errstate(all="ignore"):
            V = {"dndvi": Ia["ndvi"] - Ib["ndvi"], "dndre": Ia["ndre"] - Ib["ndre"], "dgemi": Ia["gemi"] - Ib["gemi"],
                 "dnir": Ia["nir"] - Ib["nir"], "lbai": np.log10(Ib["bai"])}
        f2 = ctx.out / "s2" / f"fire_{name.replace(' ', '_')}_dnbr.tif"
        if f2.exists():
            V["s2dnbr"] = float_on(f2, Tw, shw, crs)
        dist = np.where(s, ndimage.distance_transform_edt(s), ndimage.distance_transform_edt(~s))
        burn, valid = {}, {}
        for label, m in maps.items():
            burn[label] = near_patches(mmu_filter(np.isin(m, BURN), px2, a.mmu), s, px, 500)
            valid[label] = (m != NODATA) & ~np.isin(m, UNSEEN)
        fig_codes = None
        for label, m in maps.items():
            b, v = burn[label], valid[label]
            aoi = (ndimage.distance_transform_edt(~(s | b)) * px <= a.ratio_buffer) & v
            codes = np.zeros(shw, np.uint8)
            codes[aoi] = 1
            codes[aoi & b & s], codes[aoi & b & ~s], codes[aoi & ~b & s] = 2, 3, 4
            tag = f"{name.split()[0]}_{'l1b' if 'L1B' in label else 'l1c'}"
            write_tif(out / f"{tag}_classes.tif", codes, Tw, crs, nodata=0)
            G = patches(codes, dist, rw, m, V, Tw, crs, px2, name, label)
            if G is not None:
                to_gpkg(G, out / f"{tag}_patches.gpkg")
            for code, cls in CLASS_NAMES.items():
                k = codes == code
                if not k.any():
                    continue
                rows.append(dict(fire=name, map=label, cls=cls, px=int(k.sum()), ha=k.sum() * px2 / 1e4,
                                 within1=float((dist[k] <= 1).mean()), within2=float((dist[k] <= 2).mean()),
                                 within3=float((dist[k] <= 3).mean()), ref_share=float(rw[k].mean()),
                                 fresh_share=float((m[k] == 1).mean()), old_share=float((m[k] == 2).mean()),
                                 **{f"{v_}_median": float(np.nanmedian(V[v_][k])) if np.isfinite(V[v_][k]).any()
                                    else np.nan for v_ in V}))
            d = pd.DataFrame([r for r in rows if r["fire"] == name and r["map"] == label]).set_index("cls")
            diff = d.reindex(["ours only", "S4-08 only"]).dropna(how="all")
            if len(diff):
                edge = (diff.px * diff.within2).sum() / diff.px.sum()
                txt = "; ".join(f"{c} {r.ha:.1f} ha ({100 * r.ref_share:.0f}% inside the reference, dNDVI "
                                f"{r.dndvi_median:.2f})" for c, r in diff.iterrows())
                both = d.loc["both burnt", "dndvi_median"] if "both burnt" in d.index else np.nan
                log(f"{name}, {label} against S4-08: {txt}; both burnt dNDVI {both:.2f}; "
                    f"{100 * edge:.0f}% of the differing pixels within 2 px of the S4-08 outline")
            if "L1B" in label or fig_codes is None:
                fig_codes = codes
        both_maps = np.logical_and.reduce([valid[k] for k in maps])
        union = s | rw | np.logical_or.reduce([burn[k] for k in maps])
        far = (ndimage.distance_transform_edt(~union) * px <= a.ratio_buffer) & both_maps & (dist > 3)
        lab = {"S4-08": s, "Reference": rw, **{k: burn[k] for k in maps}}
        if not rw.any():
            lab.pop("Reference")
        smp = pd.DataFrame({**{k: V[k][far] for k in V}, **{f"y:{k}": lab[k][far] for k in lab}})
        smp = smp.sample(min(len(smp), 100000), random_state=0) if len(smp) else smp
        smp["fire"] = name
        samples.append(smp)
        figs.append((name, Tw, shw, post, s, fig_codes, V["dndvi"], pd.DataFrame(
            {"cls": fig_codes[fig_codes > 0], "dndvi": V["dndvi"][fig_codes > 0]})))
    if not rows:
        return
    pd.DataFrame(rows).to_csv(out / "pixels.csv", index=False)
    S = pd.concat(samples, ignore_index=True)
    for fire, g in [("pooled", S)] + list(S.groupby("fire", sort=False)):
        for k in [c[2:] for c in S.columns if c.startswith("y:")]:
            gk = g[g[f"y:{k}"].notna()]                 # a fire without this labelling is left out, not unburnt
            for v in VARS:
                if v in gk and gk[v].notna().any():
                    v50, width, auc = logistic(gk[v].to_numpy(float), gk[f"y:{k}"].astype(bool).to_numpy())
                    trows.append(dict(fire=fire, labelling=k, index=v, half_burnt_at=v50, switch_width=width,
                                      auc=auc, pixels=int(gk[v].notna().sum())))
    Tt = pd.DataFrame(trows)
    Tt.to_csv(out / "thresholds.csv", index=False)
    if len(Tt):
        pt = Tt[(Tt.fire == "pooled") & Tt["index"].isin(["dndvi", "s2dnbr"])]
        for v, g in pt.groupby("index", sort=False):
            log(f"{VARS[v]}, half of the pixels burnt at: " +
                ", ".join(f"{r.labelling} {r.half_burnt_at:.3f} (width {r.switch_width:.3f}, AUC {r.auc:.2f})"
                          for r in g.itertuples()) + " (pooled, > 3 px from the S4-08 outline)")
    R = pd.DataFrame(rows)
    lb = R[R["map"] == "Ours, L1B"] if (R["map"] == "Ours, L1B").any() else R[R["map"] == "Ours, L1C"]
    dd = lb[lb.cls.isin(["ours only", "S4-08 only"])]
    if len(dd):
        put_numbers(ctx, "Sdiff", {
            "EdgeTwo": f"{100 * (dd.px * dd.within2).sum() / dd.px.sum():.0f}",
            "OursRef": f"{100 * np.average(dd[dd.cls == 'ours only'].ref_share, weights=dd[dd.cls == 'ours only'].px):.0f}"
            if (dd.cls == "ours only").any() else "--",
            "SvcRef": f"{100 * np.average(dd[dd.cls == 'S4-08 only'].ref_share, weights=dd[dd.cls == 'S4-08 only'].px):.0f}"
            if (dd.cls == "S4-08 only").any() else "--"})
    draw(ctx, figs, S)


def draw(ctx, figs, S):
    from figures import MM, bare, km_axes, plt_, scalebar, stretch
    from matplotlib.patches import Patch
    plt = plt_()
    n = len(figs)
    Hmm = 46 * n + 22
    fig, ax = plt.subplots(n, 4, figsize=(180 * MM, Hmm * MM), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1, 1, 1, 0.95]))
    short = {1: "unburnt", 2: "both", 3: "ours only", 4: "S4-08 only"}
    for i, (name, Tw, shw, post, s, codes, dndvi, d) in enumerate(figs):
        a_, b_, c_, h_ = ax[i]
        a_.imshow(stretch(np.nan_to_num(post[[BANDS["red"], BANDS["green"], BANDS["blue"]]])))
        a_.contour(s, levels=[0.5], colors="#ffd600", linewidths=0.7)
        rgb = np.ones(shw + (3,))
        for code, col in CLASS_COLOURS.items():
            rgb[codes == code] = col
        b_.imshow(rgb)
        im = c_.imshow(dndvi, cmap="RdYlBu_r", vmin=-0.2, vmax=0.6)
        c_.contour(s, levels=[0.5], colors="k", linewidths=0.5)
        for q in (a_, b_, c_):
            bare(q)
            scalebar(q, abs(Tw.a), shw)
        km_axes(a_, Tw, shw, labels=(i == n - 1))
        a_.set_ylabel(f"{name}\n" + a_.get_ylabel(), fontsize=7)
        data = [d.dndvi[(d.cls == c) & np.isfinite(d.dndvi)].to_numpy() for c in CLASS_NAMES]
        keep = [k for k, x in enumerate(data) if len(x)]
        try:
            bp = h_.boxplot([data[k] for k in keep], orientation="horizontal", showfliers=False, widths=0.6,
                            patch_artist=True)
        except TypeError:                                  # matplotlib < 3.10
            bp = h_.boxplot([data[k] for k in keep], vert=False, showfliers=False, widths=0.6, patch_artist=True)
        for patch, k in zip(bp["boxes"], keep):
            patch.set_facecolor(CLASS_COLOURS[k + 1])
        for med in bp["medians"]:
            med.set_color("k")
        h_.set_yticks(range(1, len(keep) + 1), [short[k + 1] for k in keep])
        h_.tick_params(axis="y", labelsize=6.5)
        if i == n - 1:
            h_.set_xlabel("NDVI, pre minus post")
            cb = fig.colorbar(im, cax=c_.inset_axes([0.1, -0.2, 0.8, 0.06]), orientation="horizontal")
            cb.set_label("NDVI, pre minus post", fontsize=6.5, labelpad=1)
            cb.ax.tick_params(labelsize=6, length=2, pad=1)
        if i == 0:
            a_.set_title("After the fire, S4-08 outline")
            b_.set_title("Our L1B map against S4-08")
            c_.set_title("Change in NDVI")
            h_.set_title("Change in NDVI by class")
    fig.legend(handles=[Patch(fc=CLASS_COLOURS[c], ec="0.5", lw=0.3, label=CLASS_NAMES[c]) for c in CLASS_NAMES],
               loc="lower center", bbox_to_anchor=(0.33, 0.0), ncol=4, frameon=False, handlelength=1.2,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.985, top=1 - 7 / Hmm, bottom=17 / Hmm, wspace=0.42, hspace=0.1)
    fig.savefig(ctx.figure("fig_s408_diff.pdf"), dpi=300)
    plt.close(fig)
    vs = [v for v in ("dndvi", "dndre", "lbai", "s2dnbr") if v in S and S[v].notna().any()]
    labs = [k for k in LABELLINGS if f"y:{k}" in S]
    cols = {"S4-08": "#00a6c8", "Ours, L1B": "#d000d0", "Ours, L1C": "#f28ad8", "Reference": "#333333"}
    fig, ax = plt.subplots(1, len(vs), figsize=(180 * MM, 52 * MM), squeeze=False)
    for j, v in enumerate(vs):
        q = ax[0, j]
        for k in labs:
            Sk = S[S[f"y:{k}"].notna()]
            x, y = binned(Sk[v].to_numpy(float), Sk[f"y:{k}"].astype(float).to_numpy())
            q.plot(x, y, "-o", ms=2, lw=1, color=cols[k], label=k)
        q.set_xlabel(VARS[v])
        q.set_ylim(-0.02, 1.02)
        q.set_ylabel("Share mapped burnt" if j == 0 else "")
    ax[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ctx.figure("fig_s408_threshold.pdf"), dpi=300)
    plt.close(fig)
    log("written fig_s408_diff.pdf and fig_s408_threshold.pdf")


STAGES = {"s408diff": run}
