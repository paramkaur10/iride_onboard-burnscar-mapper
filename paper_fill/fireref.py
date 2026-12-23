"""Stage fireref (CPU, minutes): the three S4-08 fires against the service provider's reference areas.

The provider of S4-08 drew the reference areas of its validation on Sentinel-2 super-resolution: one burnt polygon per
fire, for Monterosso Calabro, Acri and Ricadi. They were shared by ASI on 4 Dec 2026 and are not a contractual
deliverable. Point --fire-reference at their folder; files are matched to fires by the first word of the fire's name.

For each fire the stage works on the grid of the post-fire L1C (the maps of the L1B test, --l1b-maps). It compares:
  network L1C and network L1B   burn patches >= --mmu ha; cloud, shadow and no data are not compared
  S4-08 service                  the product files in --product (point it at the V0 files)
  EFFIS                          2026 perimeters up to the date of the image
  Sentinel-2 dNBR                stage s2, if sample/fires_design.csv was there when it ran
The comparison covers the pixels within --ratio-buffer m (default 200) of any of these maps or of the reference.

Measures, as in Table 4 (map row first):
  omission = e21 / (e11 + e21)
  commission = e12 / (e11 + e12)
  Dice = 2 e11 / (2 e11 + e12 + e21)
  relative bias = (e12 - e21) / (e11 + e21)
They are given per fire and pooled. The provider made both the S4-08 product and this reference, so S4-08 against
it is not an independent test. The network against it is: the reference was drawn without our maps.

Writes reference/fires_provider.csv, tables/tab_field_fires.tex (the fire block of Table 4, pooled) and
tables/tab_fires_provider.tex (per fire, supplement).
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from common import BURN, NODATA, UNSEEN, load_effis, log, mmu_filter, put_numbers, rasterize, to_crs, write_rows

ORDER = ["Network, L1B", "Network, L1C", "S4-08 service", "EFFIS", "Sentinel-2 dNBR"]
TAGS = {"Network, L1B": "NetLB", "Network, L1C": "NetLC", "S4-08 service": "Svc", "EFFIS": "Effis",
        "Sentinel-2 dNBR": "Stwo"}


def scores(e11, e12, e21):
    return dict(omission=e21 / (e11 + e21) if e11 + e21 else np.nan,
                commission=e12 / (e11 + e12) if e11 + e12 else np.nan,
                dice=2 * e11 / (2 * e11 + e12 + e21) if 2 * e11 + e12 + e21 else np.nan,
                relative_bias=(e12 - e21) / (e11 + e21) if e11 + e21 else np.nan)


def run(ctx):
    import geopandas as gpd
    import serco_compare as SC
    from reference import warp_on
    a, out = ctx.a, ctx.d("reference")
    if not a.fire_reference or not ctx.p(a.fire_reference).exists():
        log("no --fire-reference folder: stage skipped")
        return
    refs = SC.files([str(ctx.p(a.fire_reference))])
    pdir = ctx.p(a.product)
    prod = SC.files([str(pdir / "vector")]) if (pdir / "vector").is_dir() else (SC.files([str(pdir)]) if pdir.exists() else [])
    eg = ctx.out / "scenes" / "effis.gpkg"
    E = gpd.read_file(eg) if eg.exists() else load_effis(ctx.p(a.effis), a.year)
    E["fire_date"] = pd.to_datetime(E.fire_date)
    md = ctx.p(a.l1b_maps)
    rows = []
    for name, ev in SC.EVENTS.items():
        word = name.split()[0].lower()
        rf = [p for p in refs if word in p.name.lower()]
        fc, fb = md / f"{ev['post']}_map_from_l1c.tif", md / f"{ev['post']}_map_from_l1b_on_l1c_grid.tif"
        if not rf or not fc.exists():
            log(f"{name}: reference ({len(rf)} files) or map {fc.name} missing")
            continue
        mc, grid = SC.read_map(fc)
        H, W, T, crs = grid
        px, px2 = abs(T.a), abs(T.a * T.e)
        ref = SC.mask_from(rf, grid, [1.0])
        maps = {}
        for label, m in (("Network, L1C", mc), ("Network, L1B", SC.read_map(fb, grid)[0] if fb.exists() else None)):
            if m is not None:
                maps[label] = (mmu_filter(np.isin(m, BURN), px2, a.mmu), (m != NODATA) & ~np.isin(m, UNSEEN))
        if prod:
            maps["S4-08 service"] = (SC.mask_from(prod, grid, [1.0]), np.ones((H, W), bool))
        t = pd.Timestamp(ev["post"][6:14])
        fires = E[E.fire_date <= t]
        maps["EFFIS"] = (rasterize(to_crs(fires.geometry, crs), (H, W), T) if len(fires) else np.zeros((H, W), bool),
                         np.ones((H, W), bool))
        f2 = ctx.out / "s2" / f"fire_{name.replace(' ', '_')}_burnt.tif"
        if f2.exists():
            s2 = warp_on(f2, T, (H, W), crs)
            maps["Sentinel-2 dNBR"] = (s2 == 1, s2 != 255)
        if not ref.any():
            log(f"{name}: the reference is not on the grid of {ev['post']}")
            continue
        rr, cc = np.nonzero(ref)
        pad = int(np.ceil((500 + a.ratio_buffer) / px)) + 4
        sl = (slice(max(rr.min() - pad, 0), min(rr.max() + pad + 1, H)),
              slice(max(cc.min() - pad, 0), min(cc.max() + pad + 1, W)))
        near = ndimage.distance_transform_edt(~ref[sl]) * px <= 500        # maps count within 500 m of this fire
        union = ref[sl].copy()
        for b, _ in maps.values():
            union |= b[sl] & near
        aoi = ndimage.distance_transform_edt(~union) * px <= a.ratio_buffer
        r = ref[sl] & aoi
        log(f"{name}: reference {r.sum() * px2 / 1e4:.1f} ha on the grid of {ev['post']}")
        for label, (b, v) in maps.items():
            bb, vv = b[sl] & aoi, v[sl] & aoi
            e11, e12, e21 = int((bb & r & vv).sum()), int((bb & ~r & vv).sum()), int((~bb & r & vv).sum())
            rows.append(dict(fire=name, map=label, e11=e11, e12=e12, e21=e21, map_ha=bb.sum() * px2 / 1e4,
                             ref_ha=r.sum() * px2 / 1e4, not_compared_ha=(aoi & ~vv).sum() * px2 / 1e4,
                             **scores(e11, e12, e21)))
            log(f"  {label:16s} {rows[-1]['map_ha']:7.1f} ha; omission {100 * rows[-1]['omission']:5.1f}%, "
                f"commission {100 * rows[-1]['commission']:5.1f}%, Dice {rows[-1]['dice']:.3f}")
    if not rows:
        return
    R = pd.DataFrame(rows)
    R.to_csv(out / "fires_provider.csv", index=False)
    g = R.groupby("map")[["e11", "e12", "e21"]].sum()
    block = ["\\multicolumn{5}{@{}l}{\\textit{Three Calabrian fires, against the service provider's reference "
             "(Sentinel-2 super-resolution)}} \\\\"]
    nums = {}
    for label in ORDER:
        if label in g.index:
            s = scores(*g.loc[label])
            block.append(f"{label} & {100 * s['omission']:.1f} & {100 * s['commission']:.1f} & {s['dice']:.2f} & "
                         f"{100 * s['relative_bias']:+.1f} \\\\")
            t = TAGS[label]
            nums.update({f"{t}OE": f"{100 * s['omission']:.1f}", f"{t}CE": f"{100 * s['commission']:.1f}",
                         f"{t}Dice": f"{s['dice']:.2f}", f"{t}RelB": f"{100 * s['relative_bias']:+.1f}"})
    write_rows(ctx.table("tab_field_fires.tex"), block)
    per = []
    for fire, gg in R.groupby("fire", sort=False):
        for i, r in enumerate(gg.set_index("map").reindex([m for m in ORDER if m in set(gg["map"])]).itertuples()):
            per.append(f"{fire if i == 0 else ''} & {r.Index} & {r.map_ha:.1f} & {r.ref_ha:.1f} & "
                       f"{100 * r.omission:.1f} & {100 * r.commission:.1f} & {r.dice:.2f} \\\\")
        per.append("\\midrule")
    write_rows(ctx.table("tab_fires_provider.tex"), per[:-1])
    put_numbers(ctx, "Fref", nums)


STAGES = {"fireref": run}
