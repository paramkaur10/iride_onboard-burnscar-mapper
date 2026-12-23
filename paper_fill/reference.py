"""Stage reference (CPU, minutes): Table 4 from the analysts' outlines.

Inputs in --analysts: A.gpkg and B.gpkg, then C.gpkg (see sample/analysts/ANALYSTS.md). On each tile and fire area,
on the grid of the HEO image:
  reference   where A and B agree, their label; where they disagree, C's label if it is A's or B's; else unmapped.
              Run with A and B only, the stage writes for_C.gpkg (the areas where they disagree, nothing else) into
              sample/analysts/ and stops: send it to C, put C.gpkg in --analysts and run again.
  maps        network (L1C, patches >= MMU), EFFIS (2026 perimeters up to the date of the image) and Sentinel-2 dNBR
              (stage s2, patches >= MMU). On the three S4-08 fires also the network from L1B and the S4-08 map.
  compared    pixels where the reference is burnt or unburnt and the map has an observation (network: not cloud,
              shadow or no data; dNBR: clear in both images).
Estimates on the stratified sample (Stehman 2013; Boschetti et al. 2019): totals per stratum weighted by N_h / n_h,
ratio estimators with their standard errors:
  omission = e21 / (e11 + e21), commission = e12 / (e11 + e12), Dice = 2 e11 / (2 e11 + e12 + e21),
  relative bias = (e12 - e21) / (e11 + e21); e = area (map row first: 1 burnt, 2 unburnt; reference second).
Differences between maps: paired bootstrap over the tiles, resampled within the strata.
With --clc the same estimates by CORINE land cover (domains).
The three fires outlined in full are reported apart, as pixel counts (a census, no sampling error).

Writes reference/counts.csv, estimates.csv, by_landcover.csv, differences.csv, agreement.csv, fires.csv and
tables/tab_field.tex, tables/tab_landcover.tex.
"""
import numpy as np
import pandas as pd

from common import (BURN, NODATA, UNSEEN, log, mmu_filter, put_numbers, rasterize, read_csv, to_crs, to_gpkg,
                    write_rows, write_tif)

MAPS = ["Network, L1C", "EFFIS", "Sentinel-2 dNBR"]
FIRE_MAPS = ["Network, L1B", "Network, L1C", "S4-08 service", "EFFIS", "Sentinel-2 dNBR"]
CLC_GROUPS = ["forest", "shrub", "other natural", "agriculture", "artificial", "water"]


# ---- outlines --------------------------------------------------------------------------------------------------------
def code_of(v):
    s = str(v).strip().lower()
    if s in ("1", "burnt", "burned", "burn", "b", "bruciato", "bruciata"):
        return 1
    if s in ("0", "unburnt", "unburned", "island", "not burnt", "non bruciato"):
        return 0
    if s in ("2", "unmapped", "cloud", "shadow", "nodata", "no data", "unknown", "non classificabile"):
        return 2
    if s in ("3", "checked", "done", "tile", "controllato"):
        return 3
    if s in ("4", "old", "old burn", "old scar", "vecchio", "vecchia"):
        return 4
    return None


def read_outlines(path):
    import geopandas as gpd
    if not path.exists():
        return None
    g = gpd.read_file(path)
    low = {c.lower(): c for c in g.columns}
    tid = next((low[c] for c in ("tile_id", "tile", "tileid", "name", "id") if c in low), None)
    cls = next((low[c] for c in ("class", "cls", "label", "classe", "type") if c in low), None)
    if tid is None or cls is None:
        raise RuntimeError(f"{path}: fields tile_id and class are needed (found {list(g.columns)})")
    g["tile_id"] = g[tid].astype(str)
    g["code"] = g[cls].map(code_of)
    bad = g.code.isna().sum()
    if bad:
        log(f"{path.name}: {bad} polygons with an unknown class ({sorted(g[g.code.isna()][cls].astype(str).unique())[:5]})"
            " left out")
    if g.crs is None:
        raise RuntimeError(f"{path}: no CRS")
    return g[g.code.notna()]


def labels_on(G, tid, shape, T, crs):
    """0 unburnt, 1 burnt, 2 unmapped on the grid, or None if the analyst has not done this tile."""
    g = G[G.tile_id == tid]
    if not len(g):
        return None
    g = g.to_crs(crs)
    lab = np.zeros(shape, np.uint8)
    for code in (1, 4, 0, 2):
        sel = g[g.code == code]
        if len(sel):
            lab[rasterize(list(sel.geometry), shape, T)] = code
    return lab


def combine(a, b, c):
    """Reference from A and B, with C where they disagree (None: not yet). Returns (reference, disagreement)."""
    dis = a != b
    if not dis.any():
        return a.copy(), dis
    if c is None:
        return None, dis
    ref = np.where(~dis, a, np.where((c == a) | (c == b), c, 2)).astype(np.uint8)
    return ref, dis


# ---- estimators ------------------------------------------------------------------------------------------------------
def counts(ref, burnt, valid):
    """Areas in pixels: e11 map and reference burnt, e12 map burnt only, e21 reference burnt only, e22 neither."""
    v = valid & (ref < 2)
    r, m = (ref == 1) & v, burnt & v
    return dict(e11=int((r & m).sum()), e12=int((m & ~r).sum()), e21=int((r & ~m).sum()), e22=int((v & ~r & ~m).sum()),
                excluded=int((ref < 2).sum() - v.sum()))


def strat_ratio(y, x, st, N):
    """Stratified ratio estimate of sum(y) / sum(x) over the population and its standard error."""
    y, x, st = np.asarray(y, float), np.asarray(x, float), np.asarray(st)
    Y = X = 0.0
    for h in np.unique(st):
        s = st == h
        Y += N[h] * y[s].mean()
        X += N[h] * x[s].mean()
    if X <= 0:
        return np.nan, np.nan
    R, v = Y / X, 0.0
    for h in np.unique(st):
        s = st == h
        n = int(s.sum())
        if n > 1:
            v += N[h] ** 2 * (1 - n / N[h]) * np.var(y[s] - R * x[s], ddof=1) / n
    return R, float(np.sqrt(v) / X)


METRICS = {"omission": lambda e: (e.e21, e.e11 + e.e21), "commission": lambda e: (e.e12, e.e11 + e.e12),
           "dice": lambda e: (e.e12 + e.e21, 2 * e.e11 + e.e12 + e.e21),
           "relative_bias": lambda e: (e.e12 - e.e21, e.e11 + e.e21)}


def estimate(C, N):
    """{metric: (value, se)} from per-tile counts C (columns e11, e12, e21, e22, stratum)."""
    out = {}
    for k, f in METRICS.items():
        y, x = f(C)
        R, se = strat_ratio(y, x, C.stratum, N)
        out[k] = (1 - R, se) if k == "dice" else (R, se)
    out["ref_area_px"] = (sum(N[h] * (C[C.stratum == h].e11 + C[C.stratum == h].e21).mean()
                              for h in C.stratum.unique()), np.nan)
    return out


def boot_diff(C, N, a, b, B, rng):
    """Paired bootstrap of map a minus map b (tiles resampled within strata): {metric: (mean, lo, hi, p)}."""
    A = C[C["map"] == a].set_index("tile_id")
    Bm = C[C["map"] == b].set_index("tile_id")
    tiles = A.index.intersection(Bm.index)
    A, Bm = A.loc[tiles], Bm.loc[tiles]
    st = A.stratum.to_numpy()
    groups = {h: np.nonzero(st == h)[0] for h in np.unique(st)}
    res = {k: [] for k in METRICS}
    for _ in range(B):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups.values()])
        for k, f in METRICS.items():
            vals = []
            for M in (A, Bm):
                y, x = f(M.iloc[idx])
                Y = sum(N[h] * np.asarray(y)[st[idx] == h].mean() for h in groups)
                X = sum(N[h] * np.asarray(x)[st[idx] == h].mean() for h in groups)
                r = Y / X if X > 0 else np.nan
                vals.append(1 - r if k == "dice" else r)
            res[k].append(vals[0] - vals[1])
    out = {}
    for k, v in res.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if not len(v):
            out[k] = (np.nan,) * 4
            continue
        p = 2 * min((v <= 0).mean(), (v >= 0).mean())
        out[k] = (float(v.mean()), *np.percentile(v, [2.5, 97.5]).tolist(), float(min(p, 1.0)))
    return out


# ---- maps on a grid --------------------------------------------------------------------------------------------------
def network_on(ctx, key, r0, c0, shape):
    from common import read_window
    win = (r0, r0 + shape[0], c0, c0 + shape[1])
    m, _, _ = read_window(ctx.out / "maps" / f"{key}.tif", win)
    b, _, _ = read_window(ctx.out / "maps" / f"{key}_burn_mmu.tif", win)
    return b == 1, (m != NODATA) & ~np.isin(m, UNSEEN)


def warp_on(path, T, shape, crs, fill=255):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    with rasterio.open(path) as d:
        with WarpedVRT(d, crs=crs, transform=T, width=shape[1], height=shape[0], resampling=Resampling.nearest,
                       nodata=fill) as v:
            return v.read(1)


def s2_on(ctx, tid, T, shape, crs):
    f = ctx.out / "s2" / f"{tid}_burnt.tif"
    if not f.exists():
        return None, None
    a = warp_on(f, T, shape, crs)
    return a == 1, a != 255


def clc_on(ctx, T, shape, crs):
    """CORINE group index (0-5 as CLC_GROUPS, 255 unknown) on the grid, or None without --clc."""
    if not ctx.a.clc:
        return None
    a = warp_on(ctx.p(ctx.a.clc), T, shape, crs, fill=0).astype(np.int32)
    g = np.full(shape, 255, np.uint8)
    codes = np.array([111, 112, 121, 122, 123, 124, 131, 132, 133, 141, 142, 211, 212, 213, 221, 222, 223, 231, 241,
                      242, 243, 244, 311, 312, 313, 321, 322, 323, 324, 331, 332, 333, 334, 335, 411, 412, 421, 422,
                      423, 511, 512, 521, 522, 523])
    if np.isin(a, codes).mean() > 0.5:                  # the raster holds CLC codes (111 ... 523)
        code = a
    else:                                               # grid codes 1-44 of the CLC raster
        lut = np.concatenate([[0], codes, np.zeros(300, int)])
        code = lut[np.clip(a, 0, len(lut) - 1)]
    g[(code >= 100) & (code < 200)] = 4
    g[(code >= 200) & (code < 300)] = 3
    g[(code >= 310) & (code < 320)] = 0
    g[(code >= 320) & (code < 330)] = 1
    g[(code >= 330) & (code < 400)] = 2
    g[code >= 400] = 5
    return g


def effis_on(E, t, T, shape, crs):
    fires = E[E.fire_date <= t]
    return rasterize(to_crs(fires.geometry, crs), shape, T) if len(fires) else np.zeros(shape, bool)


# ---- stage -----------------------------------------------------------------------------------------------------------
def run(ctx):
    import geopandas as gpd
    from rasterio.transform import Affine
    a, out = ctx.a, ctx.d("reference")
    an = ctx.p(a.analysts)
    A, B, Cc = (read_outlines(an / f"{x}.gpkg") for x in "ABC")
    if A is None:
        log(f"the outlines of analyst A are not in {an} yet (A.gpkg)")
        return
    single = B is None or B.tile_id.nunique() < 0.5 * A.tile_id.nunique()
    if single:
        log("one analyst: A's outlines are the reference" + ("" if B is None else
            f"; B outlined {B.tile_id.nunique()} tiles as a check of agreement"))
    old_px = 0
    D = read_csv(ctx.out / "sample" / "design.csv", "design of the sample")
    Fd = read_csv(ctx.out / "sample" / "fires_design.csv")
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg")
    E["fire_date"] = pd.to_datetime(E.fire_date)
    units = []
    if D is not None:
        for r in D.itertuples():
            units.append(("tile", r, Affine(r.px, 0, r.x0, 0, -r.px, r.y0), (int(r.n), int(r.n))))
    if Fd is not None:
        for r in Fd.itertuples():
            units.append(("fire", r, Affine(r.px, 0, r.x0, 0, -r.px, r.y0), (int(r.h), int(r.w))))
    rows, agree, need_c, missing, islands, fires = [], [], [], [], [], []
    fire_maps = fire_map_loader(ctx, E)
    for kind, r, T, shape in units:
        tid, crs = r.tile_id, r.crs
        la = labels_on(A, tid, shape, T, crs)
        lb = labels_on(B, tid, shape, T, crs) if B is not None else None
        if la is None or (lb is None and not single):
            missing.append(tid)
            continue
        if single:
            ref, dis = la.copy(), np.zeros(shape, bool)
        else:
            lc = labels_on(Cc, tid, shape, T, crs) if Cc is not None else None
            ref, dis = combine(la, lb, lc)
        if lb is not None:
            both = (la < 2) & (lb < 2)
            agree.append(dict(tile_id=tid, kind=kind, pixels=int(both.sum()), same=int((both & (la == lb)).sum()),
                              a_burnt=int((la == 1).sum()), b_burnt=int((lb == 1).sum()),
                              both_burnt=int(((la == 1) & (lb == 1)).sum()), disagree=int((la != lb).sum())))
        if ref is None:
            need_c.append((tid, dis, T, crs))
            continue
        old_px += int((ref == 4).sum())
        ref = np.where(ref == 4, 1 if tuple(BURN) == (1, 2) else 2, ref).astype(np.uint8)
        write_tif(ctx.d("reference/rasters") / f"{tid}.tif", ref, T, crs, nodata=None)
        if kind == "tile":
            t = pd.Timestamp(r.time)
            maps = {"Network, L1C": network_on(ctx, r.key, r.r0, r.c0, shape),
                    "EFFIS": (effis_on(E, t, T, shape, crs), np.ones(shape, bool)),
                    "Sentinel-2 dNBR": s2_on(ctx, tid, T, shape, crs)}
            cover = clc_on(ctx, T, shape, crs)
            for name, (mb, valid) in maps.items():
                if mb is None:
                    continue
                rows.append(dict(tile_id=tid, key=r.key, stratum=r.stratum, map=name, domain="all",
                                 **counts(ref, mb, valid)))
                if cover is not None:
                    for gi, gname in enumerate(CLC_GROUPS):
                        dom = cover == gi
                        rows.append(dict(tile_id=tid, key=r.key, stratum=r.stratum, map=name, domain=gname,
                                         **counts(ref, mb & dom, valid & dom)))
            eff, (nb, nv) = maps["EFFIS"][0], maps["Network, L1C"]
            v = nv & (ref < 2) & eff
            islands.append(dict(tile_id=tid, inside=int(v.sum()), net_unburnt=int((v & ~nb).sum()),
                                net_unburnt_ref_unburnt=int((v & ~nb & (ref == 0)).sum())))
        else:
            for name, (mb, valid) in fire_maps(r, T, shape, crs).items():
                fires.append(dict(fire=r.name, map=name, **counts(ref, mb, valid)))
    if old_px:
        log(f"old scars outlined: {old_px} pixels, " + ("counted as burnt" if tuple(BURN) == (1, 2)
                                                         else "left out of the comparison (fresh-burn product)"))
        put_numbers(ctx, "Ref", {"OldPx": old_px})
    if missing:
        log(f"{len(missing)} tiles or fire areas not done by A or B (no outlines, no checked square): "
            f"{missing[:5]}{' ...' if len(missing) > 5 else ''}")
    Ag = pd.DataFrame(agree)
    Ag.to_csv(out / "agreement.csv", index=False)
    if len(Ag):
        same = Ag.same.sum() / max(Ag.pixels.sum(), 1)
        dice = 2 * Ag.both_burnt.sum() / max(Ag.a_burnt.sum() + Ag.b_burnt.sum(), 1)
        log(f"A and B on {len(Ag)} tiles: {same:.2%} of the pixels both mapped alike; Dice of their burnt areas "
            f"{dice:.3f}")
        put_numbers(ctx, "Ref", {"AgreePct": f"{100 * same:.1f}", "AgreeDice": f"{dice:.2f}", "AgreeTiles": len(Ag)})
    if need_c:
        for_c(ctx, need_c)
        if Cc is None:
            return
        log(f"{len(need_c)} areas still wait for C (C.gpkg has nothing on them)")
    C = pd.DataFrame(rows)
    if not len(C):
        log("nothing to estimate yet")
        return
    C.to_csv(out / "counts.csv", index=False)
    N = D.groupby("stratum").N_h.first().to_dict()
    est = []
    for (name, dom), g in C.groupby(["map", "domain"], sort=False):
        e = estimate(g, N)
        est.append(dict(map=name, domain=dom, tiles=g.tile_id.nunique(),
                        **{f"{k}": e[k][0] for k in METRICS}, **{f"{k}_se": e[k][1] for k in METRICS}))
    Es = pd.DataFrame(est)
    Es.to_csv(out / "estimates.csv", index=False)
    log("estimates (stratified):\n" + Es[Es.domain == "all"].round(4).to_string(index=False))
    rng = np.random.default_rng(a.seed)
    Ca = C[C.domain == "all"]
    dif = []
    for other in [m for m in MAPS[1:] if m in set(Ca["map"])]:
        for k, (m_, lo, hi, p) in boot_diff(Ca, N, "Network, L1C", other, 200 if a.quick else a.boot, rng).items():
            dif.append(dict(a="Network, L1C", b=other, metric=k, difference=m_, lo=lo, hi=hi, p=p))
    pd.DataFrame(dif).to_csv(out / "differences.csv", index=False)
    Fi = pd.DataFrame(fires)
    if len(Fi):
        Fi.to_csv(out / "fires.csv", index=False)
    tables(ctx, Es, Fi, D, pd.DataFrame(islands))


def fire_map_loader(ctx, E):
    """Maps on the grid of a fire area: the L1C and L1B maps of the L1B test, S4-08, EFFIS, dNBR."""
    cache = {}

    def load(r, T, shape, crs):
        import rasterio
        maps_dir = ctx.p(ctx.a.l1b_maps)
        out = {}
        for name, f in (("Network, L1C", maps_dir / f"{r.post}_map_from_l1c.tif"),
                        ("Network, L1B", maps_dir / f"{r.post}_map_from_l1b_on_l1c_grid.tif")):
            if not f.exists():
                continue
            if f not in cache:
                with rasterio.open(f) as d:
                    m = d.read(1)
                    px2 = abs(d.transform.a * d.transform.e)
                b = mmu_filter(np.isin(m, BURN), px2, ctx.a.mmu)
                cache[f] = (b, (m != NODATA) & ~np.isin(m, UNSEEN))
            b, v = cache[f]
            sl = (slice(r.r0, r.r0 + shape[0]), slice(r.c0, r.c0 + shape[1]))
            out[name] = (b[sl], v[sl])
        try:
            import serco_compare as SC
            pdir = ctx.p(ctx.a.product)
            prod = SC.files([str(pdir / "vector")]) if (pdir / "vector").is_dir() else []
            prod = prod or (SC.files([str(pdir)]) if pdir.exists() else [])
            if not prod:
                raise FileNotFoundError(pdir)
            s = SC.mask_from(prod, (shape[0], shape[1], T, crs), [1.0])
            out["S4-08 service"] = (s, np.ones(shape, bool))
            log(f"  {r.name}: S4-08 {s.sum() * abs(T.a * T.e) / 1e4:.1f} ha in the area (Table 6 has the service area)")
        except Exception as e:
            log(f"  {r.name}: S4-08 not read ({e})")
        out["EFFIS"] = (effis_on(E, pd.Timestamp(r.post[6:14]), T, shape, crs), np.ones(shape, bool))
        sb, sv = s2_on(ctx, r.tile_id, T, shape, crs)
        if sb is not None:
            out["Sentinel-2 dNBR"] = (sb, sv)
        return out
    return load


def for_c(ctx, need):
    """for_C.gpkg: the areas where A and B disagree, as polygons with tile_id only."""
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import shape as shp
    parts = []
    for tid, dis, T, crs in need:
        geoms = [shp(g) for g, v in features.shapes(dis.astype(np.uint8), mask=dis, transform=T) if v == 1]
        parts.append(gpd.GeoDataFrame(dict(tile_id=[tid] * len(geoms)), geometry=geoms, crs=crs).to_crs(4326))
    f = ctx.d("sample/analysts") / "for_C.gpkg"
    to_gpkg(pd.concat(parts), f)
    log(f"{len(need)} areas where A and B disagree: {f}. Send it to analyst C (with the tiles), then put C.gpkg in "
        f"{ctx.p(ctx.a.analysts)} and run this stage again.")


def fmt(v, se, k=1, pct=True, sign=False):
    if not np.isfinite(v):
        return "--"
    f = 100 if pct else 1
    return f"{f * v:{'+' if sign else ''}.{k}f}" + (f"\\,$\\pm$\\,{f * se:.{k}f}" if np.isfinite(se) else "")


def tables(ctx, Es, Fi, D, Isl):
    rows = [f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Stratified sample: {D.tile_id.nunique()} tiles of "
            f"{D.key.nunique()} HEO scenes}}}} \\\\"]
    al = Es[Es.domain == "all"].set_index("map")
    for name in MAPS:
        if name in al.index:
            r = al.loc[name]
            rows.append(f"{name} & {fmt(r.omission, r.omission_se)} & {fmt(r.commission, r.commission_se)} & "
                        f"{fmt(r.dice, r.dice_se, 2, False)} & {fmt(r.relative_bias, r.relative_bias_se, sign=True)} \\\\")
    if len(Fi):
        rows += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Three Calabrian fires, outlined in full}} \\\\"]
        g = Fi.groupby("map")[["e11", "e12", "e21"]].sum()
        for name in FIRE_MAPS:
            if name in g.index:
                e = g.loc[name]
                oe, ce = e.e21 / (e.e11 + e.e21), e.e12 / (e.e11 + e.e12)
                dc, rb = 2 * e.e11 / (2 * e.e11 + e.e12 + e.e21), (e.e12 - e.e21) / (e.e11 + e.e21)
                rows.append(f"{name} & {100 * oe:.1f} & {100 * ce:.1f} & {dc:.2f} & {100 * rb:+.1f} \\\\")
    write_rows(ctx.table("tab_field.tex"), rows)
    lc = Es[Es.domain != "all"]
    if len(lc):
        rows = []
        for dom, g in lc.groupby("domain", sort=False):
            for r in g.itertuples():
                rows.append(f"{dom.capitalize() if r.map == g['map'].iloc[0] else ''} & {r.map} & {r.tiles} & "
                            f"{fmt(r.omission, r.omission_se)} & {fmt(r.commission, r.commission_se)} & "
                            f"{fmt(r.dice, r.dice_se, 2, False)} \\\\")
            rows.append("\\midrule")
        write_rows(ctx.table("tab_landcover.tex"), rows[:-1])
        net = lc[lc["map"] == "Network, L1C"].dropna(subset=["omission"])
        if len(net):
            put_numbers(ctx, "Ref", {"WorstOmission": net.sort_values("omission").domain.iloc[-1],
                                     "WorstCommission": net.sort_values("commission").domain.iloc[-1]})
    nums = {}
    for name, tag in (("Network, L1C", "Net"), ("EFFIS", "Effis"), ("Sentinel-2 dNBR", "Stwo")):
        if name in al.index:
            r = al.loc[name]
            nums.update({f"{tag}OE": f"{100 * r.omission:.1f}", f"{tag}CE": f"{100 * r.commission:.1f}",
                         f"{tag}Dice": f"{r.dice:.2f}", f"{tag}RelB": f"{100 * r.relative_bias:+.1f}"})
    if len(Isl) and Isl.inside.sum():
        nums["IslandShare"] = f"{100 * Isl.net_unburnt.sum() / Isl.inside.sum():.1f}"
        nums["IslandTrue"] = f"{100 * Isl.net_unburnt_ref_unburnt.sum() / max(Isl.net_unburnt.sum(), 1):.0f}"
    put_numbers(ctx, "Ref", nums)


STAGES = {"reference": run}
