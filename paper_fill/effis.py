"""Stages scenes, maps and effis: the HEO scenes of 2026, which of them the network has seen, their maps, Table 5.

scenes (CPU, minutes)
  Every HEO scene of data/tables/scenes.csv with its role in the training. The role is found from the pool's window
  tables, not from the declared split:
    train    windows in train
    search   in heo_search
    val      in heo_val
    test     in heo_test
    unused   in none of them
  A scene with several roles takes the first in that order. Each scene also gets its footprint, its acquisition time
  and the 2026 EFFIS fires it covers. A fire is post-fire for a scene when the image is 0 to --max-delay days after
  the fire date.
  Writes:
    scenes/scenes.csv     the scene table described above
    scenes/matches.csv    every pair of fire and scene
    scenes/effis.gpkg     the 2026 EFFIS fires
  It also prints the roles of the flatsat scenes and of the three S4-08 fires.
  Only the roles in --use (default test,unused) enter Tables 4 and 5.

maps (CPU with OpenVINO, about a minute per scene)
  The delivered network (IR, delivered normalisation) on every scene of --use. Writes maps/<key>.tif (classes,
  255 no data) and maps/<key>_burn_mmu.tif (burn patches of at least --mmu ha: 1; 0 elsewhere; 255 no data).

effis (CPU, minutes)
  Table 5. Each EFFIS fire covered after the fire by a scene of --use is taken on its first image where at least
  --min-seen of the perimeter is observed (not cloud, shadow or no data). On that image:
    detected    at least --detect-ha of mapped burn (patches >= MMU) inside the perimeter
    area ratio  mapped burn within --ratio-buffer m of the perimeter / EFFIS area (median per size class)
  Also: the burns >= MMU mapped further than --near m from every 2026 perimeter, for checking
  (effis/outside_patches.csv, quick looks in effis/outside/), and Table 1 (fires by region, and the full list).
"""
import tempfile

import numpy as np
import pandas as pd

from pathlib import Path

from common import (BURN, KEY_RE, NODATA, SIZE_CLASSES, UNSEEN, band_indexes, footprint, key_time, load_effis, log,
                    mmu_filter, need, num, put_numbers, rasterize, read_csv, read_window, regions_of, sat_of,
                    scene_key, short_date, tex, to_crs, to_gpkg, window_of, write_rows, write_tif)

ROLES = ["train", "search", "val", "test"]
POOL_SETS = {"train": "train", "heo_search": "search", "heo_val": "val", "heo_test": "test"}
FLATSAT = ["IMH03_20260818T130822", "IMH03_20260824T122543", "IMH06_20260821T123102", "IMH08_20260906T122519"]


def _col(df, names):
    low = {c.lower(): c for c in df.columns}
    return next((low[n] for n in names if n in low), None)


# ---- scenes ----------------------------------------------------------------------------------------------------------
def l1b_test_rows(ctx, have):
    """The acquisitions of the L1B test (--l1b-folder) that scenes.csv does not list (role l1btest: the network never
    saw them). Their L1C is classified by the maps stage; the footprint comes from their map in --l1b-maps."""
    try:
        import l1b_l1c_test as T
        P = T.pairs(ctx.p(ctx.a.l1b_folder))
    except Exception as e:
        log(f"acquisitions of the L1B test not added ({e})")
        return []
    md, rows = ctx.p(ctx.a.l1b_maps), []
    for key, z in sorted(P.items()):
        f = md / f"{key}_map_from_l1c.tif"
        if key in have or "1C" not in z:
            continue
        if not f.exists():
            log(f"L1B test {key}: {f.name} not found, not added")
            continue
        rows.append(dict(scene_name=key, key=key, role="l1btest", source="l1b_test", fp_src=str(f), split_declared="",
                         img_path=str(z["1C"]), scale=np.nan))
    return rows


def stage_scenes(ctx):
    import geopandas as gpd
    a, out = ctx.a, ctx.d("scenes")
    sc = pd.read_csv(need(ctx.p(a.scenes), "scene table"))
    c_scene, c_img = _col(sc, ["scene", "name", "key"]), _col(sc, ["img", "image", "stack", "path"])
    c_src, c_split, c_scale = _col(sc, ["source"]), _col(sc, ["split"]), _col(sc, ["scale"])
    heo = sc[sc[c_src].astype(str).str.lower().str.startswith("heo")] if c_src else \
        sc[sc[c_img].astype(str).str.contains("heo", case=False)]
    heo = heo.copy()
    heo["scene_name"] = (heo[c_scene] if c_scene else heo[c_img]).astype(str)
    heo["key"] = [scene_key(Path(i).name) if KEY_RE.search(Path(i).name) else scene_key(s)
                  for s, i in zip(heo.scene_name, heo[c_img].astype(str))]
    roles, n_pool = {}, 0
    for name, role in POOL_SETS.items():
        f = ctx.p(a.pool) / f"{name}_windows.csv"
        if f.exists():
            w = pd.read_csv(f, usecols=lambda c: c == "scene")
            for k in set(w["scene"].astype(str)):
                roles.setdefault(k, set()).add(role)
                n_pool += 1
        else:
            log(f"{f} not found: the role '{role}' cannot be checked")
    heo["role"] = [next((r for r in ROLES if r in roles.get(k, ())), "unused") for k in heo.scene_name]
    if n_pool and not (heo.role != "unused").any():
        raise RuntimeError("none of the scene names in the pool's window tables is in scenes.csv: the roles cannot be "
                         f"found (pool e.g. {sorted(roles)[:3]}, scenes.csv e.g. {heo.scene_name.head(3).tolist()})")
    heo["split_declared"] = heo[c_split].astype(str) if c_split else ""
    heo["img_path"] = [str(ctx.p(p)) for p in heo[c_img]]
    heo["scale"] = pd.to_numeric(heo[c_scale], errors="coerce").fillna(4094.0) if c_scale else 4094.0
    heo["source"], heo["fp_src"] = "heo", ""
    extra = l1b_test_rows(ctx, set(heo.key))
    if extra:
        heo = pd.concat([heo, pd.DataFrame(extra)], ignore_index=True)
        log(f"{len(extra)} acquisitions of the L1B test added as scenes (role l1btest): "
            f"{', '.join(r['key'] for r in extra)}")
    role_of_key = dict(zip(heo.key, heo.role))
    heo["time"] = heo.key.map(key_time)
    heo["sat"] = heo.key.map(sat_of)
    fps, crs_, px = [], [], []
    for p, fsrc in zip(heo.img_path, heo.fp_src.fillna("")):
        try:
            fp, crs, T, shape, px2 = footprint(fsrc, nodata=NODATA) if fsrc else footprint(p)
            fps.append(fp)
            crs_.append(crs.to_string())
            px.append(abs(T.a))
        except Exception as e:
            log(f"{p}: footprint not read ({e})")
            fps.append(None)
            crs_.append("")
            px.append(np.nan)
    if not any(f is not None for f in fps):
        raise RuntimeError("no scene footprint could be read (see the lines above)")
    heo["crs"], heo["px_m"] = crs_, px
    G = gpd.GeoDataFrame(heo[["key", "role", "time"]].reset_index(drop=True), geometry=fps, crs=4326)
    G = G[G.geometry.notna()]
    to_gpkg(G.assign(time=G.time.astype(str)), out / "footprints.gpkg")
    E = load_effis(need(ctx.p(a.effis), "EFFIS"), a.year)
    to_gpkg(E, out / "effis.gpkg")
    j = gpd.sjoin(E[["fire_id", "fire_date", "area_ha", "geometry"]], G, predicate="intersects")
    if j.empty:
        log(f"no EFFIS fire touches an HEO footprint: EFFIS lon/lat bounds {np.round(E.total_bounds, 2).tolist()}, "
            f"footprints {np.round(G.total_bounds, 2).tolist()}")
    j["delay_days"] = (pd.to_datetime(j.time) - pd.to_datetime(j.fire_date)).dt.total_seconds() / 86400
    j["relation"] = np.where(j.delay_days < 0, "pre", np.where(j.delay_days <= a.max_delay, "post", "late"))
    M = pd.DataFrame(j.drop(columns=["geometry", "index_right"], errors="ignore"))
    M.to_csv(out / "matches.csv", index=False)
    use = set(a.use.split(","))
    post = M[M.relation == "post"]
    heo["n_post_fires"] = heo.key.map(post.groupby("key").fire_id.nunique()).fillna(0).astype(int)
    heo.drop(columns=[c for c in (c_img,) if c and c != "img_path"]).to_csv(out / "scenes.csv", index=False)
    by = heo.role.value_counts().to_dict()
    log(f"{len(heo)} HEO scenes: {by}; declared splits {heo.split_declared.value_counts().to_dict()}")
    fires_use = post[post.role.isin(use)].fire_id.nunique()
    fires_any = post.fire_id.nunique()
    log(f"{len(E)} EFFIS fires in {a.year}; {fires_any} with an HEO image 0-{a.max_delay} days after the fire, "
        f"{fires_use} of them on scenes the network was not trained on ({','.join(sorted(use))})")
    for k in FLATSAT:
        log(f"  flatsat scene {k}: {role_of_key.get(k, 'not in scenes.csv')}")
    try:
        import serco_compare as SC
        for name, ev in SC.EVENTS.items():
            log(f"  S4-08 fire {name}: post image {ev['post']} {role_of_key.get(ev['post'], 'not in scenes.csv')}, "
                f"pre image {ev['pre']} {role_of_key.get(ev['pre'], 'not in scenes.csv')}")
    except Exception:
        pass
    put_numbers(ctx, "Sc", {"Heo": len(heo), "Train": by.get("train", 0), "Search": by.get("search", 0),
                            "Val": by.get("val", 0), "Test": by.get("test", 0), "Unused": by.get("unused", 0),
                            "Indep": int(heo.role.isin(use).sum())})
    put_numbers(ctx, "Effis", {"FiresYear": len(E), "FiresImaged": fires_any, "FiresIndep": fires_use})


def scenes_table(ctx):
    S = read_csv(ctx.out / "scenes" / "scenes.csv", "scene table of the scenes stage")
    if S is None:
        raise RuntimeError("run the scenes stage first")
    S["time"] = pd.to_datetime(S.time)
    return S


# ---- maps ------------------------------------------------------------------------------------------------------------
def stage_maps(ctx):
    import rasterio
    import l1b_l1c_test as T
    a, out = ctx.a, ctx.d("maps")
    S = scenes_table(ctx)
    sel = S[S.role.isin(set(a.use.split(",")))]
    if a.quick:
        sel = sel[sel.n_post_fires > 0].head(2)
    net = None
    for i, r in enumerate(sel.itertuples(), 1):
        f, fb = out / f"{r.key}.tif", out / f"{r.key}_burn_mmu.tif"
        if f.exists() and fb.exists() and not a.force:
            continue
        net = net or T.load_network(ctx.root, a.model, a.settings)
        log(f"[{i}/{len(sel)}] {r.key} ({r.role})")
        if getattr(r, "source", "heo") == "l1b_test":            # an L1C product (zip) of the L1B test
            with tempfile.TemporaryDirectory(dir=ctx.out) as tmp:
                bc, xc = T.unpack(r.img_path, Path(tmp, "1C"))
                q = float(T.metadata(xc).get("quantification", 4094.0))
                dn, Tr, crs = T.l1c_stack(bc)
            m = net.classify(T.Lazy(dn, 1.0 / q))
        else:
            with rasterio.open(r.img_path) as d:
                dn = d.read(band_indexes(d.descriptions, d.count))
                Tr, crs = d.transform, d.crs
            m = net.classify(T.Lazy(dn, 1.0 / float(r.scale)))
        m[(dn == 0).all(0)] = NODATA
        del dn
        write_tif(f, m, Tr, crs, nodata=NODATA)
        b = mmu_filter(np.isin(m, BURN), abs(Tr.a * Tr.e), a.mmu).astype(np.uint8)
        b[m == NODATA] = NODATA
        write_tif(fb, b, Tr, crs, nodata=NODATA)


# ---- Table 5 ---------------------------------------------------------------------------------------------------------
def fire_on_scene(ctx, fire, key):
    """Scores of one EFFIS fire on the map of one scene, or None if the map does not cover it."""
    a = ctx.a
    f, fb = ctx.out / "maps" / f"{key}.tif", ctx.out / "maps" / f"{key}_burn_mmu.tif"
    if not f.exists():
        return None
    import rasterio
    with rasterio.open(f) as d:
        Tm, crs, shape = d.transform, d.crs, (d.height, d.width)
    geom = to_crs([fire.geometry], crs)[0]
    win = window_of(geom, Tm, shape, a.ratio_buffer + 50)
    if win is None:
        return None
    m, T, _ = read_window(f, win)
    b, _, _ = read_window(fb, win)
    px_ha = abs(T.a * T.e) / 1e4
    P = rasterize([geom], m.shape, T)
    if not P.any():
        return None
    Pb = rasterize([geom.buffer(a.ratio_buffer)], m.shape, T)
    seen = P & (m != NODATA) & ~np.isin(m, UNSEEN)
    burn = b == 1
    inside = (burn & P).sum() * px_ha
    return dict(key=key, seen_share=float(seen.sum() / P.sum()), nodata_share=float((P & (m == NODATA)).sum() / P.sum()),
                effis_px_ha=float(P.sum() * px_ha),
                inside_ha=float(inside), near_ha=float((burn & Pb).sum() * px_ha),
                inside_pixel_map_ha=float((np.isin(m, BURN) & P).sum() * px_ha),
                fresh_share=float((m[burn & Pb] == 1).mean()) if (burn & Pb).any() else np.nan,
                cloud_share=float((P & np.isin(m, UNSEEN)).sum() / P.sum()))


def size_class(ha):
    for lo, hi, lab in SIZE_CLASSES:
        if lo <= ha < hi:
            return lab
    return "$<$5"


def stage_effis(ctx):
    import geopandas as gpd
    a, out = ctx.a, ctx.d("effis")
    S = scenes_table(ctx)
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg")
    E["fire_id"] = E.fire_id.astype(str)
    E["fire_date"] = pd.to_datetime(E.fire_date)
    M = pd.read_csv(ctx.out / "scenes" / "matches.csv", dtype={"fire_id": str})
    use = set(a.use.split(","))
    post = M[(M.relation == "post") & M.role.isin(use)].sort_values(["fire_id", "delay_days"])
    rows = []
    for fid, g in post.groupby("fire_id", sort=False):
        fire = E[E.fire_id == fid].iloc[0]
        rec = dict(fire_id=fid, fire_date=fire.fire_date, area_ha=float(fire.area_ha), province=fire.province,
                   commune=fire.commune, lc_main=fire.get("lc_main", ""), images=len(g), covered=False, observed=False)
        for r in g.itertuples():
            s = fire_on_scene(ctx, fire, r.key)
            if s is None or s["nodata_share"] > 0.5:          # the fire is outside the image's data
                continue
            rec["covered"] = True
            if s["seen_share"] >= a.min_seen:
                rec.update(s, delay_days=r.delay_days, role=r.role, observed=True)
                break
            rec.setdefault("best_seen_share", s["seen_share"])
        rows.append(rec)
    F = pd.DataFrame(rows)
    if len(F):
        log(f"{int((~F.covered).sum())} fires matched only the edge of an image (no data on them): left out")
        F = F[F.covered].reset_index(drop=True)
    if not len(F):
        log("no EFFIS fire on the maps: run the scenes and maps stages")
        return
    F["size_class"] = F.area_ha.map(size_class)
    F["detected"] = F.observed & (F.get("inside_ha", 0) >= a.detect_ha)
    F["area_ratio"] = F.get("near_ha", np.nan) / F.area_ha
    pts = E.set_index("fire_id").loc[F.fire_id].geometry.representative_point()
    F["lon"], F["lat"] = pts.x.values, pts.y.values
    F["region"] = regions_of(ctx, list(pts.values))
    F.to_csv(out / "fires.csv", index=False)
    O = F[F.observed]
    rows = []
    for lo, hi, lab in SIZE_CLASSES:
        g = O[(O.area_ha >= lo) & (O.area_ha < hi)]
        rows.append(f"{lab} & {len(g)} & {num(100 * g.detected.mean(), 0) if len(g) else '--'} & "
                    f"{num(g.area_ratio.median()) if len(g) else '--'} \\\\")
    g = O[O.area_ha >= 5]
    rows += ["\\midrule", f"All & {len(g)} & {num(100 * g.detected.mean(), 0)} & {num(g.area_ratio.median())} \\\\"]
    write_rows(ctx.table("tab_effis.tex"), rows)
    det = {lab: O[O.size_class == lab].detected.mean() for _, _, lab in SIZE_CLASSES}
    put_numbers(ctx, "Effis", {"Covered": int(len(F)), "Observed": int(len(g)), "Cloudy": int((~F.observed).sum()),
                               "Small": int((O.area_ha < 5).sum()), "DetAll": num(100 * g.detected.mean(), 0),
                               "DetSmall": num(100 * det["5--10"], 0), "DetLarge": num(100 * det["$>$100"], 0),
                               "Ratio": num(g.area_ratio.median()),
                               "Delay": f"{O.delay_days.median():.0f}" if len(O) else "--"})
    log(f"Table 5: {len(g)} fires >= 5 ha observed after the fire, {100 * g.detected.mean():.0f}% detected; "
        f"{int((~F.observed).sum())} covered but not observed (cloud), {int((O.area_ha < 5).sum())} under 5 ha")
    if len(O):
        log("fires >= 5 ha observed, by the role of their scene: " +
            str(O[O.area_ha >= 5].role.value_counts().to_dict()))
    try:
        outside(ctx, S, E, out)
    except Exception as e:
        log(f"burns outside the perimeters not done ({e})")
    table1(ctx, F, O, out)


def outside(ctx, S, E, out):
    """Burns >= MMU further than --near m from every 2026 perimeter, per scene of --use."""
    import rasterio
    from rasterio.warp import transform as warp_xy
    from scipy import ndimage
    a = ctx.a
    qd = ctx.d("effis/outside")
    recs, area_seen = [], 0.0
    for r in S[S.role.isin(set(a.use.split(",")))].itertuples():
        fb, f = ctx.out / "maps" / f"{r.key}_burn_mmu.tif", ctx.out / "maps" / f"{r.key}.tif"
        if not fb.exists():
            continue
        with rasterio.open(fb) as d:
            b, Tm, crs = d.read(1), d.transform, d.crs
        with rasterio.open(f) as d:
            m = d.read(1)
        px_ha = abs(Tm.a * Tm.e) / 1e4
        seen = (m != NODATA) & ~np.isin(m, UNSEEN)
        area_seen += seen.sum() * px_ha / 100
        fires = E[E.fire_date <= r.time]
        near = rasterize([g.buffer(a.near) for g in to_crs(fires.geometry, crs)], b.shape, Tm) if len(fires) \
            else np.zeros(b.shape, bool)
        lab, n = ndimage.label(b == 1, structure=np.ones((3, 3), bool))
        if not n:
            continue
        idx = np.arange(1, n + 1)
        ones = (lab > 0).astype(np.uint8)
        size = ndimage.sum(ones, lab, idx) * px_ha
        touch = ndimage.maximum(near.astype(np.uint8), lab, idx) > 0
        com = ndimage.center_of_mass(ones, lab, idx)
        fresh = ndimage.mean((m == 1).astype(np.float32), lab, idx)
        for k in np.nonzero(~touch)[0]:
            rr, cc = com[k]
            x, y = Tm * (cc + 0.5, rr + 0.5)
            lon, lat = warp_xy(crs, "EPSG:4326", [x], [y])
            pid = f"{r.key}_{k + 1}"
            recs.append(dict(patch_id=pid, key=r.key, area_ha=float(size[k]), fresh_share=float(fresh[k]),
                             lon=lon[0], lat=lat[0], row=int(rr), col=int(cc), verdict=""))
        log(f"{r.key}: {int((~touch).sum())} burns >= {a.mmu:g} ha further than {a.near:g} m from a 2026 perimeter")
    P = pd.DataFrame(recs)
    P.to_csv(out / "outside_patches.csv", index=False)
    put_numbers(ctx, "Out", {"Patches": len(P), "Area": f"{P.area_ha.sum():.0f}" if len(P) else "0",
                             "MedianHa": f"{P.area_ha.median():.1f}" if len(P) else "--",
                             "SeenKmsq": f"{100 * area_seen:.0f}"})
    if len(P):
        quicklooks(ctx, S, P, qd)
        log(f"{len(P)} burns outside the EFFIS perimeters: effis/outside_patches.csv (quick looks in effis/outside/); "
            "the stages s2 and screen check them against the Sentinel-2 dNBR")


class scene_rgb:
    """window -> (3, h, w) reflectance (NIR, red, green) of a scene: an HEO image, or the L1C zip of an acquisition
    of the L1B test, unpacked once."""

    def __init__(self, ctx, r):
        self.ctx, self.r, self.tmp, self.d = ctx, r, None, None

    def __enter__(self):
        import rasterio
        r = self.r
        if getattr(r, "source", "heo") == "l1b_test":
            import l1b_l1c_test as T
            self.tmp = tempfile.TemporaryDirectory(dir=self.ctx.out)
            bc, xc = T.unpack(r.img_path, Path(self.tmp.name, "1C"))
            q = float(T.metadata(xc).get("quantification", 4094.0))
            dn, _, _ = T.l1c_stack(bc)
            sub = dn[[6, 2, 1]]
            return lambda w: (sub[:, int(w.row_off):int(w.row_off) + int(w.height),
                                  int(w.col_off):int(w.col_off) + int(w.width)].astype(np.float32) / q)
        self.d = rasterio.open(r.img_path)
        idx = band_indexes(self.d.descriptions, self.d.count)
        return lambda w: self.d.read([idx[6], idx[2], idx[1]], window=w).astype(np.float32) / float(r.scale)

    def __exit__(self, *exc):
        if self.d is not None:
            self.d.close()
        if self.tmp is not None:
            self.tmp.cleanup()
        return False


def quicklooks(ctx, S, P, qd, half=120):
    import rasterio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rasterio.windows import Window
    imgs = S.drop_duplicates("key").set_index("key")
    for key, G in P.groupby("key", sort=False):
        todo = [p for p in G.itertuples() if not (qd / f"{p.patch_id}.png").exists()]
        if not todo:
            continue
        try:
            with scene_rgb(ctx, imgs.loc[key]) as read, \
                    rasterio.open(ctx.out / "maps" / f"{key}_burn_mmu.tif") as dm:
                for p in todo:
                    w = Window(max(p.col - half, 0), max(p.row - half, 0), 2 * half, 2 * half)
                    x, b = read(w), dm.read(1, window=w)
                    v = x[:, x.sum(0) > 0]
                    lo, hi = (np.percentile(v, [2, 98], axis=1) if v.size else (np.zeros(3), np.ones(3)))
                    rgb = np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1).transpose(1, 2, 0)
                    fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
                    ax[0].imshow(rgb)
                    ax[1].imshow(rgb)
                    ax[1].contour(b == 1, levels=[0.5], colors="yellow", linewidths=0.8)
                    for q in ax:
                        q.set_xticks([])
                        q.set_yticks([])
                    fig.suptitle(f"{p.patch_id}: {p.area_ha:.1f} ha, fresh share {p.fresh_share:.0%} (NIR-red-green)",
                                 fontsize=9)
                    fig.tight_layout()
                    fig.savefig(qd / f"{p.patch_id}.png", dpi=110)
                    plt.close(fig)
        except Exception as e:
            log(f"quick looks of {key} not made ({e})")


def table1(ctx, F, O, out):
    """Fires observed after the fire, by region, and the full list (supplement)."""
    O = O.copy()
    O["region"] = O.region.where(O.region != "", O.province)
    g = O.groupby("region").agg(fires=("fire_id", "count"), ha=("area_ha", "sum"), images=("key", "nunique"),
                                first=("fire_date", "min"), last=("fire_date", "max")).sort_values("ha", ascending=False)
    g.to_csv(out / "fires_by_region.csv")
    rows = [f"{tex(r)} & {v.fires} & {v.ha:.0f} & {v.images} & {short_date(v['first'])}--{short_date(v['last'])} \\\\"
            for r, v in g.iterrows()]
    rows += ["\\midrule", f"All & {int(g.fires.sum())} & {g.ha.sum():.0f} & {O.key.nunique()} & "
                          f"{short_date(O.fire_date.min())}--{short_date(O.fire_date.max())} \\\\"]
    write_rows(ctx.table("tab_fires_region.tex"), rows)
    rows = []
    for r in O.sort_values("fire_date").itertuples():
        rows.append(f"{tex(r.commune)} ({tex(r.province)}) & {tex(r.region)} & {short_date(r.fire_date)} & "
                    f"{r.area_ha:.0f} & {tex(r.key)} & {r.delay_days:.0f} & {tex(r.lc_main) if isinstance(r.lc_main, str) else ''} & "
                    f"{'yes' if r.detected else 'no'} \\\\")
    write_rows(ctx.table("tab_fires_list.tex"), rows)
    put_numbers(ctx, "Effis", {"Regions": int(len(g)), "HaObserved": f"{O.area_ha.sum():.0f}"})


def patch_labels(ctx, key):
    """(labels, transform, CRS) of the burn patches of a scene's MMU map, numbered as in effis/outside_patches.csv."""
    import rasterio
    from scipy import ndimage
    with rasterio.open(ctx.out / "maps" / f"{key}_burn_mmu.tif") as d:
        b, Tm, crs = d.read(1), d.transform, d.crs
    lab, _ = ndimage.label(b == 1, structure=np.ones((3, 3), bool))
    return lab, Tm, crs


STAGES = {"scenes": stage_scenes, "maps": stage_maps, "effis": stage_effis}
