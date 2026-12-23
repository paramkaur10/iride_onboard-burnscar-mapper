"""Stage s2 (internet, about an hour): the Sentinel-2 dNBR baseline map of every reference tile and observed fire.

Sentinel-2 L2A comes from the Earth Search catalogue of Element 84 (AWS open data: no account; only the pixels of the
area are read). For each area (a reference tile with 200 m around it; an observed EFFIS fire with 1 km around it; a
burn of our maps outside EFFIS with 500 m around it):
  post  the image with >= 80% clear pixels in the area closest to the HEO image, within 15 days of it, after the fire
  pre   the latest image with >= 80% clear pixels before the fire (before the HEO image minus 30 days where there is
        no fire), within 120 days, on the same Sentinel-2 tile as the post image
  dNBR = NBR(pre) - NBR(post), NBR = (B8A - B12) / (B8A + B12), 20 m; clear = SCL 2, 4, 5, 6, 7 in both images
  burnt = dNBR >= --dnbr (Key and Benson 2006: 0.1, low severity and above), then patches >= MMU
Writes s2/<area>_dnbr.tif (float32, NaN not clear), s2/<area>_burnt.tif (1 burnt, 0 unburnt, 255 not clear),
s2/<area>_post.tif (post-fire reflectance B12, B8A, red; NaN not clear), s2/areas.csv (the images used), and for the
tiles quick looks of both images (B12, B8A, red) in
sample/analysts/s2/. These are an optional aid to the analysts: if they use them, say so in the methods, since
the reference then shares data with the dNBR map.

Needs: pip install pystac-client (rasterio reads the COGs over https).
"""
import numpy as np
import pandas as pd

from common import log, mmu_filter, put_numbers, read_csv, write_tif

STAC = "https://earth-search.aws.element84.com/v1"
CLEAR = (2, 4, 5, 6, 7)          # SCL classes taken as clear ground; snow (11) is not: it fakes a drop in NBR
# ESA WorldCover 10 m 2021 v200 (Zanaga et al. 2022, doi:10.5281/zenodo.7254221): 3 x 3 degree COG tiles on AWS open data,
# no account; {tile} is the lower-left corner, e.g. N39E015
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
WC_GROUPS = {10: "forest", 20: "shrub", 30: "other natural", 40: "agriculture", 50: "artificial", 60: "other natural",
             70: "other natural", 80: "water", 90: "other natural", 95: "forest", 100: "other natural"}
# NASA FIRMS area API (free MAP_KEY): VIIRS 375 m active fires, standard processing where done, else near real time
FIRMS = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{area}/{n}/{day:%Y-%m-%d}"
FIRMS_AVAIL = "https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{key}/all"
FIRMS_DAYS = 5      # days per request: FIRMS answers "Invalid day range. Expects [1..5]" (its web page still says 10)
VIIRS_SOURCES = ("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP", "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT",
                 "VIIRS_NOAA21_NRT")
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MULTIRANGE="YES",
                GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")


def areas(ctx):
    """[(area id, bounds, crs, HEO time, fire date or NaT, for analysts)] of the tiles and the observed fires."""
    import geopandas as gpd
    out = []
    D = read_csv(ctx.out / "sample" / "design.csv")
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg") if (ctx.out / "scenes" / "effis.gpkg").exists() else None
    if E is not None:
        E["fire_id"] = E.fire_id.astype(str)
        E["fire_date"] = pd.to_datetime(E.fire_date)
    if D is not None:
        for r in D.itertuples():
            b = (r.x0 - 200, r.y0 - r.n * r.px - 200, r.x0 + r.n * r.px + 200, r.y0 + 200)
            fd = pd.NaT
            if E is not None:
                from shapely.geometry import box
                g = gpd.GeoSeries([box(*b).buffer(1000)], crs=r.crs).to_crs(4326).iloc[0]
                hit = E[E.intersects(g) & (E.fire_date <= pd.Timestamp(r.time))]
                fd = hit.fire_date.min() if len(hit) else pd.NaT
            out.append((r.tile_id, b, r.crs, pd.Timestamp(r.time), fd, True))
    Fd = read_csv(ctx.out / "sample" / "fires_design.csv")
    if Fd is not None and E is not None:
        for r in Fd.itertuples():
            b = (r.x0, r.y0 - r.h * r.px, r.x0 + r.w * r.px, r.y0)
            from common import key_time
            fd = E[E.fire_id == str(r.effis)].fire_date.min()
            out.append((r.tile_id, b, r.crs, key_time(r.post), fd, True))
    F = read_csv(ctx.out / "effis" / "fires.csv")
    S = read_csv(ctx.out / "scenes" / "scenes.csv")
    tk = S.drop_duplicates("key").set_index("key").time if S is not None else pd.Series(dtype=object)
    if F is not None and E is not None:
        F = F[F.observed.astype(bool)]
        for r in F.itertuples():
            g = E[E.fire_id == str(r.fire_id)].to_crs(3035).iloc[0].geometry.buffer(1000)
            t = pd.Timestamp(tk.get(r.key, pd.NaT))
            out.append((f"effis_{r.fire_id}", g.bounds, "EPSG:3035", t, pd.Timestamp(r.fire_date), False))
    P = read_csv(ctx.out / "effis" / "outside_patches.csv")
    if P is not None and len(P):                     # burns outside the EFFIS perimeters, for the screen stage
        from scipy import ndimage
        from effis import patch_labels
        for key, G in P.groupby("key", sort=False):
            t = pd.Timestamp(tk.get(key, pd.NaT))
            try:
                lab, Tm, crs = patch_labels(ctx, key)
            except Exception as e:
                log(f"outside patches of {key} left out ({e})")
                continue
            objs = ndimage.find_objects(lab)
            for r in G.itertuples():
                k = int(str(r.patch_id).rsplit("_", 1)[1])
                if k > len(objs) or objs[k - 1] is None:
                    continue
                sr, sc = objs[k - 1]
                (x0, y0), (x1, y1) = Tm * (sc.start, sr.start), Tm * (sc.stop, sr.stop)
                b = (min(x0, x1) - 500, min(y0, y1) - 500, max(x0, x1) + 500, max(y0, y1) + 500)  # context for Fig. 4
                # burn date unknown: the pre-fire image is taken 60-90 days before the HEO image
                out.append((f"outside_{r.patch_id}", b, crs, t, t - pd.Timedelta(days=60), False))
    return out


def scaling(item, asset):
    """(scale, offset) of a band, from raster:bands or from the processing baseline."""
    a = item.assets[asset]
    rb = (a.extra_fields or {}).get("raster:bands")
    if rb and "scale" in rb[0]:
        return float(rb[0].get("scale", 1e-4)), float(rb[0].get("offset", 0.0))
    pb = str(item.properties.get("s2:processing_baseline", "00.00"))
    applied = item.properties.get("earthsearch:boa_offset_applied", False)
    return 1e-4, (-0.1 if pb >= "04.00" and not applied else 0.0)


def read_band(item, asset, bounds_4326, grid=None):
    """The band over the area: (array, transform, crs) on its own grid, or on grid (transform, shape, crs). Only the
    blocks of the area are read."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    href = item.assets[asset].href
    with rasterio.open(href) as d:
        if grid is None:
            b = transform_bounds("EPSG:4326", d.crs, *bounds_4326, densify_pts=21)
            w = from_bounds(*b, transform=d.transform).round_offsets().round_lengths()
            a = d.read(1, window=w, boundless=True, fill_value=0)
            return a, d.window_transform(w), d.crs
        T, shape, crs = grid
        with WarpedVRT(d, crs=crs, transform=T, width=shape[1], height=shape[0],
                       resampling=Resampling.nearest) as v:
            return v.read(1), T, crs


def items_of(search):
    return list(search.items()) if hasattr(search, "items") else list(search.get_items())


def clear_share(item, bounds):
    try:
        scl, _, _ = read_band(item, "scl", bounds)
    except Exception as e:
        log(f"    {item.id}: SCL not read ({e})")
        return 0.0, None
    return float(np.isin(scl, CLEAR).mean()), scl


def one_area(ctx, client, aid, bounds, crs, t_heo, fire, aid_out):
    import rasterio
    from rasterio.warp import transform_bounds
    if pd.isna(t_heo):
        return dict(area=aid, status="no date of the HEO image")
    b4326 = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    t_post_lo = max(t_heo - pd.Timedelta(days=15), (fire + pd.Timedelta(days=1)) if pd.notna(fire) else t_heo - pd.Timedelta(days=15))
    pre_end = (fire - pd.Timedelta(days=1)) if pd.notna(fire) else t_heo - pd.Timedelta(days=30)
    start, end = pre_end - pd.Timedelta(days=120), t_heo + pd.Timedelta(days=15)
    search = client.search(collections=["sentinel-2-l2a"], bbox=b4326,
                           datetime=f"{start:%Y-%m-%dT00:00:00Z}/{end:%Y-%m-%dT23:59:59Z}",
                           query={"eo:cloud_cover": {"lt": 90}}, max_items=200)
    items = sorted(items_of(search), key=lambda it: it.datetime)
    when = lambda it: pd.Timestamp(it.datetime).tz_convert(None)  # noqa: E731
    posts = sorted([it for it in items if t_post_lo <= when(it) <= t_heo + pd.Timedelta(days=15)],
                   key=lambda it: abs(when(it) - t_heo))
    post = next(((it, s) for it in posts for s in [clear_share(it, b4326)] if s[0] >= 0.8), None)
    if post is None:
        return dict(area=aid, status="no clear post-fire image")
    post, (cs_post, _) = post
    tile = post.properties.get("s2:mgrs_tile") or post.properties.get("grid:code")
    pre_lo = pre_end - pd.Timedelta(days=getattr(ctx.a, "s2_pre_days", 30))
    pres = [it for it in items if pre_lo <= when(it) <= pre_end and (it.properties.get("s2:mgrs_tile") or
                                                                     it.properties.get("grid:code")) == tile][::-1]
    pre = next(((it, s) for it in pres for s in [clear_share(it, b4326)] if s[0] >= 0.8), None)
    if pre is None:
        return dict(area=aid, status="no clear pre-fire image", post=post.id)
    pre, (cs_pre, _) = pre
    with rasterio.Env(**GDAL_ENV):
        b12p, T, c = read_band(post, "swir22", b4326)
        grid = (T, b12p.shape, c)
        b8p = read_band(post, "nir08", b4326, grid)[0]
        sclp = read_band(post, "scl", b4326, grid)[0]
        b12q, b8q, sclq = (read_band(pre, k, b4326, grid)[0] for k in ("swir22", "nir08", "scl"))
    def nbr(b8, b12, item):
        s8, o8 = scaling(item, "nir08")
        s12, o12 = scaling(item, "swir22")
        r8, r12 = b8 * s8 + o8, b12 * s12 + o12
        with np.errstate(divide="ignore", invalid="ignore"):
            return (r8 - r12) / (r8 + r12)
    ok = np.isin(sclp, CLEAR) & np.isin(sclq, CLEAR) & (b12p > 0) & (b12q > 0)
    d = np.where(ok, nbr(b8q, b12q, pre) - nbr(b8p, b12p.astype(np.float32), post), np.nan).astype(np.float32)
    burnt = mmu_filter(np.nan_to_num(d, nan=-9) >= ctx.a.dnbr, abs(T.a * T.e), ctx.a.mmu).astype(np.uint8)
    burnt[~ok] = 255
    write_tif(aid_out / f"{aid}_dnbr.tif", d, T, c, nodata=np.nan)
    write_tif(aid_out / f"{aid}_burnt.tif", burnt, T, c, nodata=255)
    # post-fire reflectance (B12, B8A, red): char is dark, a harvested field is bright (stage screen)
    with rasterio.Env(**GDAL_ENV):
        redp = read_band(post, "red", b4326, grid)[0]
    refl = []
    for x, k in ((b12p, "swir22"), (b8p, "nir08"), (redp, "red")):
        sc_, of_ = scaling(post, k)
        refl.append(x.astype(np.float32) * sc_ + of_)
    refl = np.stack(refl).astype(np.float32)
    refl[:, ~(np.isin(sclp, CLEAR) & (b12p > 0))] = np.nan
    write_tif(aid_out / f"{aid}_post.tif", refl, T, c, nodata=np.nan)
    return dict(area=aid, status="ok", pre=pre.id, pre_date=when(pre), post=post.id, post_date=when(post),
                clear_pre=cs_pre, clear_post=cs_post, burnt_ha=float((burnt == 1).sum() * abs(T.a * T.e) / 1e4),
                heo_date=t_heo, fire_date=fire)


def quicklooks(ctx, rec, bounds_4326, dst):
    """False colour (B12, B8A, red) of the pre and post images of a tile, for the analysts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from pystac_client import Client
    cl = Client.open(STAC)
    for tag in ("pre", "post"):
        it = items_of(cl.search(ids=[rec[tag]], collections=["sentinel-2-l2a"]))[0]
        with rasterio.Env(**GDAL_ENV):
            b12, T, c = read_band(it, "swir22", bounds_4326)
            g = (T, b12.shape, c)
            x = np.stack([b12, read_band(it, "nir08", bounds_4326, g)[0], read_band(it, "red", bounds_4326, g)[0]])
        x = x.astype(np.float32)
        lo, hi = np.percentile(x[:, (x > 0).all(0)], [1, 99], axis=1) if (x > 0).all(0).any() else (np.zeros(3), np.ones(3))
        rgb = np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1).transpose(1, 2, 0)
        plt.imsave(dst / f"{rec['area']}_s2_{tag}_{pd.Timestamp(rec[tag + '_date']):%Y%m%d}.png", rgb)


def run(ctx):
    try:
        from pystac_client import Client
    except ImportError:
        log("pystac-client is needed: pip install pystac-client")
        return
    import rasterio
    from rasterio.warp import transform_bounds
    out = ctx.d("s2")
    A = areas(ctx)
    if ctx.a.quick:
        A = A[:3]
    old = read_csv(out / "areas.csv")
    done = set(old[old.status == "ok"].area) if old is not None and not ctx.a.force else set()
    # the burns outside EFFIS also need the post-fire reflectance (since 5 Dec): redo those that lack it
    done = {x for x in done if not str(x).startswith("outside_") or (out / f"{x}_post.tif").exists()}
    recs = [] if old is None or ctx.a.force else old.to_dict("records")
    client = Client.open(STAC)
    qd = ctx.d("sample/analysts/s2")
    for i, (aid, b, crs, t, fire, for_analysts) in enumerate(A, 1):
        if aid in done:
            continue
        log(f"[{i}/{len(A)}] {aid}")
        try:
            with rasterio.Env(**GDAL_ENV):
                rec = one_area(ctx, client, aid, b, crs, t, fire, out)
        except Exception as e:
            rec = dict(area=aid, status=f"failed: {str(e)[:120]}")
        log(f"  {rec['status']}" + (f": pre {rec['pre_date']:%d %b}, post {rec['post_date']:%d %b}, "
                                    f"{rec['burnt_ha']:.1f} ha burnt" if rec["status"] == "ok" else ""))
        if rec["status"] == "ok" and for_analysts:
            try:
                quicklooks(ctx, rec, transform_bounds(crs, "EPSG:4326", *b, densify_pts=21), qd)
            except Exception as e:
                log(f"  quick looks not made ({e})")
        recs = [r for r in recs if r.get("area") != aid] + [rec]
        pd.DataFrame(recs).to_csv(out / "areas.csv", index=False)
    R = pd.DataFrame(recs)
    if len(R):
        ok = R[R.status == "ok"]
        log(f"dNBR maps: {len(ok)} of {len(R)} areas; the others: {R[R.status != 'ok'].status.value_counts().to_dict()}")
        put_numbers(ctx, "Stwo", {"Areas": len(ok), "Missing": int(len(R) - len(ok)),
                                  "PostDays": f"{(pd.to_datetime(ok.post_date) - pd.to_datetime(ok.heo_date)).dt.days.abs().median():.0f}"
                                  if len(ok) else "--"})


def viirs(ctx):
    """Stage viirs (internet, a few minutes): VIIRS 375 m active-fire detections from NASA FIRMS (Suomi NPP, NOAA-20,
    NOAA-21; standard processing where done, otherwise near real time) over the scenes of Tables 4-5, from 100 days
    before the first HEO image to the last. Thermal evidence, independent of the optical maps: the screen stage matches
    them to the burns outside EFFIS and, to show how many fires VIIRS catches at all, to the EFFIS fires of Table 5.
    Needs a free FIRMS MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key/) in FIRMS_MAP_KEY or --firms-key.
    Writes viirs/detections.csv; the downloaded pieces stay in viirs/ and are not fetched again."""
    import os
    import urllib.error
    import urllib.request
    import geopandas as gpd
    from effis import scenes_table
    key = getattr(ctx.a, "firms_key", "") or os.environ.get("FIRMS_MAP_KEY", "")
    if not key:
        log("no FIRMS MAP_KEY: get one free at https://firms.modaps.eosdis.nasa.gov/api/map_key/, then "
            "export FIRMS_MAP_KEY=<key> and run the stage again (stage skipped)")
        return
    S = scenes_table(ctx)
    S = S[S.role.isin(set(ctx.a.use.split(",")))]
    G = gpd.read_file(ctx.out / "scenes" / "footprints.gpkg")
    G = G[G.key.isin(set(S.key))]
    if not len(G):
        log("no footprints of the scenes of Tables 4-5 (scenes stage): stage skipped")
        return
    w, s_, e, n = G.to_crs(4326).total_bounds
    area = f"{w - 0.05:.3f},{s_ - 0.05:.3f},{e + 0.05:.3f},{n + 0.05:.3f}"
    t0 = pd.Timestamp(S.time.min()).normalize().tz_localize(None) - pd.Timedelta(days=100)
    t1 = pd.Timestamp(S.time.max()).normalize().tz_localize(None) + pd.Timedelta(days=1)
    out = ctx.d("viirs")
    log(f"FIRMS area {area}, {t0:%d %b} to {t1:%d %b %Y}")

    def get(url, timeout=90):
        """(HTTP status, text) of a GET; the text of an HTTP error too, since FIRMS says there what is wrong."""
        req = urllib.request.Request(url, headers={"User-Agent": "paper_fill (FIRMS area API)"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as ex:
            try:
                return ex.code, ex.read().decode("utf-8", "replace")
            except Exception:
                return ex.code, ""
        except Exception as ex:
            return 0, f"{type(ex).__name__}: {ex}"

    # which dates each source has: standard processing lags months, near real time is dropped once it is replaced
    avail = {}
    st, txt = get(FIRMS_AVAIL.format(key=key))
    if st == 200 and "," in txt:
        try:
            import io
            D0 = pd.read_csv(io.StringIO(txt))
            low = [c.lower() for c in D0.columns]
            cmin = D0.columns[next(i for i, c in enumerate(low) if "min" in c)]
            cmax = D0.columns[next(i for i, c in enumerate(low) if "max" in c)]
            avail = {str(r[D0.columns[0]]).strip(): (pd.Timestamp(r[cmin]), pd.Timestamp(r[cmax]))
                     for _, r in D0.iterrows()}
            log("FIRMS has: " + ", ".join(f"{k} {a:%d %b %Y} to {b:%d %b %Y}" for k, (a, b) in avail.items()
                                          if k in VIIRS_SOURCES))
        except Exception as ex:
            log(f"FIRMS data availability not understood ({ex}): {txt.strip()[:200]}")
    else:
        log(f"FIRMS data availability: HTTP {st}: {txt.strip()[:300]}")
    # without the dates, standard processing is read from the start and near real time from the end, where each
    # has data; a source stops after 3 refusals in a row, and everything stops if 3 sources are refused at once alike
    frames, first, stop = [], {}, False
    for src in VIIRS_SOURCES:
        if stop or (avail and src not in avail):
            continue
        a, b = avail.get(src, (t0, t1))
        lo, hi = max(t0, a.normalize()), min(t1, b.normalize())
        sp = avail.get(src.replace("_NRT", "_SP")) if src.endswith("_NRT") else None
        if sp is not None:                 # near real time only after the standard processing of the same satellite
            lo = max(lo, sp[1].normalize() + pd.Timedelta(days=1))
        chunks, day = [], lo
        while day <= hi:
            nd = int(min(FIRMS_DAYS, (hi - day).days + 1))
            chunks.append((day, nd))
            day += pd.Timedelta(days=nd)
        if src.endswith("_NRT"):
            chunks = chunks[::-1]
        fails, got = 0, False
        for day, nd in chunks:
            f = out / f"{src}_{day:%Y%m%d}_{nd}.csv"
            if (ctx.a.force or not f.exists()) and fails < 3:
                st, txt = get(FIRMS.format(key=key, src=src, area=area, n=nd, day=day))
                if st == 200 and txt.startswith("latitude"):
                    f.write_text(txt)
                    fails, got = 0, True
                else:
                    log(f"  {src} from {day:%d %b}: HTTP {st}: {txt.strip()[:200]}")
                    fails += 1
                    if not got and src not in first:
                        first[src] = txt.strip()[:200]
            if f.exists():
                got = True
                D = pd.read_csv(f)
                if len(D):
                    frames.append(D.assign(source=src))
        if len(first) >= 3 and len(set(first.values())) == 1:
            log("  FIRMS refuses every source the same way: stopped (the message above says why)")
            stop = True
    if not frames:
        log("no VIIRS detection downloaded")
        return
    A = pd.concat(frames, ignore_index=True)
    A["k"] = (A.satellite.astype(str) + A.acq_date.astype(str) + A.acq_time.astype(str).str.zfill(4) +
              A.latitude.round(3).astype(str) + A.longitude.round(3).astype(str))
    A = (A.assign(sp=A.source.str.endswith("_SP")).sort_values("sp", ascending=False)
          .drop_duplicates("k").drop(columns=["k", "sp"]))
    A.to_csv(out / "detections.csv", index=False)
    log(f"{len(A)} VIIRS detections, {A.acq_date.min()} to {A.acq_date.max()}, over {area}: "
        f"{A.source.value_counts().to_dict()} (viirs/detections.csv)")


def viirs_points(ctx):
    """VIIRS detections of nominal and high confidence (not static land sources, where the product says so), with
    their UTC time; None without the viirs stage."""
    V = read_csv(ctx.out / "viirs" / "detections.csv")
    if V is None or not len(V):
        return None
    if "confidence" in V:
        V = V[V.confidence.astype(str).str.lower().str[0].ne("l")]
    if "type" in V:
        V = V[V.type.isna() | (V.type == 0)]
    hm = V.acq_time.astype(int)
    V = V.assign(t=pd.to_datetime(V.acq_date) + pd.to_timedelta(hm // 100, unit="h") + pd.to_timedelta(hm % 100, unit="m"))
    return V.reset_index(drop=True)


def viirs_near(ctx, V, vxy, key, crs, mask, Tw, t):
    """Active fires within --viirs-buffer of a patch (its pixels), from --viirs-days before the image to the image."""
    from rasterio.warp import transform
    from scipy.spatial import cKDTree
    if key not in vxy:
        xs, ys = transform("EPSG:4326", crs, V.longitude.tolist(), V.latitude.tolist())
        vxy[key] = (np.asarray(xs), np.asarray(ys))
    if t is None or pd.isna(t):
        return {}
    xs, ys = vxy[key]
    rr, cc = np.nonzero(mask)
    px, py = Tw.c + (cc + 0.5) * Tw.a, Tw.f + (rr + 0.5) * Tw.e
    b = ctx.a.viirs_buffer
    tt = V.t.values
    sel = ((xs >= px.min() - b) & (xs <= px.max() + b) & (ys >= py.min() - b) & (ys <= py.max() + b) &
           (tt >= np.datetime64(pd.Timestamp(t) - pd.Timedelta(days=ctx.a.viirs_days))) &
           (tt <= np.datetime64(pd.Timestamp(t) + pd.Timedelta(hours=12))))
    if not sel.any():
        return dict(viirs_n=0, viirs_first="")
    d, _ = cKDTree(np.c_[px, py]).query(np.c_[xs[sel], ys[sel]])
    hit = d <= b
    return dict(viirs_n=int(hit.sum()),
                viirs_first=f"{pd.Timestamp(tt[sel][hit].min()):%Y-%m-%d}" if hit.any() else "")


def fires_check(ctx, V):
    """Each Table 5 fire (observed, >= 5 ha) against the Sentinel-2 dNBR map at the time of the HEO image (burn
    inside the perimeter, with the --detect-ha rule of the network) and against VIIRS active fires (within
    --viirs-buffer of the perimeter, from 2 days before the EFFIS date to the image). Says why the network misses
    what it misses, how the dNBR baseline does on the same fires, and how many fires VIIRS catches. Writes
    effis/fires_checked.csv; returns numbers."""
    import geopandas as gpd
    import rasterio
    from common import rasterize, to_crs
    F = read_csv(ctx.out / "effis" / "fires.csv")
    if F is None or not len(F):
        return {}
    true = lambda x: x.astype(str).str.lower().eq("true")  # noqa: E731
    F = F[true(F.observed) & (F.area_ha >= 5)].copy()
    if not len(F):
        return {}
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg")
    E["fire_id"] = E.fire_id.astype(str)
    E = E.drop_duplicates("fire_id").set_index("fire_id")
    from effis import scenes_table
    times = scenes_table(ctx).drop_duplicates("key").set_index("key").time.to_dict()
    rows = []
    for r in F.itertuples():
        fid = str(r.fire_id)
        geom = E.loc[fid].geometry
        rec = dict(fire_id=fid, region=getattr(r, "region", ""), area_ha=float(r.area_ha), key=r.key,
                   delay_days=r.delay_days, inside_ha=float(r.inside_ha), detected=str(r.detected).lower() == "true")
        f = ctx.out / "s2" / f"effis_{fid}_burnt.tif"
        if f.exists():
            with rasterio.open(f) as d:
                b, Ts, cs = d.read(1), d.transform, d.crs
            P = rasterize(to_crs([geom], cs), b.shape, Ts)
            px_ha = abs(Ts.a * Ts.e) / 1e4
            rec.update(s2_seen=float(((b != 255) & P).sum() / max(P.sum(), 1)),
                       s2_inside_ha=float(((b == 1) & P).sum() * px_ha))
            rec["s2_detected"] = rec["s2_inside_ha"] >= ctx.a.detect_ha
            fd = ctx.out / "s2" / f"effis_{fid}_dnbr.tif"
            if fd.exists():
                with rasterio.open(fd) as d:
                    dn = d.read(1)
                v = dn[P & np.isfinite(dn)]
                rec["s2_dnbr_median"] = float(np.median(v)) if v.size else np.nan
        if V is not None:
            t0 = pd.Timestamp(r.fire_date) - pd.Timedelta(days=2)
            t1 = pd.Timestamp(times.get(r.key, r.fire_date)) + pd.Timedelta(hours=12)
            x0, y0, x1, y1 = geom.bounds
            c = V[(V.t >= t0) & (V.t <= t1) & V.longitude.between(x0 - 0.02, x1 + 0.02) &
                  V.latitude.between(y0 - 0.02, y1 + 0.02)]
            if len(c):
                g3 = gpd.GeoSeries([geom], crs=4326).to_crs(3035).iloc[0]
                d = gpd.GeoSeries(gpd.points_from_xy(c.longitude, c.latitude), crs=4326).to_crs(3035).distance(g3)
                rec["viirs_n"] = int((d <= ctx.a.viirs_buffer).sum())
            else:
                rec["viirs_n"] = 0
        rows.append(rec)
    C = pd.DataFrame(rows)
    C.to_csv(ctx.out / "effis" / "fires_checked.csv", index=False)
    n, nums = len(C), {"FiresN": len(C), "FiresDet": int(C.detected.sum())}
    msg = f"Table 5 fires (>= 5 ha): the network detects {int(C.detected.sum())} of {n}"
    if "s2_detected" in C:
        s2n = int(C.s2_detected.notna().sum())
        nums.update(FiresSTwoN=s2n, FiresSTwoDet=int(C.s2_detected.fillna(False).astype(bool).sum()))
        msg += f", the Sentinel-2 dNBR map {nums['FiresSTwoDet']} of {s2n}"
    if "viirs_n" in C:
        nums["FiresViirs"] = int((C.viirs_n > 0).sum())
        msg += f"; VIIRS has active fires on {nums['FiresViirs']} of {n}"
        for lo, hi in ((5, 50), (50, 1e9)):
            g = C[(C.area_ha >= lo) & (C.area_ha < hi)]
            nums[f"FiresViirs{'Small' if hi < 1e9 else 'Large'}"] = f"{int((g.viirs_n > 0).sum())} of {len(g)}"
    log(msg + " (effis/fires_checked.csv)")
    M = C[~C.detected]
    if len(M):
        cols = [c for c in ("fire_id", "region", "area_ha", "delay_days", "inside_ha", "s2_seen", "s2_inside_ha",
                            "s2_dnbr_median", "viirs_n") if c in M]
        log("  fires the network misses:\n" + M[cols].round(2).to_string(index=False))
    return nums


class worldcover:
    """Land-cover group (index in CLC_GROUPS, 255 unknown) of ESA WorldCover 2021 on a grid, read from the COG tiles
    over https (only the blocks needed). After the first failure (no network, moved files) it says so and stays off."""

    def __init__(self, url):
        self.url, self.open, self.off = url, {}, not url

    def __call__(self, T, shape, crs):
        if self.off:
            return None
        import rasterio
        from rasterio.warp import Resampling, reproject, transform_bounds
        from reference import CLC_GROUPS
        H, W = shape
        (xa, ya), (xb, yb) = T * (0, H), T * (W, 0)
        lon0, lat0, lon1, lat1 = transform_bounds(crs, "EPSG:4326", min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb),
                                                  densify_pts=21)
        code = np.zeros(shape, np.uint8)
        try:
            with rasterio.Env(**GDAL_ENV):
                for la in range(int(np.floor(lat0 / 3) * 3), int(np.floor(lat1 / 3) * 3) + 1, 3):
                    for lo in range(int(np.floor(lon0 / 3) * 3), int(np.floor(lon1 / 3) * 3) + 1, 3):
                        tile = f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
                        if tile not in self.open:
                            self.open[tile] = rasterio.open(self.url.format(tile=tile))
                        a = np.zeros(shape, np.uint8)
                        reproject(rasterio.band(self.open[tile], 1), a, dst_transform=T, dst_crs=crs, dst_nodata=0,
                                  resampling=Resampling.nearest)
                        code = np.where(code == 0, a, code)
        except Exception as e:
            log(f"ESA WorldCover not read ({e}): no land cover (give --clc, or --worldcover with another address)")
            self.off = True
            return None
        g = np.full(shape, 255, np.uint8)
        for k, grp in WC_GROUPS.items():
            g[code == k] = CLC_GROUPS.index(grp)
        return g

    def close(self):
        for d in self.open.values():
            d.close()


def screen(ctx):
    """Stage screen: each burn of our maps outside the EFFIS perimeters (effis/outside_patches.csv) against the
    Sentinel-2 dNBR of the s2 stage, with no human check: the share of the patch where dNBR >= --dnbr. Confirmed:
    half of the patch or more; not confirmed: under a fifth; unclear: in between, or Sentinel-2 sees less than half of
    the patch (cloud). dNBR also rises with harvests and other drops in NIR, so 'confirmed' means a change that
    Sentinel-2 sees too, not a verified fire. Two more columns help to tell them apart: the main land cover of the
    patch (CORINE with --clc, else ESA WorldCover 2021) and the post-fire Sentinel-2 reflectance (char is dark, a
    harvested field is bright). With the viirs stage, also the VIIRS active fires near each patch, and a check of
    each Table 5 fire (fires_check). Writes effis/outside_screened.csv and the numbers Screen*."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import Window, transform as wt
    from scipy import ndimage
    from effis import patch_labels
    from reference import CLC_GROUPS, clc_on
    P = read_csv(ctx.out / "effis" / "outside_patches.csv")
    if P is None or not len(P):
        log("no burns outside the EFFIS perimeters (effis stage): stage skipped")
        return
    wc = None if ctx.a.clc else worldcover(getattr(ctx.a, "worldcover", WORLDCOVER))
    from effis import scenes_table
    times = scenes_table(ctx).drop_duplicates("key").set_index("key").time.to_dict()
    V, vxy = viirs_points(ctx), {}

    def on_patch(f, Tw, shape, crs, bands=1):
        d = np.full((bands,) + shape, np.nan, np.float32)
        with rasterio.open(f) as src:
            for bi in range(bands):
                reproject(rasterio.band(src, bi + 1), d[bi], dst_transform=Tw, dst_crs=crs, dst_nodata=np.nan,
                          src_nodata=np.nan, resampling=Resampling.bilinear)
        return d

    rows = []
    for key, G in P.groupby("key", sort=False):
        try:
            lab, Tm, crs = patch_labels(ctx, key)
        except Exception as e:
            log(f"{key} left out ({e})")
            continue
        try:
            cover = clc_on(ctx, Tm, lab.shape, crs)      # None without --clc
        except Exception as e:
            log(f"CORINE not read for {key} ({e})")
            cover = None
        objs = ndimage.find_objects(lab)
        for r in G.itertuples():
            k = int(str(r.patch_id).rsplit("_", 1)[1])
            f = ctx.out / "s2" / f"outside_{r.patch_id}_dnbr.tif"
            rec = dict(patch_id=r.patch_id, key=key, area_ha=float(r.area_ha), fresh_share=float(r.fresh_share),
                       lon=r.lon, lat=r.lat, land_cover="")
            if k > len(objs) or objs[k - 1] is None:
                rows.append({**rec, "s2": "no Sentinel-2 dNBR"})
                continue
            sr, sc = objs[k - 1]
            mask = lab[sr, sc] == k
            Tw = wt(Window(sc.start, sr.start, sc.stop - sc.start, sr.stop - sr.start), Tm)
            if V is not None:
                rec.update(viirs_near(ctx, V, vxy, key, crs, mask, Tw, times.get(key)))
            g = cover[sr, sc] if cover is not None else (wc(Tw, mask.shape, crs) if wc is not None else None)
            if g is not None:
                cv = g[mask]
                cv = cv[cv < len(CLC_GROUPS)]
                if cv.size:
                    rec["land_cover"] = CLC_GROUPS[int(np.bincount(cv, minlength=len(CLC_GROUPS)).argmax())]
            if not f.exists():
                rows.append({**rec, "s2": "no Sentinel-2 dNBR"})
                continue
            v = on_patch(f, Tw, mask.shape, crs)[0][mask]
            ok = np.isfinite(v)
            seen = float(ok.mean())
            share = float((v[ok] >= ctx.a.dnbr).mean()) if ok.any() else np.nan
            verdict = ("unclear" if seen < 0.5 or np.isnan(share) else
                       "confirmed" if share >= 0.5 else "not confirmed" if share < 0.2 else "unclear")
            rec.update(s2_seen=seen, s2_burnt_share=share,
                       s2_dnbr_median=float(np.median(v[ok])) if ok.any() else np.nan, s2=verdict)
            fp = ctx.out / "s2" / f"outside_{r.patch_id}_post.tif"
            if fp.exists():
                q = on_patch(fp, Tw, mask.shape, crs, bands=3)
                with np.errstate(invalid="ignore", divide="ignore"):
                    q = np.concatenate([q, ((q[1] - q[0]) / (q[1] + q[0]))[None]])
                for name, band in zip(("swir2", "nir", "red", "nbr"), q):
                    x = band[mask]
                    x = x[np.isfinite(x)]
                    rec[f"s2_post_{name}"] = float(np.median(x)) if x.size else np.nan
            rows.append(rec)
    if wc is not None:
        wc.close()
    if not rows:
        log("no burn outside EFFIS could be screened (see the lines above)")
        return
    R = pd.DataFrame(rows)
    R["land_cover"] = R.land_cover.fillna("").astype(str)
    R.to_csv(ctx.out / "effis" / "outside_screened.csv", index=False)
    c, ha = R.s2.value_counts(), R.groupby("s2").area_ha.sum()
    log("burns outside the EFFIS perimeters against Sentinel-2: " +
        ", ".join(f"{k} {c[k]} ({ha[k]:.0f} ha)" for k in c.index) + " (effis/outside_screened.csv)")
    nums = {"Patches": len(R), "Confirmed": int(c.get("confirmed", 0)),
            "NotConfirmed": int(c.get("not confirmed", 0)),
            "Unclear": int(c.get("unclear", 0) + c.get("no Sentinel-2 dNBR", 0)),
            "ConfirmedHa": f"{ha.get('confirmed', 0):.0f}",
            "NotConfirmedHa": f"{ha.get('not confirmed', 0):.0f}"}
    if (R.land_cover != "").any():
        src = "CORINE 2018" if ctx.a.clc else "ESA WorldCover 2021"
        log(f"  ha by land cover ({src}) and verdict:\n" +
            R.pivot_table(index="land_cover", columns="s2", values="area_ha", aggfunc="sum", fill_value=0)
            .round(0).to_string())
        conf = R.s2 == "confirmed"
        nums.update(LandCover=src,
                    ConfirmedNaturalHa=f"{R[conf & R.land_cover.isin(['forest', 'shrub', 'other natural'])].area_ha.sum():.0f}",
                    ConfirmedCropHa=f"{R[conf & (R.land_cover == 'agriculture')].area_ha.sum():.0f}")
    if "s2_post_nir" in R and R.s2_post_nir.notna().any():
        cols = [c for c in ("s2_dnbr_median", "s2_post_nbr", "s2_post_nir", "s2_post_red", "s2_post_swir2") if c in R]
        log("  medians by verdict and land cover (post-fire NBR of fresh char is usually below 0):\n" +
            R.groupby(["s2", "land_cover"])[cols].median().round(3).to_string())
    if "viirs_n" in R:
        R["viirs"] = np.where(R.viirs_n > 0, "active fire", "no active fire")
        log(f"  VIIRS active fires within {ctx.a.viirs_buffer:.0f} m in the {ctx.a.viirs_days} days before the image, "
            "patches (ha):\n" + R.pivot_table(index="s2", columns="viirs", values="area_ha",
                                              aggfunc=lambda x: f"{len(x)} ({x.sum():.0f})", fill_value="0").to_string())
        nums.update(Viirs=int((R.viirs_n > 0).sum()), ViirsHa=f"{R[R.viirs_n > 0].area_ha.sum():.0f}",
                    ConfirmedViirs=int(((R.viirs_n > 0) & (R.s2 == "confirmed")).sum()))
    nums.update(fires_check(ctx, V))
    put_numbers(ctx, "Screen", nums)


STAGES = {"s2": run, "viirs": viirs, "screen": screen}
