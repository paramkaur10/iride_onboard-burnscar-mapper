"""Stage sample (CPU, minutes): the strata, the tiles drawn for the reference and the packages for the analysts.

Population: the tiles of --tile metres of every scene of --use that has a map, on the grid of the scene, with data on
at least 90% of their pixels. Strata, from EFFIS (2026 fires up to the date of the image) and the network map:
  burnt      the tile intersects an EFFIS perimeter
  near       within --near m of a perimeter, intersecting none
  mapped     further away, with at least 0.5 ha of mapped burn in patches >= MMU: where commission and the burns
             missing from EFFIS are
  elsewhere  the rest
In each stratum --per-stratum tiles are drawn at random (seed --seed), or all of them if the stratum has fewer.
The draw is made once: run again, the stage keeps sample/design.csv (delete it, or --force, only before the analysts
start).

Writes:
  sample/population.csv   every tile with its stratum
  sample/design.csv       the tiles drawn, with N_h, n_h and the weight N_h / n_h. Do not give it to the analysts.
  sample/analysts/        what the analysts get, without strata or maps:
      tiles/<tile>.tif    the seven bands as reflectance x 10000 (uint16), with 100 m around the tile
      tiles/<tile>.png    false colour (NIR, red, green) and true colour, tile outlined
      tiles.gpkg          the tile squares (WGS 84) with tile_id and date
      fires/              the three S4-08 fires, to be outlined in full (post-fire L1C around the perimeter)
      ANALYSTS.md         instructions
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import NODATA, UNSEEN, band_indexes, log, put_numbers, rasterize, to_crs, to_gpkg
from effis import scenes_table

STRATA = ["burnt", "near", "mapped", "elsewhere"]
DESC = ["B", "G", "R", "RE1", "RE2", "RE3", "NIR"]

ANALYSTS_MD = """# Outlining burnt areas on HEO satellite tiles

Thank you for doing this. You will mark where the land has burnt on about 100 square tiles of 1 km, and in three larger
fire areas, from post-fire images of the Italian HEO satellites (pixel about 3 m). It takes roughly a day; most tiles
have no burn at all and take a minute.

## What you get
- tiles/<tile_id>.png   quick looks of each tile: false colour (NIR, red, green: vegetation red, burns dark brown or
                        black) and true colour; the square to judge is outlined in yellow.
- tiles/<tile_id>.tif   the same image with its seven bands, 100 m around the square, to open in QGIS.
- tiles.gpkg            the squares, with tile_id and the date of the image.
- fires/                three larger fire areas (fire_<name>.tif and .png), to be outlined in full.

Work on your own. Do not look at EFFIS, Copernicus EMS, news, other burnt-area maps or anyone else's outlines: the
point is an independent judgement from the image alone.

## For every tile, inside the yellow square only
1. **burnt**: every area burnt by a fire of this season: black or dark char, ash, scorched or dead canopy, often with
   sharp edges, however small.
2. **old**: a scar from an earlier year (regrowing, faded, brownish, no fresh char). If unsure between burnt and old,
   choose burnt and set confidence to unsure.
3. **unmapped**: what you cannot judge (cloud, cloud shadow, haze, no data, too dark).
4. Everything else counts as unburnt: you do not need to draw it. Unburnt islands inside a scar can be outlined as
   **unburnt**.
5. When a tile is done, copy its square from tiles.gpkg into your layer with class **checked**, even if you drew
   nothing in it. A tile without a checked square counts as not done.

The three fire areas: the same, over the whole image (tile_id fire_<name>).

## What to send back
One GeoPackage, A.gpkg, with one polygon layer and these fields:
- tile_id   the name of the tile as in tiles.gpkg, or fire_<name>
- class     burnt, old, unburnt, unmapped or checked
- confidence (optional) sure, fairly sure or unsure

Draw at the pixel scale and snap to the pixels where you can. Any CRS is fine. Do not rename the tiles.

## In QGIS
Open tiles.gpkg and a tile's .tif (Layer > Add Layer > Raster; in Symbology choose bands 7, 3, 2 for false colour or
3, 2, 1 for true colour). Create the layer once: Layer > Create Layer > New GeoPackage Layer, file A.gpkg, geometry
Polygon, fields tile_id (text) and class (text). Toggle editing, draw, type tile_id and class for each polygon, save.

## Second person (check only)
If you were asked to check: outline only the tiles listed in check_tiles.txt, in the same way, without looking at
A.gpkg, and save them as B.gpkg.
"""


def tile_grid(ctx, r, E):
    """Tiles of one scene: list of dicts."""
    import rasterio
    a = ctx.a
    f, fb = ctx.out / "maps" / f"{r.key}.tif", ctx.out / "maps" / f"{r.key}_burn_mmu.tif"
    if not (f.exists() and fb.exists()):
        return []
    with rasterio.open(f) as d:
        m, Tm, crs = d.read(1), d.transform, d.crs
    with rasterio.open(fb) as d:
        b = d.read(1)
    px = abs(Tm.a)
    n = int(round(a.tile / px))
    fires = E[E.fire_date <= r.time]
    geoms = to_crs(fires.geometry, crs) if len(fires) else []
    P = rasterize(geoms, m.shape, Tm)
    N = rasterize([g.buffer(a.near) for g in geoms], m.shape, Tm)
    Hn, Wn = m.shape[0] // n, m.shape[1] // n

    def tsum(x):
        return x[:Hn * n, :Wn * n].reshape(Hn, n, Wn, n).sum((1, 3), dtype=np.int64)
    valid = tsum(m != NODATA) / n / n
    inP, inN = tsum(P) > 0, tsum(N) > 0
    burn = tsum(b == 1) * px * px / 1e4
    cloud = tsum(np.isin(m, UNSEEN)) / n / n
    out = []
    for i, j in np.argwhere(valid >= 0.9):
        st = "burnt" if inP[i, j] else "near" if inN[i, j] else "mapped" if burn[i, j] >= 0.5 else "elsewhere"
        r0, c0 = int(i * n), int(j * n)
        x0, y0 = Tm * (c0, r0)
        out.append(dict(tile_id=f"{r.key}_r{r0:05d}_c{c0:05d}", key=r.key, time=r.time, stratum=st, r0=r0, c0=c0,
                        n=n, px=px, x0=x0, y0=y0, crs=crs.to_string(), valid=valid[i, j], cloud=cloud[i, j],
                        mapped_burn_ha=burn[i, j]))
    return out


class SceneTiles:
    """A reader window -> (reflectance (7, h, w), window transform, crs), boundless, for the image of one scene. For the
    scenes of the L1B test the L1C product (zip) is unpacked once, as in the maps stage."""

    def __init__(self, ctx, r):
        self.ctx, self.r, self.tmp, self.d = ctx, r, None, None

    def __enter__(self):
        import rasterio
        from rasterio.windows import transform as wtransform
        r = self.r
        if getattr(r, "source", "heo") == "l1b_test":
            import l1b_l1c_test as T
            self.tmp = tempfile.TemporaryDirectory(dir=self.ctx.out)
            bc, xc = T.unpack(r.img_path, Path(self.tmp.name, "1C"))
            q = np.float32(T.metadata(xc).get("quantification", 4094.0))
            dn, Tr, crs = T.l1c_stack(bc)

            def read(win):
                c0, r0, w, h = int(win.col_off), int(win.row_off), int(win.width), int(win.height)
                x = np.zeros((dn.shape[0], h, w), dn.dtype)
                R0, R1, C0, C1 = max(r0, 0), min(r0 + h, dn.shape[1]), max(c0, 0), min(c0 + w, dn.shape[2])
                if R1 > R0 and C1 > C0:
                    x[:, R0 - r0:R1 - r0, C0 - c0:C1 - c0] = dn[:, R0:R1, C0:C1]
                return x.astype(np.float32) / q, wtransform(win, Tr), crs
            return read
        self.d = rasterio.open(r.img_path)
        idx = band_indexes(self.d.descriptions, self.d.count)

        def read(win):
            x = self.d.read(idx, window=win, boundless=True, fill_value=0)
            return x.astype(np.float32) / float(r.scale), self.d.window_transform(win), self.d.crs
        return read

    def __exit__(self, *exc):
        if self.d is not None:
            self.d.close()
        if self.tmp is not None:
            self.tmp.cleanup()
        return False


def export_tile(r, read, dst, margin_m=100.0):
    import rasterio
    from rasterio.windows import Window
    mp = int(round(margin_m / r.px))
    win = Window(r.c0 - mp, r.r0 - mp, r.n + 2 * mp, r.n + 2 * mp)
    refl, Tw, crs = read(win)
    arr = np.clip(np.round(refl * 10000), 0, 65535).astype(np.uint16)
    prof = dict(driver="GTiff", count=7, height=arr.shape[1], width=arr.shape[2], dtype="uint16", crs=crs,
                transform=Tw, nodata=0, compress="deflate")
    with rasterio.open(dst / f"{r.tile_id}.tif", "w", **prof) as d:
        d.write(arr)
        for k, name in enumerate(DESC, 1):
            d.set_band_description(k, name)
    quicklook(refl, dst / f"{r.tile_id}.png", (mp, mp, r.n), r.tile_id)


def stretch(x):
    v = x[:, (x > 0).all(0)]
    if not v.size:
        return np.zeros(x.shape[1:] + (3,))
    lo, hi = np.percentile(v, [1, 99], axis=1)
    return np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1).transpose(1, 2, 0)


def quicklook(refl, png, box, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.3))
    for q, bands, name in ((ax[0], [6, 2, 1], "NIR, red, green"), (ax[1], [2, 1, 0], "true colour")):
        q.imshow(stretch(refl[bands]))
        if box:
            q.add_patch(Rectangle((box[1] - 0.5, box[0] - 0.5), box[2], box[2], fill=False, ec="yellow", lw=1.2))
        q.set_title(name, fontsize=9)
        q.set_xticks([])
        q.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


def export_fires(ctx, E, dst):
    """The three S4-08 fires: the post-fire L1C around the EFFIS perimeter (500 m), to be outlined in full."""
    import l1b_l1c_test as T
    import serco_compare as SC
    from common import window_of
    P = T.pairs(ctx.p(ctx.a.l1b_folder))
    recs = []
    for name, ev in SC.EVENTS.items():
        z = P.get(ev["post"])
        fire = E[E.fire_id == str(ev["effis"])]
        if z is None or not len(fire):
            log(f"{name}: post image or EFFIS perimeter {ev['effis']} not found")
            continue
        with tempfile.TemporaryDirectory(dir=ctx.out) as tmp:
            bc, xc = T.unpack(z["1C"], Path(tmp))
            q = T.metadata(xc).get("quantification", 4094.0)
            dn, Tr, crs = T.l1c_stack(bc)
        box_ = window_of(to_crs(fire.geometry, crs)[0], Tr, dn.shape[1:], 500.0)
        if box_ is None:
            log(f"{name}: the EFFIS perimeter {ev['effis']} is not on the image {ev['post']}")
            continue
        r0, r1, c0, c1 = box_
        refl = dn[:, r0:r1, c0:c1].astype(np.float32) / np.float32(q)
        from rasterio.windows import Window, transform as wtransform
        Tw = wtransform(Window(c0, r0, c1 - c0, r1 - r0), Tr)
        tid = f"fire_{name.replace(' ', '_')}"
        import rasterio
        arr = np.clip(np.round(refl * 10000), 0, 65535).astype(np.uint16)
        prof = dict(driver="GTiff", count=7, height=arr.shape[1], width=arr.shape[2], dtype="uint16", crs=crs,
                    transform=Tw, nodata=0, compress="deflate")
        with rasterio.open(dst / f"{tid}.tif", "w", **prof) as d:
            d.write(arr)
        quicklook(refl, dst / f"{tid}.png", None, f"{tid} (post-fire L1C {ev['post']})")
        recs.append(dict(tile_id=tid, name=name, effis=ev["effis"], post=ev["post"], pre=ev["pre"], r0=r0, c0=c0,
                         h=r1 - r0, w=c1 - c0, px=abs(Tr.a), x0=Tw.c, y0=Tw.f, crs=crs.to_string()))
        log(f"{tid}: {r1 - r0} x {c1 - c0} px")
    pd.DataFrame(recs).to_csv(ctx.out / "sample" / "fires_design.csv", index=False)


def run(ctx):
    import geopandas as gpd
    from shapely.geometry import box
    a, out = ctx.a, ctx.d("sample")
    S = scenes_table(ctx)
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg")
    E["fire_id"] = E.fire_id.astype(str)
    E["fire_date"] = pd.to_datetime(E.fire_date)
    fd = out / "design.csv"
    if fd.exists() and not a.force:
        D = pd.read_csv(fd)
        log(f"keeping the drawn sample of {fd} ({len(D)} tiles)")
    else:
        pop = []
        for r in S[S.role.isin(set(a.use.split(",")))].itertuples():
            pop += tile_grid(ctx, r, E)
        if not pop:
            log("no tiles: run the scenes and maps stages first")
            return
        Pp = pd.DataFrame(pop)
        Pp.to_csv(out / "population.csv", index=False)
        rng = np.random.default_rng(a.seed)
        k = 3 if a.quick else a.per_stratum
        parts = []
        for st in STRATA:
            g = Pp[Pp.stratum == st]
            if not len(g):
                continue
            pick = g.iloc[np.sort(rng.choice(len(g), min(k, len(g)), replace=False))].copy()
            pick["N_h"], pick["n_h"] = len(g), len(pick)
            pick["weight"] = len(g) / len(pick)
            parts.append(pick)
        D = pd.concat(parts, ignore_index=True)
        D.to_csv(fd, index=False)
        import shutil
        for old in ("tiles", "s2"):                  # tiles and quick looks of an earlier draw
            shutil.rmtree(out / "analysts" / old, ignore_errors=True)
        log("population and sample by stratum:\n" + D.groupby("stratum")[["N_h", "n_h"]].first().to_string())
    put_numbers(ctx, "Ref", {"Tiles": len(D), "Scenes": D.key.nunique(),
                             **{f"N{st.capitalize()}": int(D[D.stratum == st].N_h.max()) if (D.stratum == st).any()
                                else 0 for st in STRATA}})
    an = ctx.d("sample/analysts")
    tiles = ctx.d("sample/analysts/tiles")
    imgs = S.drop_duplicates("key").set_index("key")
    todo = [r for r in D.itertuples() if not (tiles / f"{r.tile_id}.tif").exists()]
    for key in dict.fromkeys(r.key for r in todo):
        with SceneTiles(ctx, imgs.loc[key]) as read:
            for r in todo:
                if r.key == key:
                    export_tile(r, read, tiles)
        log(f"tiles of {key} written")
    geo = []
    for crs, g in D.groupby("crs"):
        sq = gpd.GeoSeries([box(r.x0, r.y0 - r.n * r.px, r.x0 + r.n * r.px, r.y0) for r in g.itertuples()], crs=crs)
        geo.append(gpd.GeoDataFrame(dict(tile_id=g.tile_id.values, date=pd.to_datetime(g.time).dt.strftime("%Y-%m-%d").values),
                                    geometry=sq.to_crs(4326).values, crs=4326))
    to_gpkg(pd.concat(geo), an / "tiles.gpkg")
    (an / "ANALYSTS.md").write_text(ANALYSTS_MD)
    try:
        if not (out / "fires_design.csv").exists() or a.force:
            export_fires(ctx, E, ctx.d("sample/analysts/fires"))
    except Exception as e:
        log(f"the three S4-08 fires were not exported ({e})")
    log(f"packages for the analysts in {an}: send the folder as it is (it holds no strata and no maps)")


STAGES = {"sample": run}
