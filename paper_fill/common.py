"""Shared helpers of paper_fill.

Contents: paths, logging, scores from confusion matrices, LaTeX output, the numbers file, and the geographic helpers.
rasterio and geopandas are imported only inside the functions that need them.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["clear", "fresh", "old", "cloud", "shadow", "water"]
import os as _os
BURN = tuple(int(c) for c in _os.environ.get("PAPER_FILL_BURN", "1,2").split(","))  # burn class: fresh and old (default), or PAPER_FILL_BURN=1 for fresh-burn calls only
if BURN != (1, 2):
    print(f"paper_fill: burn class = {BURN} (PAPER_FILL_BURN)", flush=True)
UNSEEN = (3, 4)            # cloud and cloud shadow: the ground is not observed
NODATA = 255
PALETTE = ["#e6e6e6", "#d7191c", "#7b3f00", "#c6d6e8", "#555555", "#2166ac"]
SIZE_CLASSES = [(5, 10, "5--10"), (10, 50, "10--50"), (50, 100, "50--100"), (100, math.inf, "$>$100")]
KEY_RE = re.compile(r"(IM[A-Z]\d{2}).*?(\d{8}T\d{6})")
BAND_ORDER = ["B", "G", "R", "RE1", "RE2", "RE3", "NIR"]
S2_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B08"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- names and dates ----------------------------------------------------------------------------------------------
def scene_key(name):
    """IMH03_20260813T122658 from any HEO product, stack or scene name; other names are returned as they are."""
    m = KEY_RE.search(str(name))
    return f"{m.group(1)}_{m.group(2)}" if m else str(name)


def key_time(key):
    m = re.search(r"(\d{8}T\d{6})", str(key))
    return pd.Timestamp(dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")) if m else pd.NaT


def sat_of(key):
    m = re.match(r"(IM[A-Z]\d{2})", str(key))
    return m.group(1) if m else "other"


def short_date(ts):
    return pd.Timestamp(ts).strftime("%-d %b") if pd.notna(ts) else "--"


# ---- the run ------------------------------------------------------------------------------------------------------
class Ctx:
    """Paths and options of one run. Every relative path is taken from the repository root."""

    def __init__(self, a):
        self.a = a
        self.root = Path(a.root).expanduser().resolve()
        self.out = self.p(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.draft = Path(a.draft).expanduser().resolve() if a.draft else self.out / "draft"
        for sub in ("tables", "figures"):
            (self.draft / sub).mkdir(parents=True, exist_ok=True)
        for p in (self.root / "pyqnas" / "src", self.root):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

    def p(self, x):
        x = Path(str(x)).expanduser()
        return x if x.is_absolute() else self.root / x

    def d(self, name):
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def table(self, name):
        return self.draft / "tables" / name

    def figure(self, name):
        return self.draft / "figures" / name


def need(path, what):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{what}: {path} not found")
    return path


def read_csv(path, what=None):
    path = Path(path)
    if not path.exists():
        if what:
            log(f"{what}: {path} not found, skipped")
        return None
    return pd.read_csv(path)


# ---- the numbers of the text ----------------------------------------------------------------------------------------
def put_numbers(ctx, section, values):
    """Numbers for the text, already formatted, in <out>/numbers.json. The tables stage writes them to numbers.tex as
    \\newcommand{\\n<Section><Key>}{value}: keys and sections are letters only."""
    import fcntl
    import os
    f = ctx.out / "numbers.json"
    with open(ctx.out / ".numbers.lock", "w") as lock:           # two runs at once (GPU and CPU) share the file
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.load(open(f)) if f.exists() else {}
        sec = d.setdefault(section, {})
        for k, v in values.items():
            if not re.fullmatch(r"[A-Za-z]+", k):
                raise ValueError(f"number key {k!r}: letters only")
            sec[k] = v if isinstance(v, str) else (f"{v}" if isinstance(v, (int, np.integer)) else f"{float(v):.3g}")
        tmp = f.with_suffix(".tmp")
        json.dump(d, open(tmp, "w"), indent=1, sort_keys=True)
        os.replace(tmp, f)
        fcntl.flock(lock, fcntl.LOCK_UN)


# ---- scores ---------------------------------------------------------------------------------------------------------
def cm_from(codes, n=6):
    """6 x 6 confusion matrix (rows reference, columns map) from reference * 6 + map codes."""
    return np.bincount(np.asarray(codes, np.int64), minlength=n * n)[:n * n].reshape(n, n)


def iou(cm, a, b=None):
    """IoU of the reference classes a against the map classes b (default the same), from a confusion matrix whose
    rows are the reference and columns the map."""
    cm = np.asarray(cm, float)
    a = list(a)
    b = a if b is None else list(b)
    tp, ref, pred = cm[np.ix_(a, b)].sum(), cm[a, :].sum(), cm[:, b].sum()
    u = ref + pred - tp
    return float(tp / u) if u > 0 else np.nan


def scores(cm):
    cm = np.asarray(cm, float)
    b = list(BURN)
    tp, ref, pred = cm[np.ix_(b, b)].sum(), cm[b, :].sum(), cm[:, b].sum()
    out = dict(fresh_iou=iou(cm, [1]), old_iou=iou(cm, [2]), burn_iou=iou(cm, b),
               burn_f1=2 * tp / (ref + pred) if ref + pred else np.nan,
               burn_precision=tp / pred if pred else np.nan, burn_recall=tp / ref if ref else np.nan,
               same=float(np.trace(cm) / cm.sum()) if cm.sum() else np.nan, pixels=float(cm.sum()),
               fresh_ref_px=float(cm[1, :].sum()), burn_ref_px=float(ref))
    for k, c in enumerate(CLASSES):
        out[f"iou_{c}"] = iou(cm, [k])
    return out


CM_COLS = [f"c{i}{j}" for i in range(6) for j in range(6)]


def cm_of_row(r):
    return np.array([r[c] for c in CM_COLS], float).reshape(6, 6)


# ---- LaTeX ----------------------------------------------------------------------------------------------------------
def num(v, k=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "--"
    return "--" if not np.isfinite(v) else f"{v:.{k}f}"


def pm(m, s, k=3):
    if not np.isfinite(m):
        return "--"
    return f"{m:.{k}f}\\,$\\pm$\\,{s:.{k}f}" if np.isfinite(s) else f"{m:.{k}f}"


def tex(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def write_rows(path, rows):
    Path(path).write_text("\n".join(rows) + "\n")
    log("written", path)


# ---- rasters and vectors --------------------------------------------------------------------------------------------
def band_indexes(descriptions, count):
    """1-based indexes of the 7 model bands in a file (as burnscar.dataset.band_indexes)."""
    desc = [(d or "").strip().upper() for d in descriptions]
    for names in (BAND_ORDER, S2_NAMES):
        if all(b in desc for b in names):
            return [desc.index(b) + 1 for b in names]
    if count == 7:
        return list(range(1, 8))
    if count == 8:                                   # HEO stack with PAN first
        return list(range(2, 9))
    raise ValueError(f"unknown band layout: {count} bands, names {descriptions}")


def mmu_filter(burn, px_m2, mmu_ha):
    """Burn patches (8-connected) of at least mmu_ha."""
    from scipy import ndimage
    if mmu_ha <= 0 or not burn.any():
        return burn
    lab, n = ndimage.label(burn, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), minlength=n + 1) * px_m2 / 1e4
    keep = size >= mmu_ha
    keep[0] = False
    return keep[lab]


def rasterize(geoms, shape, transform, all_touched=False):
    """Boolean mask of shapely geometries (already in the CRS of the grid)."""
    from rasterio import features
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return features.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform, fill=0,
                              dtype="uint8", all_touched=all_touched).astype(bool)


def to_crs(geoms_4326, crs):
    """Shapely geometries from WGS 84 to crs."""
    import geopandas as gpd
    return list(gpd.GeoSeries(list(geoms_4326), crs=4326).to_crs(crs))


def to_gpkg(g, path):
    """Write a GeoDataFrame as a GeoPackage with fiona directly. geopandas older than 0.14.4 cannot write anything
    under numpy 2 ("Unable to avoid copy while creating an array") and cannot write the 'str' columns of pandas 3,
    so its writer is used only where fiona is missing. Dates are written as text (2026-07-21T10:00:00): the same
    geopandas reads date fields with pd.to_datetime(errors="ignore"), which pandas 3 no longer accepts."""
    from shapely.geometry import MultiPolygon, mapping
    Path(path).unlink(missing_ok=True)               # also a broken file left by an earlier failed write
    if not len(g):
        log(f"{Path(path).name}: nothing to write")
        return
    cols = [c for c in g.columns if c != g.geometry.name]
    kinds = {}
    for c in cols:
        dt = g[c].dtype
        kinds[c] = ("int" if pd.api.types.is_integer_dtype(dt) or pd.api.types.is_bool_dtype(dt) else
                    "float" if pd.api.types.is_float_dtype(dt) else
                    "datetime" if pd.api.types.is_datetime64_any_dtype(dt) else "str")
    try:
        import fiona
    except ImportError:
        g = g.copy()
        for c in cols:
            if kinds[c] == "str":
                g[c] = g[c].astype(object).where(g[c].notna(), None)
        g.to_file(path, driver="GPKG")
        return
    geoms = list(g.geometry)
    types = {x.geom_type for x in geoms if x is not None and not x.is_empty}
    gtype = ("MultiPolygon" if types == {"Polygon", "MultiPolygon"} else types.pop() if len(types) == 1 else "Unknown")

    def value(v, k):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return None
        if k == "int":
            return int(v)
        if k == "float":
            return float(v)
        return pd.Timestamp(v).strftime("%Y-%m-%dT%H:%M:%S") if k == "datetime" else str(v)
    schema = {"geometry": gtype, "properties": {c: "str" if kinds[c] == "datetime" else kinds[c] for c in cols}}
    with fiona.open(str(path), "w", driver="GPKG", schema=schema,
                    crs_wkt=g.crs.to_wkt() if g.crs is not None else "") as dst:
        for geom, row in zip(geoms, g[cols].itertuples(index=False, name=None)):
            if gtype == "MultiPolygon" and geom is not None and geom.geom_type == "Polygon":
                geom = MultiPolygon([geom])
            dst.write({"geometry": mapping(geom) if geom is not None else None,
                       "properties": {c: value(v, kinds[c]) for c, v in zip(cols, row)}})


def footprint(path, step=16, nodata=0):
    """(footprint in WGS 84, CRS, transform, shape, pixel area in m2) of a raster: the outline of its pixels with
    data (any band not nodata), from a read at 1/step of the resolution; the bounding box if that fails."""
    import rasterio
    from rasterio import features
    from rasterio.warp import transform as warp_xy
    from shapely.geometry import box, shape as shp
    from shapely.ops import transform as shp_transform, unary_union
    with rasterio.open(path) as d:
        geom = box(*d.bounds)
        try:
            h, w = max(d.height // step, 1), max(d.width // step, 1)
            v = (d.read(out_shape=(d.count, h, w)) != nodata).any(0)
            Td = d.transform * d.transform.scale(d.width / w, d.height / h)
            parts = [shp(g) for g, val in features.shapes(v.astype(np.uint8), mask=v, transform=Td) if val == 1]
            if parts:
                geom = unary_union(parts).buffer(abs(Td.a)).buffer(-abs(Td.a)).simplify(abs(Td.a))
        except Exception as e:
            log(f"{Path(path).name}: data outline not read ({e}); bounding box used")
        g = shp_transform(lambda x, y, z=None: tuple(warp_xy(d.crs, "EPSG:4326", list(x), list(y))), geom)
        return g, d.crs, d.transform, (d.height, d.width), abs(d.transform.a * d.transform.e)


def window_of(geom, transform, shape, margin_m=0.0):
    """(row0, row1, col0, col1) of the box around geom (in the CRS of the grid), widened by margin_m, cut to the grid;
    None if outside."""
    if geom is None or geom.is_empty or not all(map(math.isfinite, geom.bounds)):
        return None
    x0, y0, x1, y1 = geom.bounds
    px = abs(transform.a)
    inv = ~transform
    c_a, r_a = inv * (x0 - margin_m, y1 + margin_m)
    c_b, r_b = inv * (x1 + margin_m, y0 - margin_m)
    r0, r1 = int(math.floor(min(r_a, r_b))), int(math.ceil(max(r_a, r_b)))
    c0, c1 = int(math.floor(min(c_a, c_b))), int(math.ceil(max(c_a, c_b)))
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, shape[0]), min(c1, shape[1])
    if r1 <= r0 or c1 <= c0:
        return None
    return r0, r1, c0, c1


def read_window(path, win, band=1):
    import rasterio
    from rasterio.windows import Window
    r0, r1, c0, c1 = win
    with rasterio.open(path) as d:
        a = d.read(band, window=Window(c0, r0, c1 - c0, r1 - r0))
        T = d.window_transform(Window(c0, r0, c1 - c0, r1 - r0))
        return a, T, d.crs


def write_tif(path, arr, transform, crs, nodata=None, dtype=None):
    import rasterio
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    prof = dict(driver="GTiff", count=arr.shape[0], height=arr.shape[1], width=arr.shape[2],
                dtype=dtype or arr.dtype.name, crs=crs, transform=transform, compress="deflate", tiled=True)
    if nodata is not None:
        prof["nodata"] = nodata
    with rasterio.open(path, "w", **prof) as d:
        d.write(arr.astype(prof["dtype"]))


# ---- EFFIS ----------------------------------------------------------------------------------------------------------
LC_GROUPS = {"forest": ("broadlea", "conifer", "mixed"), "shrub": ("scleroph", "transit"),
             "other natural": ("othernatlc",), "agriculture": ("agriareas",), "artificial": ("artifsurf",),
             "other": ("otherlc",)}


def _first(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


COUNTRY_BOX = {"IT": (6.0, 35.0, 19.5, 47.5)}
METRIC_CRS = [3035, 3857, 32633, 32632, 32634, 25833, 25832, 6875, 6876, 3004, 3003, 23033, 23032]


def metric_crs_of(g, c_area, country="IT"):
    """EPSG code of the metric CRS of polygons whose file gives none: of METRIC_CRS, the first that puts them in the
    country with areas closest to the area field (ETRS89-LAEA, EPSG:3035, the usual grid of European data, first)."""
    import geopandas as gpd
    x0, y0, x1, y1 = COUNTRY_BOX.get(country[:2].upper(), (-180, -90, 180, 90))
    pts = g.geometry.representative_point().values
    area = pd.to_numeric(g[c_area], errors="coerce").to_numpy(float) if c_area else None
    best, best_err = METRIC_CRS[0], np.inf
    for epsg in METRIC_CRS:
        try:
            p = gpd.GeoSeries(pts, crs=epsg).to_crs(4326)
        except Exception:
            continue
        inside = np.mean((p.x >= x0) & (p.x <= x1) & (p.y >= y0) & (p.y <= y1))
        if inside < 0.9:
            continue
        err = 0.0
        if area is not None:
            a = gpd.GeoSeries(g.geometry.values, crs=epsg).to_crs(3035).area.to_numpy() / 1e4
            ok = (area > 1) & (a > 0)
            err = float(np.nanmedian(np.abs(np.log(a[ok] / area[ok])))) if ok.any() else 0.0
        log(f"  EPSG:{epsg}: {100 * inside:.0f}% of the fires in {country}, median area error {100 * err:.1f}%")
        if err < best_err - 0.01:
            best, best_err = epsg, err
    return best


def load_effis(path, year=2026, country="IT"):
    """EFFIS burnt areas as a GeoDataFrame in WGS 84 with: fire_id, fire_date, last_update, area_ha (EFFIS),
    area_geom_ha (of the polygon), province, commune, and the land-cover shares when EFFIS gives them
    (lc_<group>, lc_main). Reads GeoJSON/shapefile/GeoPackage, or the JSON of the EFFIS API."""
    import geopandas as gpd
    from shapely import wkt
    from shapely.geometry import shape as shp
    path = Path(path)
    try:
        g = gpd.read_file(f"zip://{path.resolve()}" if path.suffix.lower() == ".zip" else path)
        if g.empty or "geometry" not in g:
            raise ValueError("no geometry")
    except Exception:
        data = json.load(open(path))
        recs = data.get("results", data.get("features", data)) if isinstance(data, dict) else data
        rows, geoms, srid = [], [], None
        for r in recs:
            props = dict(r.get("properties", r))
            geo = r.get("geometry") or props.pop("shape", None) or props.pop("geom", None)
            props.pop("geometry", None)
            if isinstance(geo, str):
                geo = geo.strip()
                if geo.upper().startswith("SRID="):                     # EWKT: "SRID=3857;MULTIPOLYGON (...)"
                    head, geo = geo.split(";", 1)
                    srid = srid or int(head.split("=", 1)[1])
                geo = shp(json.loads(geo)) if geo.startswith("{") else wkt.loads(geo)
            elif isinstance(geo, dict):
                geo = shp(geo)
            rows.append(props)
            geoms.append(geo)
        g = gpd.GeoDataFrame(rows, geometry=geoms, crs=srid or 4326)
    if g.crs is None:
        g = g.set_crs(4326)
    b = np.abs(np.asarray(g.total_bounds, float))
    if g.crs.is_geographic and (max(b[0], b[2]) > 180 or max(b[1], b[3]) > 90):
        epsg = metric_crs_of(g, _first(list(g.columns), ["area_ha", "areaha", "area"]), country)
        log(f"EFFIS: the coordinates are metres although the file says {g.crs.to_string()}: read as EPSG:{epsg}")
        g = g.set_crs(epsg, allow_override=True)
    g = g.to_crs(4326)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    cols = list(g.columns)
    c_id = _first(cols, ["id", "fid", "objectid", "effis_id", "ba_id"])
    c_date = _first(cols, ["firedate", "initialdate", "fire_date", "date", "startdate"])
    c_upd = _first(cols, ["lastupdate", "finaldate", "last_update", "lastdate"])
    c_area = _first(cols, ["area_ha", "areaha", "area"])
    c_prov = _first(cols, ["province", "provincia", "admlvl2", "prov"])
    c_comm = _first(cols, ["commune", "comune", "admlvl3", "municipality"])
    c_ctry = _first(cols, ["country", "iso2", "country_code"])
    out = gpd.GeoDataFrame(geometry=g.geometry.values, crs=4326)
    out["fire_id"] = (g[c_id].astype(str).str.split(".").str[0].values if c_id else np.arange(len(g)).astype(str))

    def when(c):
        if not c:
            return pd.NaT
        s = pd.to_datetime(g[c], errors="coerce", utc=True)
        return s.dt.tz_convert(None).values
    out["fire_date"] = when(c_date)
    out["last_update"] = when(c_upd)
    out["area_ha"] = pd.to_numeric(g[c_area], errors="coerce").values if c_area else np.nan
    out["area_geom_ha"] = out.geometry.to_crs(3035).area.values / 1e4
    out["area_ha"] = out["area_ha"].fillna(out["area_geom_ha"])
    out["province"] = g[c_prov].astype(str).values if c_prov else ""
    out["commune"] = g[c_comm].astype(str).values if c_comm else ""
    if c_ctry:
        out = out[g[c_ctry].astype(str).str.upper().str.startswith(country[:2]).values | (g[c_ctry].isna().values)]
    low = {c.lower(): c for c in cols}
    have = {grp: [low[f] for f in fs if f in low] for grp, fs in LC_GROUPS.items()}
    if any(have.values()):
        for grp, fs in have.items():
            out[f"lc_{grp}"] = (g.loc[out.index, fs].apply(pd.to_numeric, errors="coerce").sum(1).values
                                if fs else 0.0)
        lc = out[[f"lc_{k}" for k in LC_GROUPS]]
        out["lc_main"] = lc.idxmax(axis=1).str[3:].where(lc.sum(1) > 0, "")
    if year:
        out = out[pd.to_datetime(out.fire_date).dt.year == year]
    out = out.drop_duplicates("fire_id").reset_index(drop=True)
    return out


# ---- Natural Earth (study-area map and regions) ----------------------------------------------------------------------
NATURAL_EARTH = {"countries": "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip",
                 "provinces": "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip"}


def natural_earth(ctx, what, given=None):
    """A Natural Earth layer (downloaded once into <out>/aux/), or the file given."""
    import geopandas as gpd
    import urllib.request
    if given:
        return gpd.read_file(ctx.p(given)).to_crs(4326)
    aux = ctx.d("aux")
    f = aux / Path(NATURAL_EARTH[what]).name
    if not f.exists():
        log(f"downloading {NATURAL_EARTH[what]}")
        urllib.request.urlretrieve(NATURAL_EARTH[what], f)
    return gpd.read_file(f"zip://{f}").to_crs(4326)


def regions_of(ctx, points_4326):
    """The Italian region of each point (Natural Earth admin-1, field 'region'); '' where unknown."""
    import geopandas as gpd
    try:
        prov = natural_earth(ctx, "provinces", getattr(ctx.a, "regions", None))
        adm = next((c for c in ("admin", "ADMIN", "geonunit", "GEONUNIT") if c in prov), None)
        if adm:
            prov = prov[prov[adm].astype(str).str.contains("Ital")]
        col = next((c for c in ("region", "REGION", "region_name", "NAME_1", "DEN_REG", "name") if c in prov), None)
        pts = gpd.GeoDataFrame(geometry=list(points_4326), crs=4326)
        j = gpd.sjoin(pts, prov[[col, "geometry"]], how="left", predicate="within")
        j = j[~j.index.duplicated()]
        return j[col].fillna("").astype(str).tolist()
    except Exception as e:
        log(f"regions not found ({e}); the province is used")
        return [""] * len(points_4326)
