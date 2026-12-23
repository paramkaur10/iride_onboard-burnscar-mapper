#!/usr/bin/env python3
"""A sample of L1B images from the HEO on-board preprocessor (Loom): what it contains, how far apart its bands are,
whether the flown network can map it, and whether registering the bands in the application repairs the offsets.

    python loom_v1_check.py data/loom_v1/heo-l1b.zip                  # everything; results in results/loom_v1/
    python loom_v1_check.py data/loom_v1/heo-l1b.zip --no-network     # inspection and band offsets only (minutes)
    python loom_v1_check.py data/loom_v1/heo-l1b.zip --no-selftest    # without the test on the six ground L1B

 1. inspect.txt: every file (archives inside the archive too), the metadata lines about calibration, time and
    geometry, and every raster (size, type, georeferencing, values).
 2. Band offsets: every band against red, by phase correlation of gradient images on a grid of 512 px windows, with
    a coarse search at 1/4 resolution so that offsets of tens or hundreds of pixels are found too. Translation and
    affine fits per band, and the offsets left after registering (offsets.csv, offsets_windows.csv). Images larger
    than about 5,000 px are processed in 4096 x 4096 chips, as the application receives them.
 3. Radiometry: what the stored values are (DN with gains in the metadata, radiance, or DN without gains, for which
    the gains of the ground L1B of the same satellite are used), the TOA reflectance made from them, and the spectra
    of vegetation and water against the ground L1B (images.csv).
 4. The flown network (OpenVINO IR on the CPU, delivered normalisation) on each image as delivered and after
    registering its bands: class maps, burnt area, burn scars of at least 3 ha, and how much the registration changes
    the map (maps/, scars.csv).
 5. EFFIS fires inside each image, when the image is georeferenced (effis.csv).
 6. Self-test on the six ground L1B (data/new_test_serco), whose bands are aligned within about 0.2 px: offsets of
    1-15 px put into the bands (and one draw with a band 40 px off), then registered with the method of step 2.
    Burn IoU against the map of the aligned bands: not registered, registered, registered by whole pixels only,
    registered with a light version for the application (9 windows of 256 px per band, whole pixels), and with the
    true offsets (selftest.csv, selftest_summary.csv, selftest.png).
 7. summary.md, and quick looks in quicklooks/.

Needs numpy, scipy, pandas, matplotlib, rasterio and openvino, like the L1B test; geopandas only for step 5.
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

BANDS = [1, 2, 3, 4, 5, 6, 7]                       # blue, green, red, red edge 1-3, NIR (B00 is PAN)
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
REF = 3                                             # bands are registered to the red band
K0 = BANDS.index(REF)
CLASSES = ["clear", "fresh", "old", "cloud", "shadow", "water"]
BURN = (1, 2)
NODATA_OUT = 255
ESUN = {1: 2081.0, 2: 1815.0, 3: 1555.0, 4: 1424.0, 5: 1286.0, 6: 1181.0, 7: 1027.0}   # Table S1, same on IMH03-08
PIX_M2 = 2.85 * 2.84                                # L1B pixel (m2), used when an image has no projected grid
SICILY = (37.6, 14.1)                               # where the sun is computed when an image has no georeferencing
CHIP = int(os.environ.get("LOOM_CHIP", "4096"))   # the application's chip; changed only for tests
MMU_HA = 3.0
PALETTE = ["#e6e6e6", "#d7191c", "#7b3f00", "#c6d6e8", "#555555", "#2166ac"]

KEY_RE = re.compile(r"(IMH\d\d)[A-Za-z0-9_]*?_(\d{8}T\d{6})")
CHIP_RE = re.compile(r"(?:^|[^a-z0-9])(r\d+c\d+|chip[_-]?\d+|tile[_-]?\d+)(?=[^a-z0-9]|$)", re.I)
ARCHIVE_EXT = (".zip", ".tar", ".tgz", ".tar.gz")
RASTER_EXT = (".tif", ".tiff", ".jp2", ".img", ".vrt", ".ntf", ".dat", ".bin", ".raw", ".hdf", ".h5", ".nc")
META_EXT = (".xml", ".json", ".txt", ".mtd", ".met", ".hdr", ".kml", ".csv", ".ini", ".yaml", ".yml",
            ".properties", ".log")
KEYS = re.compile(r"radian|reflect|gain|offset|scal|factor|calib|irradian|esun|solar|sun|zenith|elevation|azimuth|"
                  r"earth|distance|quantif|nodata|no_data|fill|unit|bias|coef|wavelength|time|date|angle|epsg|crs|"
                  r"geometr|ortho|rpc|lat|lon|band|shift|align|regist|version|loom", re.I)
BAND_PATTERNS = [re.compile(r"\.B(\d\d)$", re.I),
                 re.compile(r"(?:^|[_.\s-])B(?:AND)?[_\s-]?(\d{1,2})(?=[_.\s-]|$)", re.I)]
BAND_WORDS = {"pan": 0, "panchromatic": 0, "blue": 1, "green": 2, "red": 3, "re1": 4, "re2": 5, "re3": 6,
              "rededge1": 4, "rededge2": 5, "rededge3": 6, "nir": 7}


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


# ---- archives and files -------------------------------------------------------------------------------------------
def _inside(root, target):
    root, target = Path(root).resolve(), Path(target).resolve()
    return target == root or root in target.parents


def _strip_archive(name):
    low = name.lower()
    for e in sorted(ARCHIVE_EXT, key=len, reverse=True):
        if low.endswith(e):
            return name[: -len(e)]
    return name


def is_archive(p):
    return p.name.lower().endswith(ARCHIVE_EXT)


def extract(archive, dst):
    dst.mkdir(parents=True, exist_ok=True)
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                if not _inside(dst, dst / m):
                    raise SystemExit(f"{archive.name}: refusing {m}, which points outside the folder")
            z.extractall(dst)
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.issym() or m.islnk() or not _inside(dst, dst / m.name):
                    raise SystemExit(f"{archive.name}: refusing {m.name}")
            try:
                t.extractall(dst, filter="data")
            except TypeError:
                t.extractall(dst)


def unpack(src, work):
    """The sample unpacked once into work/unpacked (archives inside it next to themselves). Folders to look in."""
    src = Path(src)
    if not src.exists():
        raise SystemExit(f"{src} not found")
    out = work / "unpacked"
    roots = [src] if src.is_dir() else []
    if not (out / ".done").exists():
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        todo = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file() and is_archive(p))
        while todo:
            a = todo.pop(0)
            parent = a.parent if _inside(out, a) else out
            d, k = parent / _strip_archive(a.name), 1
            while d.exists():
                d, k = parent / f"{_strip_archive(a.name)}_{k}", k + 1
            print(f"unpacking {a.name}", flush=True)
            extract(a, d)
            todo += sorted(p for p in d.rglob("*") if p.is_file() and is_archive(p))
        (out / ".done").write_text("unpacked\n")
    roots.append(out)
    return roots


def all_files(roots):
    files = []
    for r in roots:
        for p in sorted(Path(r).rglob("*")):
            if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts:
                files.append(p)
    return files


def _stem(name):
    return re.sub(r"\.(tif|tiff|jp2|img|dat|bin|raw|vrt|ntf|hdf|h5|nc)$", "", name, flags=re.I)


# ---- inspection -----------------------------------------------------------------------------------------------------
def _stats(a, nodata=None):
    a = a.astype(np.float64).ravel()
    ok = np.isfinite(a) & (a != 0)
    if nodata is not None and np.isfinite(nodata):
        ok &= a != nodata
    v = a[ok]
    if not v.size:
        return "no data"
    q = np.percentile(v, [0, 1, 50, 99, 100])
    return f"zero/nodata {1 - v.size / a.size:.1%}; min/p1/median/p99/max " + " / ".join(f"{x:.4g}" for x in q)


def describe(p, log, rel):
    import rasterio
    try:
        d = rasterio.open(p)
    except Exception as e:
        log(f"\n  --- {rel(p)}: not readable as a raster ({e.__class__.__name__}: {str(e)[:120]})")
        return False
    with d:
        log(f"\n  --- {rel(p)}")
        log(f"    {d.count} band(s) {d.dtypes[0]}, {d.height} x {d.width} px, nodata {d.nodata}, driver {d.driver}")
        if any(d.descriptions):
            log(f"    descriptions {d.descriptions}")
        log(f"    crs {d.crs}, transform {tuple(round(v, 6) for v in tuple(d.transform)[:6])}, "
            f"rpcs {'yes' if d.rpcs else 'no'}, gcps {len(d.gcps[0]) if d.gcps and d.gcps[0] else 0}")
        if d.rpcs:
            r = d.rpcs
            log(f"    rpc offsets: line {r.line_off}, samp {r.samp_off}, lat {r.lat_off}, lon {r.long_off}, "
                f"height {r.height_off}")
        try:
            spaces = [None] + [ns for ns in d.tag_namespaces() if ns]
        except Exception:
            spaces = [None]
        for ns in spaces:
            try:
                tags = d.tags(ns=ns) if ns else d.tags()
            except Exception:
                continue
            for k, v in list(tags.items())[:40]:
                log(f"    tag{'[' + ns + ']' if ns else ''} {k} = {str(v)[:200]}")
        step = max(1, min(d.height, d.width) // 1024)
        for i in range(1, min(d.count, 9) + 1):
            for k, v in list(d.tags(i).items())[:20]:
                log(f"    band {i} tag {k} = {str(v)[:200]}")
            a = d.read(i, out_shape=(max(1, d.height // step), max(1, d.width // step)))
            log(f"    band {i} values (every {step}th row and column): {_stats(a, d.nodata)}")
    return True


def inspect(files, log, rel):
    log(f"{len(files)} files:")
    for p in files:
        log(f"  {p.stat().st_size / 1e6:10.3f} MB  {rel(p)}")
    for p in files:
        if p.suffix.lower() in META_EXT and p.stat().st_size < 20e6:
            lines = p.read_text("utf-8", "replace").splitlines()
            hits = [l.strip() for l in lines if KEYS.search(l)]
            log(f"\n  --- {rel(p)}: {len(lines)} lines, {len(hits)} with calibration, time, geometry or band keys")
            for l in hits[:250]:
                log("    " + l[:240])
            if len(hits) > 250:
                log(f"    ... {len(hits) - 250} more")
    rasters = [p for p in files if p.suffix.lower() in RASTER_EXT and describe(p, log, rel)]
    log(f"\n{len(rasters)} rasters readable")
    return rasters


# ---- images: which files make one image, which file is which band -------------------------------------------------
def band_number(text):
    for rx in BAND_PATTERNS:
        m = rx.findall(text)
        if m:
            return int(m[-1])
    tokens = [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]
    best = None
    for i in range(len(tokens)):
        for j in (3, 2, 1):
            w = "".join(tokens[i:i + j])
            if w in BAND_WORDS and (best is None or j > best[1]):
                best = (BAND_WORDS[w], j)
    return best[0] if best else None


def assign_bands(ps, offset):
    """{band: (file, index in the file)} for B01-B07, and a note on how they were found; (None, why) if not."""
    import rasterio
    multi, single, notes = [], {}, []
    for p in ps:
        with rasterio.open(p) as d:
            n, desc = d.count, d.descriptions
        if n >= 7:
            multi.append((p, n, desc))
        elif n == 1:
            b = band_number(_stem(p.name))
            if b is None:
                continue
            if b in single:
                notes.append(f"two files for band {b}: kept {single[b].name}")
                continue
            single[b] = p
    off = offset or 0
    if single and all((b + off) in single for b in BANDS):
        if offset is None and 0 not in single and 8 in single:
            notes.append("files numbered 1-8 without 0: 1-7 taken as blue..NIR; if 1 is PAN, use --band-offset 1")
        notes.insert(0, "one file per band" + (f", band b read from file band b+{off}" if off else ""))
        return {b: (single[b + off], 1) for b in BANDS}, "; ".join(notes)
    if multi:
        p, n, desc = multi[0]
        by_desc = {}
        for i, s in enumerate(desc or (), 1):
            b = band_number(s) if s else None
            if b is not None:
                by_desc.setdefault(b, i)
        if all(b in by_desc for b in BANDS):
            return {b: (p, by_desc[b]) for b in BANDS}, f"bands of {p.name} by their descriptions"
        if offset is not None:
            first = 1 - offset
        elif n == 8:
            first = 0
        elif n == 7:
            first = 1
        else:
            return None, f"{p.name} has {n} bands and no band descriptions: give --band-offset"
        idx = {b: b - first + 1 for b in BANDS}
        if any(not 1 <= i <= n for i in idx.values()):
            return None, f"{p.name}: {n} bands do not fit --band-offset {offset}"
        what = "PAN first, then blue..NIR" if first == 0 else "blue..NIR"
        return {b: (p, idx[b]) for b in BANDS}, f"bands of {p.name} by position ({n} bands: {what}, assumed)"
    return None, f"band files found: {sorted(single)}" if single else "no band files recognised"


def product_meta(ps, files, key, level=""):
    """Metadata files of an image: those whose path names the same acquisition (and processing level, if named),
    and those naming none that sit next to its rasters (or one folder up from an IMG_DATA-like folder)."""
    folder = Path(os.path.commonpath([str(p.parent) for p in ps]))
    near = {folder} | ({folder.parent} if folder.name.upper() in ("IMG_DATA", "DATA", "IMAGES", "BANDS") else set())
    out = []
    for m in files:
        if m.suffix.lower() not in META_EXT:
            continue
        ks = KEY_RE.findall(str(m))
        lv = re.findall(r"IMH\d\d_(\w\w)ST_", str(m))
        same = ks and f"{ks[-1][0]}_{ks[-1][1]}" == key and (not lv or not level or lv[-1] == level)
        if same or (not ks and m.parent in near):
            out.append(m)
    return out


def group_images(rasters, files, band_offset, log):
    import rasterio
    groups = {}
    for p in rasters:
        keys = KEY_RE.findall(str(p))
        key = f"{keys[-1][0]}_{keys[-1][1]}" if keys else p.parent.name
        level = re.findall(r"IMH\d\d_(\w\w)ST_", str(p))
        chip = CHIP_RE.search(p.name)
        groups.setdefault((key, level[-1] if level else "", chip.group(1).lower() if chip else ""), []).append(p)
    images = []
    for (key, level, chip), ps in sorted(groups.items()):
        name = key + (f"_{level}" if level and level != "1B" else "") + (f"_{chip}" if chip else "")
        bands, note = assign_bands(ps, band_offset)
        if bands is None:
            log(f"{name}: {note}; skipped")
            continue
        m = re.match(r"(IMH\d\d)_(\d{8}T\d{6})$", key)
        sat = m.group(1) if m else None
        start = dt.datetime.strptime(m.group(2), "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc) if m else None
        meta = product_meta(ps, files, key, level)
        with rasterio.open(bands[REF][0]) as d:
            H, W = d.height, d.width
        img = dict(name=name, key=key, chip=chip, sat=sat, start=start, bands=bands, note=note, meta=meta,
                   full_shape=(H, W))
        log(f"{name}: {H} x {W} px; {note}" + (f"; metadata: {', '.join(x.name for x in meta)}" if meta
                                              else "; no metadata file"))
        if max(H, W) > 1.25 * CHIP:
            for r0 in range(0, H, CHIP):
                for c0 in range(0, W, CHIP):
                    images.append(dict(img, name=f"{name}_r{r0 // CHIP}c{c0 // CHIP}",
                                       window=(r0, c0, min(CHIP, H - r0), min(CHIP, W - c0))))
            log(f"  processed in {math.ceil(H / CHIP) * math.ceil(W / CHIP)} chips of {CHIP} x {CHIP} px")
        else:
            images.append(dict(img, window=None))
    return images


# ---- metadata (ground L1B XML, as in the L1B test) -----------------------------------------------------------------
def _local(tag):
    return tag.rsplit("}", 1)[-1]


def metadata(xml):
    md = dict(gain={}, offset={})
    try:
        root = ET.parse(xml).getroot()
    except Exception:
        return md
    for e in root.iter():
        t = _local(e.tag)
        try:
            if t == "Calibration_Gains" and e.get("Band_ID") is not None:
                b = int(e.get("Band_ID"))
                for c in e:
                    if _local(c.tag) == "GAIN":
                        md["gain"][b] = float(c.text)
                    elif _local(c.tag) == "OFFSET":
                        md["offset"][b] = float(c.text)
            elif t == "SOLAR_ELEVATION_ANGLE" and "sun_elevation" not in md:
                md["sun_elevation"] = float(e.text)
            elif t == "PRODUCT_SENSING_START_TIME" and "start" not in md:
                md["start"] = dt.datetime.fromisoformat(e.text.strip().replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
    return md


def unpack_serco(zpath, dst):
    bands, xml = {}, None
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            m = re.search(r"\.B(\d\d)\.tif$", n)
            if m and "IMG_DATA" in n:
                bands[int(m.group(1))] = Path(z.extract(n, dst))
            elif n.endswith(".xml") and "/" not in n.strip("/"):
                xml = Path(z.extract(n, dst))
    return bands, xml


# ---- sun -----------------------------------------------------------------------------------------------------------
def earth_sun_d(t):
    return 1 - 0.01672 * math.cos(math.radians(0.9856 * (t.timetuple().tm_yday - 4)))


def sun_elevation(t, lat, lon):
    """Solar elevation (deg) at time t (UTC) and lat, lon (deg): NOAA's approximation, about 0.1 deg."""
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha = math.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cz))))


def u_factor(t, elevation):
    d = earth_sun_d(t)
    return d * d / math.sin(math.radians(elevation))


# ---- georeferencing ------------------------------------------------------------------------------------------------
class Georef:
    """Image <-> lon/lat from a projected grid, GDAL RPCs or GCPs of the red band (kind None if none); rows and
    columns are pixel indices of the chip (r0, c0 its corner in the image)."""

    def __init__(self, d, r0=0, c0=0):
        self.kind, self.r0, self.c0 = None, r0, c0
        try:
            from rasterio.transform import RPCTransformer, GCPTransformer
        except Exception:
            RPCTransformer = GCPTransformer = None
        try:
            if d.crs and not d.transform.is_identity:
                self.kind, self.T, self.crs = "grid", d.transform, d.crs
            elif d.rpcs and RPCTransformer:
                self.kind, self.t, self.z = "rpc", RPCTransformer(d.rpcs), float(d.rpcs.height_off or 0)
            elif d.gcps and d.gcps[0] and GCPTransformer:
                self.kind, self.t, self.z, self.gcrs = "gcps", GCPTransformer(d.gcps[0]), 0.0, d.gcps[1]
        except Exception:
            self.kind = None

    def lonlat(self, rows, cols):
        from rasterio.warp import transform as warp_xy
        rows = np.atleast_1d(rows).astype(float) + self.r0
        cols = np.atleast_1d(cols).astype(float) + self.c0
        if self.kind == "grid":
            x = self.T.c + (cols + 0.5) * self.T.a + (rows + 0.5) * self.T.b
            y = self.T.f + (cols + 0.5) * self.T.d + (rows + 0.5) * self.T.e
            lon, lat = warp_xy(self.crs, "EPSG:4326", x.tolist(), y.tolist())
        else:
            x, y = self.t.xy(rows.tolist(), cols.tolist(), zs=[self.z] * len(rows))
            lon, lat = (x, y) if self.kind == "rpc" else warp_xy(self.gcrs, "EPSG:4326", list(x), list(y))
        return np.asarray(lon, float), np.asarray(lat, float)

    def rowcol(self, lon, lat):
        from rasterio.warp import transform as warp_xy
        lon, lat = np.atleast_1d(lon).astype(float), np.atleast_1d(lat).astype(float)
        if self.kind == "grid":
            x, y = warp_xy("EPSG:4326", self.crs, lon.tolist(), lat.tolist())
            c, r = ~self.T * (np.asarray(x), np.asarray(y))
        else:
            if self.kind == "gcps":
                lon, lat = (np.asarray(v) for v in warp_xy("EPSG:4326", self.gcrs, lon.tolist(), lat.tolist()))
            r, c = self.t.rowcol(list(lon), list(lat), zs=[self.z] * len(lon), op=lambda v: v)
        return np.asarray(r, float) - 0.5 - self.r0, np.asarray(c, float) - 0.5 - self.c0

    def pixel_m2(self):
        if self.kind == "grid" and self.crs.is_projected:
            return abs(self.T.a * self.T.e - self.T.b * self.T.d)
        return PIX_M2


# ---- reading and converting ----------------------------------------------------------------------------------------
def upsample2(a):
    """Bilinear x2 of a half-resolution band, aligned at the top-left corner (as the ground L1B red edge)."""
    def one(x, axis):
        x = np.moveaxis(x, axis, 0)
        prev = np.concatenate([x[:1], x[:-1]], 0)
        nxt = np.concatenate([x[1:], x[-1:]], 0)
        out = np.empty((2 * x.shape[0],) + x.shape[1:], np.float32)
        out[0::2] = 0.75 * x + 0.25 * prev
        out[1::2] = 0.75 * x + 0.25 * nxt
        return np.moveaxis(out, 0, axis)
    return one(one(a.astype(np.float32), 0), 1)


def read_bands(img):
    """The seven bands of the image or chip as stored ({band: array}), their nodata values, and the georeferencing."""
    import rasterio
    from rasterio.windows import Window
    from rasterio.windows import transform as win_transform
    FH, FW = img["full_shape"]
    r0, c0, h, w = img["window"] or (0, 0, FH, FW)
    arrs, nodata, binned = {}, {}, []
    for b in BANDS:
        p, i = img["bands"][b]
        with rasterio.open(p) as d:
            if (d.height, d.width) == (FH, FW):
                arrs[b] = d.read(i, window=Window(c0, r0, w, h))
            elif abs(d.height - FH / 2) <= 8 and abs(d.width - FW / 2) <= 8:
                arrs[b] = d.read(i, window=Window(c0 // 2, r0 // 2, (w + 1) // 2, (h + 1) // 2), boundless=True,
                                 fill_value=0)
                binned.append(NAMES[b - 1])
            else:
                raise ValueError(f"band {NAMES[b - 1]} is {d.height} x {d.width}, red is {FH} x {FW}")
            nodata[b] = d.nodata
            if b == REF:
                img["georef"] = Georef(d, r0, c0)
                T = win_transform(Window(c0, r0, w, h), d.transform) if d.crs else d.transform
                img["profile"] = dict(driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs=d.crs,
                                      transform=T, nodata=NODATA_OUT, compress="deflate")
                img["rpcs"] = None
                if d.rpcs and not d.crs:
                    try:
                        from rasterio.rpc import RPC
                        r = d.rpcs.to_dict()
                        r.update(line_off=r["line_off"] - r0, samp_off=r["samp_off"] - c0)
                        img["rpcs"] = RPC(**r)
                    except Exception:
                        pass
    img["shape"], img["binned"], img["dtype"] = (h, w), binned, str(arrs[REF].dtype)
    return arrs, nodata


def valid_of(a, nodata):
    v = np.isfinite(a) & (a != 0) if np.issubdtype(a.dtype, np.floating) else a != 0
    if nodata is not None and np.isfinite(nodata) and nodata != 0:
        v &= a != nodata
    return v


def sample_values(a, v, n=200_000):
    x = a[v]
    if x.size > n:
        x = x[:: x.size // n]
    return x.astype(np.float64)


def calibration(img, arrs, nodata, ground, force=None):
    """How the stored values become radiance: (kind, gains, offsets, note)."""
    md = {}
    for m in img["meta"]:
        if m.suffix.lower() == ".xml":
            got = metadata(m)
            if all(b in got["gain"] for b in BANDS):
                md = got
                break
            if not md and ("start" in got or "sun_elevation" in got):
                md = got
    img["md"] = md
    if md.get("gain") and all(b in md["gain"] for b in BANDS) and force in (None, "metadata"):
        return "metadata", md["gain"], md["offset"], "gains and offsets of the image's own metadata"
    a = arrs[REF]
    v = sample_values(a, valid_of(a, nodata[REF]))
    med, p99, mx = (float(np.median(v)), float(np.percentile(v, 99)), float(v.max())) if v.size else (0, 0, 0)
    floating = np.issubdtype(a.dtype, np.floating)
    if force == "reflectance" or (force is None and floating and 0.003 < med < 1.5 and p99 < 3):
        return "reflectance", None, None, f"values already look like reflectance (red median {med:.3g})"
    if force == "radiance" or (force is None and floating and 2 < med < 400):
        return "radiance", None, None, f"values read as radiance in W m-2 sr-1 um-1 (red median {med:.3g})"
    if force in (None, "dn") and not floating and mx <= 4095 and ground and ground.get("gain"):
        sat = img["sat"]
        if sat in ground["gain"]:
            g, o, src = ground["gain"][sat], ground["offset"][sat], f"ground L1B of {sat}"
        else:
            g = {b: float(np.median([ground["gain"][s][b] for s in ground["gain"]])) for b in BANDS}
            o = {b: float(np.median([ground["offset"][s][b] for s in ground["offset"]])) for b in BANDS}
            src = f"median of the ground L1B of {', '.join(sorted(ground['gain']))} ({sat} not among them)"
        return "dn, gains borrowed", g, o, (f"12-bit DN (red median {med:.0f}, max {mx:.0f}) and no gains in the "
                                            f"image: gains and offsets of the {src}")
    if not (ground and ground.get("pct")):
        raise ValueError(f"values not recognised (type {a.dtype}, red median {med:.4g}, max {mx:.4g}) and no ground "
                         f"L1B to compare with: give --calibration")
    return "unknown", None, None, (f"values not recognised (type {a.dtype}, red median {med:.4g}, max {mx:.4g}): "
                                   f"stretched to the percentiles of the ground L1B, for a look only")


def to_reflectance(img, arrs, nodata, cal, ground, sun_latlon):
    """(7, H, W) float32 TOA reflectance on the full grid, per-band validity, and the sun terms used."""
    kind, G, O, _ = cal
    H, W = img["shape"]
    start = img["start"] or img["md"].get("start")
    elev, src = img["md"].get("sun_elevation"), "metadata"
    lat, lon = sun_latlon
    if img["georef"].kind:
        lon_c, lat_c = img["georef"].lonlat([H / 2], [W / 2])
        lat, lon = float(lat_c[0]), float(lon_c[0])
    if elev is None and start is not None:
        elev = sun_elevation(start, lat, lon)
        src = ("computed at the image centre" if img["georef"].kind
               else f"computed at {lat:.2f} N {lon:.2f} E (the image has no georeferencing)")
    u = u_factor(start, elev) if (start is not None and elev is not None) else 1.0
    if start is None and elev is None:
        src = "no date in the name or metadata: U = 1"
    refl = np.zeros((7, H, W), np.float32)
    valid = np.zeros((7, H, W), bool)
    for k, b in enumerate(BANDS):
        a = arrs[b]
        v = valid_of(a, nodata[b])
        x = a.astype(np.float32)
        if kind in ("metadata", "dn, gains borrowed"):
            x = np.float32(math.pi * u / ESUN[b] * G[b]) * (x - 1.0) + np.float32(math.pi * u / ESUN[b] * O[b])
        elif kind == "radiance":
            x = x * np.float32(math.pi * u / ESUN[b])
        elif kind == "unknown":
            s = sample_values(a, v)
            lo, hi = np.percentile(s, [2, 98]) if s.size else (0, 1)
            glo, ghi = ground["pct"][b][0], ground["pct"][b][2]
            x = (x - np.float32(lo)) * np.float32((ghi - glo) / max(hi - lo, 1e-9)) + np.float32(glo)
        x = np.where(v, np.maximum(x, np.float32(1e-4)), np.float32(0))
        if x.shape != (H, W):
            x = upsample2(x)[:H, :W]
            v = upsample2(v.astype(np.float32))[:H, :W] > 0.999
            x[~v] = 0
        refl[k], valid[k] = x, v
    return refl, valid, dict(u=u, sun_elevation=elev, sun_source=src, lat=lat, lon=lon)


# ---- band offsets ---------------------------------------------------------------------------------------------------
def grad(a):
    a = np.nan_to_num(a.astype(np.float32))
    return np.hypot(ndimage.sobel(a, 0), ndimage.sobel(a, 1))


def phase_shift(a, b):
    """(dy, dx, peak) with a(r, c) ~ b(r + dy, c + dx); peak: height of the phase-correlation peak (0-1)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    A = np.fft.fft2((a - a.mean()) * win)
    B = np.fft.fft2((b - b.mean()) * win)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R).real
    i, j = np.unravel_index(int(np.argmax(r)), r.shape)
    n0, n1 = r.shape

    def sub(m, c, p):
        d = m - 2 * c + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    si = i + sub(r[(i - 1) % n0, j], r[i, j], r[(i + 1) % n0, j])
    sj = j + sub(r[i, (j - 1) % n1], r[i, j], r[i, (j + 1) % n1])
    si = si - n0 if si > n0 / 2 else si
    sj = sj - n1 if sj > n1 / 2 else sj
    return -si, -sj, float(r[i, j])


def _down(a, v, f):
    H, W = a.shape[0] // f * f, a.shape[1] // f * f
    x = np.where(v, a, np.nan)[:H, :W].reshape(H // f, f, W // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(x, axis=(1, 3))
        fill = np.nanmedian(m) if np.isfinite(m).any() else 0.0
    return np.where(np.isfinite(m), m, fill)


def coarse_offset(a, b, va, vb, f=4, n_max=1024):
    """Offset of b against a over the central part of the image at 1/f resolution (finds large offsets)."""
    A, B = _down(a, va, f), _down(b, vb, f)
    n = min(A.shape[0], A.shape[1], n_max)
    r0, c0 = (A.shape[0] - n) // 2, (A.shape[1] - n) // 2
    dy, dx, p = phase_shift(grad(A[r0:r0 + n, c0:c0 + n]), grad(B[r0:r0 + n, c0:c0 + n]))
    return dy * f, dx * f, p


def window_offsets(a, b, va, vb, cy=0.0, cx=0.0, size=None, grid=None, min_peak=0.05):
    """Offsets of band b against band a on a grid of windows (gradients of each window), searched around (cy, cx)."""
    H, W = a.shape
    size = size or (512 if min(H, W) >= 1200 else 256 if min(H, W) >= 300 else 128)
    g = grid or max(3, min(7, int(min(H, W) // 1024) + 2))
    iy, ix = int(round(cy)), int(round(cx))
    m = 16 + max(abs(iy), abs(ix))
    rows = []
    ys = np.linspace(m, H - size - m, g) if H - size - 2 * m > 0 else [max(0, (H - size) // 2)]
    xs = np.linspace(m, W - size - m, g) if W - size - 2 * m > 0 else [max(0, (W - size) // 2)]
    for r0 in ys:
        for c0 in xs:
            r0, c0 = int(r0), int(c0)
            r1, c1 = r0 + iy, c0 + ix
            if min(r0, c0, r1, c1) < 0 or max(r0, r1) + size > H or max(c0, c1) + size > W:
                continue
            if va[r0:r0 + size, c0:c0 + size].mean() < 0.98 or vb[r1:r1 + size, c1:c1 + size].mean() < 0.98:
                continue
            dy, dx, p = phase_shift(grad(a[r0:r0 + size, c0:c0 + size]), grad(b[r1:r1 + size, c1:c1 + size]))
            rows.append(dict(row=r0 + size / 2, col=c0 + size / 2, dy=iy + dy, dx=ix + dx, peak=p,
                             used=bool(p >= min_peak)))
    return rows


def fit_offsets(rows):
    R = [r for r in rows if r["used"]]
    out = dict(n_windows=len(rows), n_used=len(R))
    if len(R) < 3:
        return dict(out, dy=np.nan, dx=np.nan, model="none", score=0.0)
    y = np.array([[r["dy"], r["dx"]] for r in R])
    P = np.array([[1.0, r["row"], r["col"]] for r in R])
    t = np.median(y, 0)
    spread = 1.4826 * np.median(np.abs(y - t), 0)
    keep = np.all(np.abs(y - t) <= np.maximum(3 * spread, 1.0), axis=1)
    t = np.median(y[keep], 0)
    res_t = float(np.sqrt(np.mean(np.sum((y[keep] - t) ** 2, 1))))
    coef, res_a = None, np.nan
    if keep.sum() >= 6:
        coef = np.linalg.lstsq(P[keep], y[keep], rcond=None)[0]
        res_a = float(np.sqrt(np.mean(np.sum((y[keep] - P[keep] @ coef) ** 2, 1))))
    model = "affine" if (coef is not None and res_t > 0.5 and res_a < 0.6 * res_t) else "translation"
    pk = float(np.median([r["peak"] for r in R]))
    return dict(out, dy=float(t[0]), dx=float(t[1]), kept=int(keep.sum()), spread_y=float(spread[0]),
                spread_x=float(spread[1]), res_translation=res_t, res_affine=res_a, model=model,
                coef=None if coef is None else coef.tolist(), peak_median=pk, score=keep.sum() * pk)


def measure_offsets(refl, valid, coarse=True, tag="", size=None, grid=None):
    """Offsets of every band against red: ({band: fit}, window rows). Windows are searched around no offset (512 px
    windows see offsets up to about 100 px); around the offset of the coarse search too when that is larger than
    48 px or the first search fails, keeping the better-supported result."""
    fits, rows = {}, []
    for k, b in enumerate(BANDS):
        if b == REF:
            continue
        w = window_offsets(refl[K0], refl[k], valid[K0], valid[k], 0.0, 0.0, size, grid)
        f = fit_offsets(w)
        if f["n_used"] < 3 and size is None and min(refl.shape[1:]) >= 300:
            w = window_offsets(refl[K0], refl[k], valid[K0], valid[k], 0.0, 0.0, 256, (grid or 3) + 2)
            f = fit_offsets(w)
        cy = cx = 0.0
        cp = np.nan
        if coarse:
            cy, cx, cp = coarse_offset(refl[K0], refl[k], valid[K0], valid[k])
            if cp >= 0.03 and (math.hypot(cy, cx) > 48 or f["n_used"] < 3):
                w2 = window_offsets(refl[K0], refl[k], valid[K0], valid[k], cy, cx, size, grid)
                f2 = fit_offsets(w2)
                if f2["score"] > f["score"]:
                    f, w = f2, w2
        f.update(coarse_dy=cy, coarse_dx=cx, coarse_peak=cp)
        fits[b] = f
        rows += [dict(r, band=NAMES[k], stage=tag) for r in w]
    return fits, rows


def register(refl, valid, fits, integer=False, true_shifts=None):
    """Bands moved onto red, by translation (or affine, when it fits much better) from the fits; integer: whole
    pixels only (array slicing, nearly free on board). true_shifts {band: (dy, dx)} replaces the fits (control)."""
    out = np.zeros_like(refl)
    ok = valid.all(0)
    out[K0] = refl[K0]
    for k, b in enumerate(BANDS):
        if b == REF:
            continue
        v = valid[k].astype(np.float32)
        f = dict(model="translation", dy=true_shifts[b][0], dx=true_shifts[b][1]) if true_shifts else fits[b]
        if f["model"] == "none" or not np.isfinite(f["dy"]):
            out[k], vk = refl[k], valid[k]
        elif f["model"] == "affine" and not integer:
            c = np.asarray(f["coef"])
            M = np.array([[1 + c[1, 0], c[2, 0]], [c[1, 1], 1 + c[2, 1]]])
            off = np.array([c[0, 0], c[0, 1]])
            out[k] = ndimage.affine_transform(refl[k], M, off, order=1, mode="constant", cval=0.0)
            vk = ndimage.affine_transform(v, M, off, order=1, mode="constant", cval=0.0) > 0.999
        elif integer:
            dy, dx = int(round(f["dy"])), int(round(f["dx"]))
            out[k] = shift_whole(refl[k], dy, dx)
            vk = shift_whole(valid[k], dy, dx, False)
        else:
            out[k] = ndimage.shift(refl[k], (-f["dy"], -f["dx"]), order=1, mode="constant", cval=0.0)
            vk = ndimage.shift(v, (-f["dy"], -f["dx"]), order=1, mode="constant", cval=0.0) > 0.999
        ok &= vk
    out[:, ~ok] = 0
    return out, np.broadcast_to(ok, valid.shape).copy()


def shift_whole(a, dy, dx, fill=0):
    """out(r, c) = a(r + dy, c + dx) for whole-pixel dy, dx: array slicing, as the application would do it."""
    out = np.full_like(a, fill)
    H, W = a.shape
    r0, r1, c0, c1 = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = a[r0 + dy:r1 + dy, c0 + dx:c1 + dx]
    return out


def put_offsets(refl, valid, shifts):
    """Bands moved by the given offsets {band: (dy, dx)}: band content at (r, c) goes to (r + dy, c + dx)."""
    out, v = refl.copy(), valid.copy()
    for k, b in enumerate(BANDS):
        if b in shifts:
            out[k] = ndimage.shift(refl[k], shifts[b], order=1, mode="constant", cval=0.0)
            v[k] = ndimage.shift(valid[k].astype(np.float32), shifts[b], order=1, mode="constant", cval=0.0) > 0.999
            out[k][~v[k]] = 0
    return out, v


def common(refl, valid):
    """The image as the network gets it: no data wherever a band has none."""
    x = refl.copy()
    x[:, ~valid.all(0)] = 0
    return x


# ---- the network ---------------------------------------------------------------------------------------------------
class Network:
    """The delivered IR on the CPU, with the delivered normalisation (model_input.json)."""

    def __init__(self, xml, settings):
        try:
            import openvino as ov
            core = ov.Core()
        except Exception:
            from openvino.runtime import Core
            core = Core()
        self.compiled = core.compile_model(core.read_model(str(xml)), "CPU")
        self.request = self.compiled.create_infer_request()
        self.out = self.compiled.output(0)
        self.shape = tuple(int(v) for v in self.compiled.input(0).shape)
        self.mean = np.asarray(settings["mean"], np.float32)[:, None, None]
        self.std = np.asarray(settings["std"], np.float32)[:, None, None]
        self.clip = float(settings.get("clip", 1.0))

    def classify(self, stack):
        _, C, T, _ = self.shape
        H, W = stack.shape[1:]
        out = np.full((H, W), NODATA_OUT, np.uint8)
        for r0 in range(0, H, T):
            h = min(T, H - r0)
            block = stack[:, r0:r0 + h]
            nod = (block == 0).all(0)
            for c0 in range(0, W, T):
                w = min(T, W - c0)
                x = np.zeros((C, T, T), np.float32)
                x[:, :h, :w] = block[:, :, c0:c0 + w]
                empty = np.ones((T, T), bool)
                empty[:h, :w] = nod[:, c0:c0 + w]
                if empty.all():
                    continue
                x = (np.clip(x, 0.0, self.clip) - self.mean) / self.std
                x[:, empty] = 0.0
                y = np.asarray(self.request.infer({0: x[None]})[self.out])[0]
                cls = y.argmax(0).astype(np.uint8)
                cls[empty] = NODATA_OUT
                out[r0:r0 + h, c0:c0 + w] = cls[:h, :w]
        return out


def _search(root, pattern):
    for base in ("deliveries", "argos_app", "models", "."):
        hits = [p for p in glob.glob(f"{root}/{base}/**/{pattern}", recursive=True) if ".ipynb_checkpoints" not in p]
        if hits:
            return hits
    return []


def load_network(root, model=None, settings=None, log=print):
    if model:
        xml = Path(model)
    else:
        xmls = _search(root, "burnscar_pynas_r2f4.xml")
        if not xmls:
            raise SystemExit("burnscar_pynas_r2f4.xml not found under the repository: give it with --model")
        xml = Path(sorted(xmls, key=lambda p: ("L1C" not in p, len(p)))[0])

    def find(o):
        if isinstance(o, dict):
            if "mean" in o and "std" in o:
                return o
            for k in sorted(o, key=lambda k: "L1C" not in str(k)):
                r = find(o[k])
                if r:
                    return r
        return None
    if settings:
        sp, st = Path(settings), find(json.load(open(settings)))
    else:
        sp = st = None
        for p in sorted(_search(root, "model_input.json"), key=lambda p: ("L1C" not in p, len(p))):
            st = find(json.load(open(p)))
            if st:
                sp = Path(p)
                break
    if not st:
        raise SystemExit("no model_input.json with mean and std under the repository: give it with --settings")
    log(f"model {xml}\nnormalisation {sp}: clip {st.get('clip')}, mean {np.round(st['mean'], 4).tolist()}, "
        f"std {np.round(st['std'], 4).tolist()}")
    return Network(xml, st)


# ---- maps ----------------------------------------------------------------------------------------------------------
def map_stats(m, px_m2, prefix):
    ok = m != NODATA_OUT
    n = int(ok.sum())
    burn = np.isin(m, BURN)
    lab, k = ndimage.label(burn, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:] * px_m2 / 1e4 if k else np.zeros(0)
    big = sizes[sizes >= MMU_HA]
    out = {f"{prefix}_burn_ha": float(burn.sum() * px_m2 / 1e4), f"{prefix}_scars": int(big.size),
           f"{prefix}_scars_ha": float(big.sum()), f"{prefix}_largest_scar_ha": float(sizes.max()) if k else 0.0}
    for i, c in enumerate(CLASSES):
        out[f"{prefix}_share_{c}"] = float((m == i).sum() / n) if n else np.nan
    return out


def agreement(ref, test):
    ok = (ref != NODATA_OUT) & (test != NODATA_OUT)
    a, b = np.isin(ref, BURN) & ok, np.isin(test, BURN) & ok
    inter, union = int((a & b).sum()), int((a | b).sum())
    return dict(same_class=float((ref[ok] == test[ok]).mean()) if ok.any() else np.nan,
                burn_iou=inter / union if union else np.nan, burn_inter=inter, burn_union=union,
                burn_ref=int(a.sum()), burn_test=int(b.sum()))


def scars(m, px_m2, georef, name):
    burn = np.isin(m, BURN)
    lab, k = ndimage.label(burn, structure=np.ones((3, 3)))
    if not k:
        return []
    idx = np.arange(1, k + 1)
    area = np.asarray(ndimage.sum(burn, lab, idx)) * px_m2 / 1e4
    rows = []
    for i in idx[area >= MMU_HA]:
        r, c = ndimage.center_of_mass(lab == i)
        row = dict(image=name, scar=int(i), area_ha=round(float(area[i - 1]), 2), row=round(r, 1), col=round(c, 1))
        if georef.kind:
            lon, lat = georef.lonlat([r], [c])
            row.update(lon=round(float(lon[0]), 6), lat=round(float(lat[0]), 6))
        rows.append(row)
    return rows


def write_map(path, m, img):
    import rasterio
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path, "w", **img["profile"]) as d:
            d.write(m, 1)
            if img.get("rpcs") is not None:
                try:
                    d.rpcs = img["rpcs"]
                except Exception:
                    pass


# ---- spectra -------------------------------------------------------------------------------------------------------
def spectra(refl, ok, step=2):
    """Median reflectance of vegetation (NDVI > 0.6), of water (NIR < 0.04, NDWI > 0.3) and of all pixels."""
    x = refl[:, ::step, ::step]
    v = ok[::step, ::step]
    red, green, nir = x[2], x[1], x[6]
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
        ndwi = (green - nir) / (green + nir)
    out = {}
    for name, m in (("veg", v & (ndvi > 0.6)), ("water", v & (nir < 0.04) & (ndwi > 0.3)), ("all", v)):
        n = int(m.sum())
        out[f"{name}_n"] = n
        out[name] = [float(np.median(x[k][m])) if n >= 200 else np.nan for k in range(7)]
    return out


# ---- ground L1B: gains, percentiles and spectra --------------------------------------------------------------------
def ground_reference(serco, tmp, log):
    zips = sorted(Path(serco).glob("IMH*_1BST_*.zip")) if serco and Path(serco).is_dir() else []
    if not zips:
        log("no ground L1B found: gains cannot be borrowed and spectra are not compared")
        return {}
    import rasterio
    gains, offs, specs, pct = {}, {}, [], {b: [] for b in BANDS}
    for z in zips:
        sat = z.name[:5]
        d = Path(tmp, z.stem)
        bands, xml = unpack_serco(z, d)
        md = metadata(xml) if xml else dict(gain={})
        if not all(b in md["gain"] for b in BANDS) or "start" not in md:
            log(f"  {z.name}: no gains or no date in the metadata; skipped")
            shutil.rmtree(d, ignore_errors=True)
            continue
        gains.setdefault(sat, []).append(md["gain"])
        offs.setdefault(sat, []).append(md["offset"])
        u = u_factor(md["start"], md.get("sun_elevation") or sun_elevation(md["start"], *SICILY))
        with rasterio.open(bands[REF]) as r:
            shp = (r.height // 4, r.width // 4)
        x = np.zeros((7,) + shp, np.float32)
        for k, b in enumerate(BANDS):
            with rasterio.open(bands[b]) as r:
                dn = r.read(1, out_shape=shp).astype(np.float32)
            x[k] = np.where(dn > 0, np.float32(math.pi * u / ESUN[b]) * (md["gain"][b] * (dn - 1) + md["offset"][b]),
                            0)
        ok = (x > 0).all(0)
        s = spectra(x, ok, step=1)
        s["scene"] = sat + "_" + md["start"].strftime("%Y%m%dT%H%M%S")
        specs.append(s)
        for k, b in enumerate(BANDS):
            pct[b].append(np.percentile(x[k][ok], [2, 50, 98]))
        shutil.rmtree(d, ignore_errors=True)
    if not gains:
        return {}
    G = {s: {b: float(np.median([g[b] for g in v])) for b in BANDS} for s, v in gains.items()}
    O = {s: {b: float(np.median([g.get(b, 0.0) for g in v])) for b in BANDS} for s, v in offs.items()}
    for s, v in gains.items():
        spread = max(float(np.ptp([g[b] for g in v]) / np.median([g[b] for g in v])) for b in BANDS)
        log(f"  ground L1B {s}: {len(v)} acquisition(s); gains differ by up to {spread:.2%} between them")
    return dict(gain=G, offset=O, spectra=specs,
                pct={b: np.median(np.array(v), 0).tolist() for b, v in pct.items() if v})


# ---- quick looks ---------------------------------------------------------------------------------------------------
def _rgb(x, idx, ok):
    rgb = np.stack([x[i] for i in idx]).astype(np.float32)
    lims = [np.percentile(rgb[k][ok], [2, 98]) if ok.any() else (0, 1) for k in range(3)]
    out = np.stack([np.clip((rgb[k] - lims[k][0]) / max(lims[k][1] - lims[k][0], 1e-6), 0, 1) ** 0.9
                    for k in range(3)], -1)
    out[~ok] = 1.0
    return out


def _map_rgb(m):
    from matplotlib.colors import to_rgb
    out = np.ones(m.shape + (3,), np.float32)
    for i, c in enumerate(PALETTE):
        out[m == i] = to_rgb(c)
    return out


def quicklook(path, name, refl, reg, ok_d, ok_r, m_del, m_reg, fits, note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    H, W = reg.shape[1:]
    n = min(384, H, W)
    f = max(1, n // 4)
    burn = ndimage.uniform_filter(np.isin(m_reg, BURN).astype(np.float32), n)[::f, ::f]
    dens = burn * (1 - burn)                    # the zoom straddles a burn edge, where offsets show
    if dens.max() <= 0:
        dens = ndimage.uniform_filter(grad(reg[K0]) * ok_r, n)[::f, ::f]
    i, j = np.unravel_index(int(np.argmax(dens)), dens.shape)
    r0, c0 = int(np.clip(i * f - n // 2, 0, H - n)), int(np.clip(j * f - n // 2, 0, W - n))
    sl = (slice(r0, r0 + n), slice(c0, c0 + n))
    s = max(1, max(H, W) // 1200)
    try:
        fig, ax = plt.subplots(2, 4, figsize=(14, 7.8), layout="constrained")
    except TypeError:
        fig, ax = plt.subplots(2, 4, figsize=(14, 7.8), constrained_layout=True)
    ax[0, 0].imshow(_rgb(reg[:, ::s, ::s], (2, 1, 0), ok_r[::s, ::s]))
    ax[0, 0].add_patch(Rectangle((c0 / s, r0 / s), n / s, n / s, fill=False, ec="#d7191c", lw=1.2))
    ax[0, 0].set_title("registered, true colour (box: zoom)", fontsize=9)
    ax[0, 1].imshow(_rgb(refl[:, sl[0], sl[1]], (6, 2, 1), ok_d[sl]))
    ax[0, 1].set_title("zoom as delivered: NIR, red, green", fontsize=9)
    ax[0, 2].imshow(_rgb(reg[:, sl[0], sl[1]], (6, 2, 1), ok_r[sl]))
    ax[0, 2].set_title("zoom registered: NIR, red, green", fontsize=9)
    ax[0, 3].imshow(_rgb(reg[:, sl[0], sl[1]], (2, 1, 0), ok_r[sl]))
    ax[0, 3].set_title("zoom registered: true colour", fontsize=9)
    ax[1, 0].imshow(_map_rgb(m_reg[::s, ::s]), interpolation="nearest")
    ax[1, 0].set_title("map after registration", fontsize=9)
    ax[1, 1].imshow(_map_rgb(m_del[sl]), interpolation="nearest")
    ax[1, 1].set_title("zoom: map as delivered", fontsize=9)
    ax[1, 2].imshow(_map_rgb(m_reg[sl]), interpolation="nearest")
    ax[1, 2].set_title("zoom: map after registration", fontsize=9)
    txt = ["offset against red, px (rows / cols)"]
    for b in BANDS:
        if b == REF:
            continue
        f_ = fits[b]
        txt.append(f"{NAMES[b - 1]:>5}: {f_['dy']:+7.2f} / {f_['dx']:+7.2f}" if np.isfinite(f_["dy"])
                   else f"{NAMES[b - 1]:>5}: not measured")
    ax[1, 3].text(0, 1, "\n".join(txt), va="top", ha="left", family="monospace", fontsize=8,
                  transform=ax[1, 3].transAxes)
    ax[1, 3].legend(handles=[Patch(fc=c, ec="#808080", label=l) for c, l in zip(PALETTE, CLASSES)],
                    loc="lower left", fontsize=8, frameon=False, ncol=2)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    ax[1, 3].axis("off")
    fig.suptitle(f"{name}: {note}", fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---- EFFIS ---------------------------------------------------------------------------------------------------------
def effis_check(img, m, px_m2, effis, log):
    if not img["georef"].kind:
        return []
    try:
        import geopandas as gpd
        from matplotlib.path import Path as MPath
    except Exception as e:
        log(f"  EFFIS not checked ({e})")
        return []
    E = gpd.read_file(effis)
    E = E.to_crs(4326) if E.crs else E
    cols = {c.lower(): c for c in E.columns}
    dcol = next((cols[c] for c in cols if "date" in c), None)
    acol = next((cols[c] for c in ("area_ha", "area") if c in cols), None)
    icol = next((cols[c] for c in ("fire_id", "id", "objectid") if c in cols), None)
    H, W = m.shape
    lon, lat = img["georef"].lonlat([0, 0, H, H, H / 2], [0, W, 0, W, W / 2])
    E = E.cx[lon.min() - 0.02:lon.max() + 0.02, lat.min() - 0.02:lat.max() + 0.02]
    rows = []
    burn = np.isin(m, BURN)
    seen = (m != NODATA_OUT) & ~np.isin(m, (3, 4))
    for _, f in E.iterrows():
        mask = np.zeros((H, W), bool)
        for g in getattr(f.geometry, "geoms", [f.geometry]):
            x, y = np.asarray(g.exterior.coords.xy)
            r, c = img["georef"].rowcol(x, y)
            r0, r1 = int(max(0, np.floor(r.min()))), int(min(H, np.ceil(r.max()) + 1))
            c0, c1 = int(max(0, np.floor(c.min()))), int(min(W, np.ceil(c.max()) + 1))
            if r1 <= r0 or c1 <= c0:
                continue
            rr, cc = np.mgrid[r0:r1, c0:c1]
            mask[r0:r1, c0:c1] |= MPath(np.c_[c, r]).contains_points(np.c_[cc.ravel(), rr.ravel()]).reshape(rr.shape)
        if not mask.any():
            continue
        date = pd.to_datetime(f[dcol], errors="coerce") if dcol else pd.NaT
        rows.append(dict(image=img["name"], fire=f[icol] if icol else None,
                         fire_date=None if pd.isna(date) else str(date.date()),
                         days_before=None if (pd.isna(date) or img["start"] is None)
                         else (img["start"].date() - date.date()).days,
                         effis_ha=float(f[acol]) if acol else None, in_image_ha=float(mask.sum() * px_m2 / 1e4),
                         observed_share=float(seen[mask].mean()),
                         burn_inside_ha=float((burn & mask).sum() * px_m2 / 1e4)))
    return rows


# ---- one Loom image or chip ----------------------------------------------------------------------------------------
def process(img, net, ground, a, out, log):
    rec = dict(image=img["name"], sat=img["sat"], start=img["start"].isoformat() if img["start"] else None,
               bands_from=img["note"])
    t0 = time.perf_counter()
    arrs, nodata = read_bands(img)
    H, W = img["shape"]
    chips = H * W / CHIP ** 2
    rec.update(rows=H, cols=W, dtype=img["dtype"], red_edge_binned=",".join(img["binned"]) or "no",
               georef=img["georef"].kind or "none")
    cal = calibration(img, arrs, nodata, ground, a.calibration)
    rec.update(calibration=cal[0], calibration_note=cal[3])
    for b in BANDS:
        s = sample_values(arrs[b], valid_of(arrs[b], nodata[b]))
        rec[f"stored_p50_{NAMES[b - 1]}"] = float(np.median(s)) if s.size else np.nan
    refl, valid, sun = to_reflectance(img, arrs, nodata, cal, ground, a.sun_latlon)
    del arrs
    rec.update(sun, read_convert_s_per_chip=(time.perf_counter() - t0) / chips)
    log(f"  {H} x {W} px, {img['dtype']}, red edge binned: {rec['red_edge_binned']}, georeferencing: {rec['georef']}")
    log(f"  calibration: {cal[3]}")
    log(f"  sun elevation {sun['sun_elevation']:.2f} deg ({sun['sun_source']}), U {sun['u']:.4f}"
        if sun["sun_elevation"] is not None else f"  sun: {sun['sun_source']}")
    t1 = time.perf_counter()
    fits, wrows = measure_offsets(refl, valid, coarse=True, tag="as delivered")
    t_meas = time.perf_counter() - t1
    t1 = time.perf_counter()
    reg, vreg = register(refl, valid, fits)
    t_reg = time.perf_counter() - t1
    after, wrows2 = measure_offsets(reg, vreg, coarse=False, tag="after registration")
    rec.update(offsets_s_per_chip=t_meas / chips, register_s_per_chip=t_reg / chips)
    orows = []
    for b in BANDS:
        if b == REF:
            continue
        f, g = fits[b], after[b]
        mag = math.hypot(f["dy"], f["dx"]) if np.isfinite(f["dy"]) else np.nan
        orows.append(dict(image=img["name"], band=NAMES[b - 1], dy=f["dy"], dx=f["dx"], offset_px=mag,
                          windows=f["n_windows"], used=f["n_used"], kept=f.get("kept"),
                          spread_y=f.get("spread_y"), spread_x=f.get("spread_x"),
                          res_translation=f.get("res_translation"), res_affine=f.get("res_affine"),
                          model=f["model"], peak_median=f.get("peak_median"),
                          coarse_dy=f["coarse_dy"], coarse_dx=f["coarse_dx"], coarse_peak=f["coarse_peak"],
                          after_dy=g["dy"], after_dx=g["dx"],
                          after_px=math.hypot(g["dy"], g["dx"]) if np.isfinite(g["dy"]) else np.nan,
                          after_spread=max(g.get("spread_y", np.nan), g.get("spread_x", np.nan))))
        log(f"  {NAMES[b - 1]:>5}: {f['dy']:+8.2f} / {f['dx']:+8.2f} px ({mag:6.2f}; {f['n_used']}/{f['n_windows']} "
            f"windows, spread {max(f.get('spread_y', np.nan), f.get('spread_x', np.nan)):.2f}, {f['model']}) "
            f"-> after registration {orows[-1]['after_px']:.2f} px")
    for w in wrows + wrows2:
        w["image"] = img["name"]
    ok_d, ok_r = valid.all(0), vreg[0]
    sp = spectra(reg, ok_r)
    for nm in ("veg", "water", "all"):
        rec[f"{nm}_n"] = sp[f"{nm}_n"]
        for k in range(7):
            rec[f"{nm}_{NAMES[k]}"] = sp[nm][k]
    srows, erows = [], []
    if net is not None:
        px_m2 = img["georef"].pixel_m2()
        delivered = common(refl, valid)
        t1 = time.perf_counter()
        m_del = net.classify(delivered)
        rec["network_s_per_chip"] = (time.perf_counter() - t1) / chips
        m_reg = net.classify(reg)
        rec.update(map_stats(m_del, px_m2, "delivered"))
        rec.update(map_stats(m_reg, px_m2, "registered"))
        rec.update({f"delivered_vs_registered_{k}": v for k, v in agreement(m_reg, m_del).items()})
        (out / "maps").mkdir(exist_ok=True)
        write_map(out / "maps" / f"{img['name']}_classes_as_delivered.tif", m_del, img)
        write_map(out / "maps" / f"{img['name']}_classes_registered.tif", m_reg, img)
        srows = scars(m_reg, px_m2, img["georef"], img["name"])
        if a.effis and Path(a.effis).exists():
            erows = effis_check(img, m_reg, px_m2, a.effis, log)
        log(f"  map as delivered: burn {rec['delivered_burn_ha']:.1f} ha, {rec['delivered_scars']} scars >= 3 ha; "
            f"after registration: burn {rec['registered_burn_ha']:.1f} ha, {rec['registered_scars']} scars "
            f"({rec['registered_scars_ha']:.1f} ha); burn IoU between the two "
            f"{rec['delivered_vs_registered_burn_iou']:.3f}, same class {rec['delivered_vs_registered_same_class']:.2%}")
        log("  classes after registration: " + ", ".join(f"{c} {rec[f'registered_share_{c}']:.1%}" for c in CLASSES))
        (out / "quicklooks").mkdir(exist_ok=True)
        big = max((r["offset_px"] for r in orows if np.isfinite(r["offset_px"])), default=np.nan)
        quicklook(out / "quicklooks" / f"{img['name']}.png", img["name"], delivered, reg, ok_d, ok_r, m_del, m_reg,
                  fits, f"{cal[0]}; largest band offset {big:.1f} px")
        del delivered
    return rec, orows, wrows + wrows2, srows, erows


# ---- self-test on the ground L1B -----------------------------------------------------------------------------------
def l1b_reflectance(bands, md):
    import rasterio
    u = u_factor(md["start"], md.get("sun_elevation") or sun_elevation(md["start"], *SICILY))
    with rasterio.open(bands[REF]) as d:
        H, W = d.height, d.width
    out = np.zeros((7, H, W), np.float32)
    valid = np.zeros((7, H, W), bool)
    for k, b in enumerate(BANDS):
        with rasterio.open(bands[b]) as d:
            dn = d.read(1)
        x = np.float32(math.pi * u / ESUN[b] * md["gain"][b]) * (dn.astype(np.float32) - 1.0) \
            + np.float32(math.pi * u / ESUN[b] * md["offset"].get(b, 0.0))
        v = dn > 0
        x = np.where(v, np.maximum(x, np.float32(1e-4)), np.float32(0))
        if x.shape != (H, W):
            x = upsample2(x)[:H, :W]
            v = upsample2(v.astype(np.float32))[:H, :W] > 0.999
            x[~v] = 0
        out[k], valid[k] = x, v
    ok = valid.all(0)
    out[:, ~ok] = 0
    return out, np.broadcast_to(ok, valid.shape).copy()


def draw_offsets(rng, large=False):
    s = {}
    for b in BANDS:
        if b == REF:
            continue
        m, t = rng.uniform(1.0, 15.0), rng.uniform(0, 2 * math.pi)
        s[b] = (m * math.sin(t), m * math.cos(t))
    if large:
        b = int(rng.choice([b for b in BANDS if b != REF]))
        t = rng.uniform(0, 2 * math.pi)
        s[b] = (40 * math.sin(t), 40 * math.cos(t))
    return s


SELF_KINDS = [("shifted", "not registered"), ("reg", "registered"), ("reg_int", "registered, whole pixels"),
              ("light", "light: 9 windows of 256 px, whole pixels"), ("oracle", "registered with the true offsets")]


def selftest(serco, net, draws, out, tmp, log, seed=7):
    zips = sorted(Path(serco).glob("IMH*_1BST_*.zip"))
    rng = np.random.default_rng(seed)
    rows = []
    for z in zips:
        d = Path(tmp, "self_" + z.stem)
        bands, xml = unpack_serco(z, d)
        md = metadata(xml) if xml else dict(gain={})
        if not all(b in md["gain"] for b in BANDS) or "start" not in md:
            shutil.rmtree(d, ignore_errors=True)
            continue
        scene = z.name[:5] + "_" + md["start"].strftime("%Y%m%dT%H%M%S")
        log(f"\n==== self-test {scene}")
        refl, valid = l1b_reflectance(bands, md)
        shutil.rmtree(d, ignore_errors=True)
        H, W = refl.shape[1:]
        chips = H * W / CHIP ** 2
        own, _ = measure_offsets(refl, valid, coarse=True)
        own_s = {b: (own[b]["dy"] if np.isfinite(own[b]["dy"]) else 0.0,
                     own[b]["dx"] if np.isfinite(own[b]["dx"]) else 0.0) for b in own}
        log("  ground L1B as delivered, offsets against red: "
            + ", ".join(f"{NAMES[b - 1]} {math.hypot(*own_s[b]):.2f}" for b in own_s) + " px")
        base = net.classify(refl)
        nb = int(np.isin(base, BURN).sum())
        log(f"  map of the aligned bands: {nb * PIX_M2 / 1e4:.1f} ha of burn")
        for k in range(draws + 1):
            large = k == draws
            true = draw_offsets(rng, large)
            x, vx = put_offsets(refl, valid, true)
            t1 = time.perf_counter()
            est, _ = measure_offsets(x, vx, coarse=True)
            t_meas = time.perf_counter() - t1
            t1 = time.perf_counter()
            lite, _ = measure_offsets(x, vx, coarse=False, size=256, grid=3)
            t_lite = time.perf_counter() - t1
            want = {b: (true[b][0] + own_s[b][0], true[b][1] + own_s[b][1]) for b in true}

            def errors(e):
                return [math.hypot(e[b]["dy"] - want[b][0], e[b]["dx"] - want[b][1]) if np.isfinite(e[b]["dy"])
                        else np.inf for b in true]
            err, err_l = errors(est), errors(lite)
            row = dict(scene=scene, draw=k, kind="1-15 px, one band 40 px" if large else "1-15 px",
                       max_offset_px=max(math.hypot(*v) for v in true.values()),
                       recovery_error_max_px=max(err), recovery_error_median_px=float(np.median(err)),
                       light_error_max_px=max(err_l), offsets_s_per_chip=t_meas / chips,
                       light_offsets_s_per_chip=t_lite / chips, burn_ha_aligned=nb * PIX_M2 / 1e4,
                       true_offsets=";".join(f"{NAMES[b - 1]}:{v[0]:+.2f}/{v[1]:+.2f}" for b, v in true.items()))
            for key, _ in SELF_KINDS:
                t1 = time.perf_counter()
                if key == "shifted":
                    y = common(x, vx)
                elif key == "reg":
                    y = register(x, vx, est)[0]
                    row["register_s_per_chip"] = (time.perf_counter() - t1) / chips
                elif key == "reg_int":
                    y = register(x, vx, est, integer=True)[0]
                elif key == "light":
                    y = register(x, vx, lite, integer=True)[0]
                else:
                    y = register(x, vx, None, true_shifts=want)[0]
                g = agreement(base, net.classify(y))
                row.update({f"{key}_{kk}": v for kk, v in g.items()})
                del y
            log(f"  draw {k} ({row['kind']}, largest {row['max_offset_px']:.1f} px): offsets recovered within "
                f"{row['recovery_error_max_px']:.2f} px; burn IoU not registered {row['shifted_burn_iou']:.3f}, "
                f"registered {row['reg_burn_iou']:.3f}, whole pixels {row['reg_int_burn_iou']:.3f}, light "
                f"{row['light_burn_iou']:.3f} (offsets within {row['light_error_max_px']:.2f} px), true offsets "
                f"{row['oracle_burn_iou']:.3f}")
            rows.append(row)
            del x, vx
        del refl, valid
    S = pd.DataFrame(rows)
    if S.empty:
        return S, S
    S.to_csv(out / "selftest.csv", index=False)
    agg = []
    for kind, g in [("all draws", S)] + list(S.groupby("kind")):
        r = dict(draws=kind, n=len(g), recovery_error_max_px=g.recovery_error_max_px.max(),
                 recovery_error_median_px=g.recovery_error_median_px.median(),
                 light_error_max_px=g.light_error_max_px.max(), offsets_s_per_chip=g.offsets_s_per_chip.median(),
                 light_offsets_s_per_chip=g.light_offsets_s_per_chip.median(),
                 register_s_per_chip=g.register_s_per_chip.median())
        for key, label in SELF_KINDS:
            i, u = g[f"{key}_burn_inter"].sum(), g[f"{key}_burn_union"].sum()
            r[f"pooled burn IoU, {label}"] = i / u if u else np.nan
            r[f"worst burn IoU, {label}"] = g[f"{key}_burn_iou"].min()
            r[f"same class, {label}"] = g[f"{key}_same_class"].mean()
        agg.append(r)
    A = pd.DataFrame(agg)
    A.to_csv(out / "selftest_summary.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        colors = ["#d7191c", "#0e8c9c", "#7fbfc8", "#e07b00", "#555555"]
        for j, ((key, label), c) in enumerate(zip(SELF_KINDS, colors)):
            y = S[f"{key}_burn_iou"].values
            ax.scatter(np.full(len(y), j) + np.linspace(-0.15, 0.15, len(y)), y, s=14, color=c)
        ax.set_xticks(range(len(SELF_KINDS)))
        ax.set_xticklabels(["not\nregistered", "registered", "registered,\nwhole pixels",
                            "light (9 x 256 px),\nwhole pixels", "true\noffsets"], fontsize=8)
        ax.set_ylabel("burn IoU against the aligned map", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Ground L1B with band offsets of 1-15 px put in ({len(S)} draws)", fontsize=9, loc="left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "selftest.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        log(f"selftest.png not drawn ({e})")
    return S, A


# ---- summary -------------------------------------------------------------------------------------------------------
def md_table(df, floatfmt="{:.3g}"):
    if df is None or df.empty:
        return "(none)\n"

    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def key_numbers(I, O, A):
    K = []
    if O is not None and not O.empty and O.offset_px.notna().any():
        o = O[O.offset_px.notna()]
        i = o.offset_px.idxmax()
        K.append(f"- Band offsets against red as delivered: median {o.offset_px.median():.1f} px, largest "
                 f"{o.offset_px.max():.1f} px ({o.band[i]}, {o.image[i]}); {int((o.offset_px > 1).sum())} of {len(o)} "
                 f"band offsets above 1 px. Spread between windows at most {o[['spread_y', 'spread_x']].max().max():.2f}"
                 f" px; affine needed for {int((o.model == 'affine').sum())} of {len(o)}.")
        if o.after_px.notna().any():
            K.append(f"- After registering by translation: largest offset {o.after_px.max():.2f} px.")
        if int(O.offset_px.isna().sum()):
            K.append(f"- Offsets not measured (too few windows with a clear peak): {int(O.offset_px.isna().sum())}.")
    if I is not None and not I.empty:
        K.append("- Calibration: " + "; ".join(sorted(set(I.calibration))) + ".")
        odd = []
        for r in I.itertuples():
            if getattr(r, "veg_n", 0) < 200:
                odd.append(f"{r.image}: no vegetation with NDVI > 0.6")
            elif not (r.veg_nir > 1.5 * r.veg_re1 > 0 and r.veg_re3 > r.veg_re1 and r.veg_green > r.veg_red):
                odd.append(f"{r.image}: vegetation spectrum out of order")
        if odd:
            K.append("- Check band order or calibration (" + "; ".join(odd) + ").")
        if "registered_burn_ha" in I:
            K.append(f"- Burn mapped: {I.delivered_burn_ha.sum():.1f} ha as delivered, {I.registered_burn_ha.sum():.1f}"
                     f" ha after registration ({int(I.registered_scars.sum())} scars of at least 3 ha); burn IoU "
                     f"between the two maps {I.delivered_vs_registered_burn_inter.sum() / max(I.delivered_vs_registered_burn_union.sum(), 1):.3f}.")
    if A is not None and not A.empty:
        r = A[A.draws == "all draws"].iloc[0]
        K.append(f"- Self-test ({int(r.n)} draws): pooled burn IoU {r['pooled burn IoU, not registered']:.3f} without "
                 f"registration (worst {r['worst burn IoU, not registered']:.3f}), "
                 f"{r['pooled burn IoU, registered']:.3f} registered (worst {r['worst burn IoU, registered']:.3f}), "
                 f"{r['pooled burn IoU, light: 9 windows of 256 px, whole pixels']:.3f} with the light version; offsets "
                 f"recovered within {r.recovery_error_max_px:.2f} px ({r.light_error_max_px:.2f} px light); light "
                 f"measurement {r.light_offsets_s_per_chip:.2f} s per chip on this CPU.")
    return K


def summary(out, I, O, Sc, E, A, ground):
    L = ["# Loom v1 L1B sample: check of " + dt.datetime.now().strftime("%Y-%m-%d %H:%M"), ""]
    K = key_numbers(I, O, A)
    if K:
        L += ["## Key numbers", ""] + K + [""]
    if I is not None and not I.empty:
        L += ["## Images", "", md_table(I[[c for c in ("image", "rows", "cols", "dtype", "red_edge_binned", "georef",
                                                       "calibration", "sun_elevation", "u") if c in I]]), ""]
        L += ["Calibration used:", ""] + [f"- {r.image}: {r.calibration_note}" for r in I.itertuples()] + [""]
    if O is not None and not O.empty:
        L += ["## Band offsets against red (px)", "",
              "Phase correlation of gradient images on 512 px windows, with a coarse search at 1/4 resolution. "
              "Spread: robust spread between windows (about 0.1-0.3 px for a pure translation). res: residual of the "
              "translation and affine fits; after: offset measured again after registration.", ""]
        L += [md_table(O[["image", "band", "dy", "dx", "offset_px", "used", "spread_y", "spread_x", "res_translation",
                          "res_affine", "model", "after_px", "after_spread"]], "{:.2f}"), ""]
        if O.offset_px.notna().any():
            i = O.offset_px.idxmax()
            L += [f"Largest offset {O.offset_px.max():.1f} px ({O.band[i]} in {O.image[i]}); median over bands and "
                  f"images {O.offset_px.median():.1f} px; after registration at most {O.after_px.max():.2f} px.", ""]
    if ground and ground.get("spectra") and I is not None and not I.empty and "veg_red" in I:
        G = pd.DataFrame([dict(scene=s["scene"], **{f"veg_{NAMES[k]}": s["veg"][k] for k in range(7)},
                               **{f"water_{NAMES[k]}": s["water"][k] for k in range(7)}) for s in ground["spectra"]])
        L += ["## Spectra (median TOA reflectance)", "",
              "Vegetation (NDVI > 0.6) and water (NIR < 0.04, NDWI > 0.3) in the Loom images after registration, "
              "against the six ground L1B. A band out of line with the others points to a calibration problem.", ""]
        for nm, lab in (("veg", "vegetation"), ("water", "water")):
            L += [f"Loom, {lab}:", "", md_table(I[["image"] + [f"{nm}_{n}" for n in NAMES] + [f"{nm}_n"]], "{:.3f}"),
                  f"Ground L1B, {lab}:", "", md_table(G[["scene"] + [f"{nm}_{n}" for n in NAMES]], "{:.3f}")]
    if I is not None and not I.empty and "registered_burn_ha" in I:
        L += ["## Maps of the flown network", "",
              md_table(I[["image", "delivered_burn_ha", "delivered_scars", "registered_burn_ha", "registered_scars",
                          "registered_scars_ha", "delivered_vs_registered_burn_iou",
                          "delivered_vs_registered_same_class"] + [f"registered_share_{c}" for c in CLASSES]]),
              "", "Time on this CPU per 4096 x 4096 chip (s):", "",
              md_table(I[["image", "read_convert_s_per_chip", "offsets_s_per_chip", "register_s_per_chip",
                          "network_s_per_chip"]], "{:.2f}"), "",
              f"Burn scars of at least 3 ha after registration: {len(Sc)} (scars.csv). Quick looks in quicklooks/.", ""]
    if E is not None and not E.empty:
        L += ["## EFFIS fires inside the images", "", md_table(E), ""]
    if A is not None and not A.empty:
        L += ["## Self-test on the six ground L1B", "",
              "Offsets of 1-15 px in random directions put into the six non-red bands of each ground L1B (bilinear), "
              "plus one draw per scene with one band 40 px off; then registered with the method above (subpixel, or "
              "by whole pixels), or with a light version for the application (9 windows of 256 px per band, whole "
              "pixels). Burn IoU and same class against the map of the aligned bands.", "", md_table(A.set_index("draws").T.reset_index()
                                                                             .rename(columns={"index": "measure"}),
                                                                             "{:.3f}"),
              "", "Per draw: selftest.csv. Figure: selftest.png.", ""]
    (out / "summary.md").write_text("\n".join(L))


# ---- main ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="the Loom v1 sample: heo-l1b.zip, or a folder")
    ap.add_argument("--out", default="results/loom_v1")
    ap.add_argument("--serco", default="data/new_test_serco", help="the six ground L1B (gains, spectra, self-test)")
    ap.add_argument("--effis", default="results/paper_fill/scenes/effis.gpkg", help="EFFIS 2026 perimeters")
    ap.add_argument("--root", default=".", help="the repository, to find the delivered model")
    ap.add_argument("--model", help="the IR (.xml); default: burnscar_pynas_r2f4.xml of the delivery")
    ap.add_argument("--settings", help="model_input.json; default: the one of the L1C delivery")
    ap.add_argument("--only", help="only the images whose name contains this")
    ap.add_argument("--band-offset", type=int, default=None,
                    help="network band b (1 blue .. 7 NIR) is file band b + this (default: worked out)")
    ap.add_argument("--calibration", choices=["metadata", "dn", "radiance", "reflectance"],
                    help="how to read the stored values (default: worked out from the values)")
    ap.add_argument("--sun-latlon", default=f"{SICILY[0]},{SICILY[1]}",
                    help="where to compute the sun when an image has no georeferencing")
    ap.add_argument("--no-network", action="store_true", help="inspection and band offsets only")
    ap.add_argument("--no-selftest", action="store_true", help="skip the self-test on the ground L1B")
    ap.add_argument("--draws", type=int, default=2, help="draws of 1-15 px offsets per ground L1B (plus one at 40 px)")
    a = ap.parse_args()
    a.sun_latlon = tuple(float(v) for v in a.sun_latlon.split(","))
    try:
        from rasterio.errors import NotGeoreferencedWarning
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    except Exception:
        pass
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "inspect.txt")
    roots = unpack(a.src, out)
    files = all_files(roots)

    def rel(p):
        for r in roots:
            if _inside(r, p):
                return str(Path(p).resolve().relative_to(Path(r).resolve()))
        return str(p)
    rasters = inspect(files, log, rel)
    log("\n==== images")
    images = group_images(rasters, files, a.band_offset, log)
    if a.only:
        images = [i for i in images if a.only in i["name"]]
    if not images:
        log("\nNo image with the seven bands was recognised. Send inspect.txt: the reader needs adapting.")
        return
    tmp = tempfile.mkdtemp(prefix="loom_")
    try:
        log("\n==== ground L1B")
        ground = ground_reference(a.serco, tmp, log)
        net = None if a.no_network else load_network(a.root, a.model, a.settings, log)
        I, O, W, Sc, E = [], [], [], [], []
        for img in images:
            log(f"\n==== {img['name']}")
            try:
                rec, orows, wrows, srows, erows = process(img, net, ground, a, out, log)
            except Exception as e:
                log(f"  failed: {e.__class__.__name__}: {e}")
                continue
            I.append(rec)
            O += orows
            W += wrows
            Sc += srows
            E += erows
        I, O, W, Sc, E = (pd.DataFrame(x) for x in (I, O, W, Sc, E))
        for df, name in ((I, "images"), (O, "offsets"), (W, "offsets_windows"), (Sc, "scars"), (E, "effis")):
            if not df.empty:
                df.to_csv(out / f"{name}.csv", index=False)
        summary(out, I, O, Sc, E, None, ground)
        log(f"\nresults so far: {out}/summary.md")
        if net is not None and not a.no_selftest and Path(a.serco).is_dir():
            S, A = selftest(a.serco, net, a.draws, out, tmp, log)
            summary(out, I, O, Sc, E, A, ground)
            if A is not None and not A.empty:
                log("\nself-test:\n" + A.set_index("draws").T.to_string(float_format=lambda v: f"{v:.3f}"))
        log(f"\ndone: {out}/summary.md. To send: the folder without unpacked/ and maps/.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
