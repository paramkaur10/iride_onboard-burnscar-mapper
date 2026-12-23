"""
Author:      Parampuneet Thind <parampuneet.thind@uniroma1.it>
Company:     Sapienza University of Rome
App Name:    Burn-scar mapper (PyNAS)
Created:     2026-10-15
Modified:    2026-12-10
Version:     1.2.2
Python:      3.8+
Purpose:     Fresh and old burn scars, cloud, cloud shadow and water in HEO images, with a network found by
             PyNAS for the Myriad X (OpenVINO 2022.3.1 FP16 IR).
Usage:       burnscar_app.py --run_id ID --device {0,1} --model /models/<name>.xml --img-dir DIR --output-dir DIR
Notes:       model_input.json next to this script says what the app reads and how: the input layouts it accepts
             (Argotec's chips, one file per band, band-0 PAN; HEO L1C products, band files B00 (PAN) to B07; image
             stacks of 7 or 8 bands), the bands the network takes in each layout, the conversion of the stored values
             to reflectance (gain and offset per band), the no-data value and the scale (1: the network sees the
             image's own pixels; 2: the mean of 2 x 2 pixels). Output: one zip with a class map (GeoTIFF) for every
             image with burn scars and a summary (JSON) of every image; with "report" in model_input.json the summary
             also gives, for every image, the range of its stored values in each band and the metadata of its files,
             and the other files found next to the images.
             1.2.0 (L1B on board, Loom v1 chips): chips are grouped by product folder; the bands are registered to the
             red band on board (whole-pixel translation measured by phase correlation on a few windows); stored values
             are converted to reflectance per acquisition (radiance gain, offset and solar irradiance per band, from
             model_input.json or from a calibration.json next to the chips, and U from the time in the product name
             and the sun at the chip centre). Every step is timed and reported in the summary.
             1.2.2: registration in 8 strips of rows, each band against red or its spectral neighbour, shifted row
             by row where the offset changes along the chip (up to 12 px in a Loom v1 sample).
             1.2.1: calibration per acquisition (calibration.json entries keyed by satellite and start time); OpenVINO
             objects freed in order at the end, exit status 0 once the output is written (1.1.2 aborted at exit on
             the flatsat, after its output was complete).
             1.2.3: on-board radiance (Loom v1 values = radiance x scale, provisional scale 18.7 in every band); a
             calibration.json may also ship inside the app folder (entries keyed by satellite, e.g. "IMH03", or by
             satellite and start time), so the scale per flight model can be updated by a data-only upload; a
             spectral check per image (red-edge ratios over vegetation) marks the maps of a badly scaled image as
             not valid; maps_valid per image = calibration not provisional and spectral check passed.
"""
import os

# before any GDAL or numerical library loads: every block of an image is read once, so GDAL needs no large cache
# (its default, 5% of the machine's memory, would keep whole images), and no library may start threads of its own
os.environ.setdefault("GDAL_CACHEMAX", "32")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "GDAL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import re
import shutil
import tempfile
import sys
import threading
import time
import zipfile

import numpy as np

VERSION = "1.4.0"
HERE = os.path.dirname(os.path.abspath(__file__))
CHIP_FILE = re.compile(r"^chip-(.+)_band-(\d+)\.tiff?$", re.IGNORECASE)
PRODUCT_FILE = re.compile(r"^(.+)\.B0([0-7])\.tiff?$", re.IGNORECASE)
TIFF_FILE = re.compile(r"\.tiff?$", re.IGNORECASE)
NODATA_OUT = 255
GEO_TAGS = (33550, 33922, 34264, 34735, 34736, 34737)
STACK_NAMES = ["B", "G", "R", "RE1", "RE2", "RE3", "NIR"]
PRODUCT_TIME = re.compile(r"_(\d{8}T\d{6})_")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---- GeoTIFF reading and writing: rasterio, else GDAL, else tifffile --------------------------------------
def backend():
    for name in ("rasterio", "osgeo.gdal", "tifffile"):
        try:
            __import__(name)
            return name
        except ImportError:
            pass
    sys.exit("no GeoTIFF library (rasterio, GDAL or tifffile) in this environment")


class Raster:
    """One GeoTIFF of one or more bands, read by blocks of rows: only the rows asked for are decoded."""

    def __init__(self, path, lib):
        self.path, self.lib, self.whole = path, lib, None
        if lib == "rasterio":
            import rasterio
            self.ds = rasterio.open(path)
            self.height, self.width, self.count = self.ds.height, self.ds.width, self.ds.count
        elif lib == "osgeo.gdal":
            from osgeo import gdal
            self.ds = gdal.Open(path)
            if self.ds is None:
                raise IOError(f"GDAL cannot open {path}")
            self.height, self.width, self.count = self.ds.RasterYSize, self.ds.RasterXSize, self.ds.RasterCount
        else:
            import tifffile
            self.ds = tifffile.TiffFile(path)
            p = self.page = self.ds.pages[0]
            self.height, self.width = int(p.imagelength), int(p.imagewidth)
            self.spp = int(p.samplesperpixel)
            self.separate = int(p.planarconfig) == 2
            self.paged = self.spp == 1 and len(self.ds.pages) > 1 and all(
                (int(q.imagelength), int(q.imagewidth)) == (self.height, self.width) for q in self.ds.pages)
            self.count = len(self.ds.pages) if self.paged else self.spp

    def descriptions(self):
        """Band names, when the file has them."""
        try:
            if self.lib == "rasterio":
                return [d or "" for d in self.ds.descriptions]
            if self.lib == "osgeo.gdal":
                return [self.ds.GetRasterBand(i).GetDescription() or "" for i in range(1, self.count + 1)]
            tag = self.page.tags.get(42112)                     # GDAL_METADATA
            names = [""] * self.count
            if tag is not None:
                for item in re.findall(r"<Item\b[^>]*>[^<]*</Item>", str(tag.value)):
                    s = re.search(r'sample="(\d+)"', item)
                    if s and 'role="description"' in item and int(s.group(1)) < self.count:
                        names[int(s.group(1))] = re.sub(r"<[^>]+>", "", item).strip()
            return names
        except Exception:
            return [""] * self.count

    def nodata(self):
        try:
            if self.lib == "rasterio":
                return self.ds.nodata
            if self.lib == "osgeo.gdal":
                return self.ds.GetRasterBand(1).GetNoDataValue()
            tag = self.page.tags.get(42113)                     # GDAL_NODATA
            return float(str(tag.value).strip("\x00 ")) if tag is not None else None
        except Exception:
            return None

    def rows(self, bands, r0, h):
        """(len(bands), h, width) of the 1-based bands, rows r0 to r0 + h."""
        if self.lib == "rasterio":
            from rasterio.windows import Window
            return self.ds.read(list(bands), window=Window(0, r0, self.width, h))
        if self.lib == "osgeo.gdal":
            return np.stack([self.ds.GetRasterBand(b).ReadAsArray(0, r0, self.width, h) for b in bands])
        if self.whole is None:
            try:
                return self._segment_rows(bands, r0, h)
            except Exception as e:                              # an encoding the segment reader does not know
                log(f"{os.path.basename(self.path)}: read whole ({str(e)[:120]})")
                self.whole = self._read_whole()
        return self.whole[[b - 1 for b in bands], r0:r0 + h]

    def _read_whole(self):
        if self.paged:
            return np.stack([q.asarray() for q in self.ds.pages])
        a = self.page.asarray()
        if self.spp == 1:
            return a[None]
        return a if self.separate else np.moveaxis(a, -1, 0)

    def _segment_rows(self, bands, r0, h):
        """tifffile: decode only the tiles or strips that hold rows r0 to r0 + h, of the bands asked for."""
        out = np.zeros((len(bands), h, self.width), self.page.dtype)
        if self.paged:
            for j, b in enumerate(bands):
                out[j] = self._page_rows(self.ds.pages[b - 1], [0], r0, h)[0]
            return out
        if self.spp == 1 or self.separate:
            planes = [b - 1 for b in bands]
            got = self._page_rows(self.page, planes, r0, h)
            return got
        got = self._page_rows(self.page, [0], r0, h, contig=True)  # (spp, h, width)
        return got[[b - 1 for b in bands]]

    def _page_rows(self, p, planes, r0, h, contig=False):
        fh = self.ds.filehandle
        H, W = int(p.imagelength), int(p.imagewidth)
        if p.is_tiled:
            sh, sw = int(p.tilelength), int(p.tilewidth)
        else:
            sh, sw = min(int(p.rowsperstrip) or H, H), W
        ncol = -(-W // sw)
        per_plane = (-(-H // sh)) * ncol
        spp = int(p.samplesperpixel) if contig else 1
        out = np.zeros((spp if contig else len(planes), h, W), p.dtype)
        for k, plane in enumerate(planes):
            for sr in range(r0 // sh, (r0 + h - 1) // sh + 1):
                for sc in range(ncol):
                    i = plane * per_plane + sr * ncol + sc
                    if not p.databytecounts[i]:
                        continue
                    fh.seek(p.dataoffsets[i])
                    seg, idx, _ = p.decode(fh.read(p.databytecounts[i]), i, jpegtables=p.jpegtables)
                    if seg is None:
                        continue
                    seg = np.asarray(seg)
                    seg = seg.reshape(seg.shape[-3], seg.shape[-2], seg.shape[-1])      # (rows, cols, samples)
                    y0, x0 = int(idx[2]), int(idx[3])
                    a, b = max(r0, y0), min(r0 + h, y0 + seg.shape[0], H)
                    if b <= a:
                        continue
                    x1 = min(W, x0 + seg.shape[1])
                    part = seg[a - y0:b - y0, :x1 - x0]
                    if contig:
                        out[:, a - r0:b - r0, x0:x1] = np.moveaxis(part, -1, 0)
                    else:
                        out[k, a - r0:b - r0, x0:x1] = part[..., 0]
        return out

    def metadata(self, limit=300):
        """What the file says about itself: data type, no-data value, georeference and its metadata items."""
        cut = lambda v: str(v)[:limit]                               # noqa: E731
        try:
            if self.lib == "rasterio":
                d = self.ds
                return dict(dtype=str(d.dtypes[0]), nodata=d.nodata, crs=cut(d.crs), pixel=list(d.res),
                            tags={k: cut(v) for k, v in d.tags().items()}, band_tags={k: cut(v) for k, v in d.tags(1).items()},
                            descriptions=[x or "" for x in d.descriptions])
            if self.lib == "osgeo.gdal":
                d, b = self.ds, self.ds.GetRasterBand(1)
                from osgeo import gdal
                return dict(dtype=gdal.GetDataTypeName(b.DataType), nodata=b.GetNoDataValue(), crs=cut(d.GetProjection()),
                            pixel=list(d.GetGeoTransform())[1:6:4], domains=d.GetMetadataDomainList(),
                            tags={k: cut(v) for k, v in (d.GetMetadata() or {}).items()},
                            band_tags={k: cut(v) for k, v in (b.GetMetadata() or {}).items()})
            skip = (273, 279, 324, 325, 322, 323)                    # offsets and byte counts of strips and tiles
            return dict(dtype=str(self.page.dtype), tags={t.name: cut(t.value) for t in self.page.tags.values()
                                                          if t.code not in skip})
        except Exception as e:
            return dict(error=cut(e))

    def geo(self):
        """(affine (a, b, c, d, e, f) with x = c + a col + b row, y = f + d col + e row; EPSG code), or None."""
        try:
            if self.lib == "rasterio":
                t = self.ds.transform
                return (t.a, t.b, t.c, t.d, t.e, t.f), (self.ds.crs.to_epsg() if self.ds.crs else None)
            if self.lib == "osgeo.gdal":
                from osgeo import osr
                g = self.ds.GetGeoTransform()
                sr = osr.SpatialReference(wkt=self.ds.GetProjection())
                sr.AutoIdentifyEPSG()
                code = sr.GetAuthorityCode(None)
                return (g[1], g[2], g[0], g[4], g[5], g[3]), (int(code) if code else None)
            tags = self.page.tags
            if 34264 in tags:
                m = tags[34264].value
                aff = (m[0], m[1], m[3], m[4], m[5], m[7])
            elif 33922 in tags and 33550 in tags:
                tp, sc = tags[33922].value, tags[33550].value
                aff = (sc[0], 0.0, tp[3] - tp[0] * sc[0], 0.0, -sc[1], tp[4] + tp[1] * sc[1])
            else:
                return None
            epsg = None
            if 34735 in tags:
                k = tags[34735].value
                for i in range(4, len(k) - 3, 4):
                    if k[i] in (3072, 2048) and k[i + 1] == 0:
                        epsg = int(k[i + 3])
            return aff, epsg
        except Exception:
            return None

    def pixel_m(self):
        g = self.geo()
        if g is not None:                                       # rotated grids too: the length of a pixel's side
            a, b, _, d, e, _ = g[0]
            return float((np.hypot(a, d) + np.hypot(b, e)) / 2)
        try:
            if self.lib == "rasterio":
                return float(abs(self.ds.res[0]))
            if self.lib == "osgeo.gdal":
                return float(abs(self.ds.GetGeoTransform()[1]))
            tag = self.page.tags.get(33550)
            return float(tag.value[0]) if tag else None
        except Exception:
            return None

    def write_like(self, path, arr, scale=1):
        """arr (uint8; the image's size, or 1/scale of it) as a compressed GeoTIFF with this file's georeference."""
        if self.lib == "rasterio":
            import rasterio
            from rasterio.transform import Affine
            prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                        crs=self.ds.crs, transform=self.ds.transform * Affine.scale(scale), nodata=NODATA_OUT,
                        compress="deflate", tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(path, "w", **prof) as out:
                out.write(arr, 1)
        elif self.lib == "osgeo.gdal":
            from osgeo import gdal
            out = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Byte,
                                                       options=["COMPRESS=DEFLATE", "TILED=YES"])
            gt = list(self.ds.GetGeoTransform())
            gt[1], gt[2], gt[4], gt[5] = gt[1] * scale, gt[2] * scale, gt[4] * scale, gt[5] * scale
            out.SetGeoTransform(gt)
            out.SetProjection(self.ds.GetProjection())
            out.GetRasterBand(1).WriteArray(arr)
            out.GetRasterBand(1).SetNoDataValue(NODATA_OUT)
            out.FlushCache()
            out = None
        else:
            import tifffile
            tags = self.page.tags
            extra = []
            for c in GEO_TAGS:
                if c in tags:
                    v = tags[c].value
                    if c == 33550 and scale != 1:                       # pixel size
                        v = (v[0] * scale, v[1] * scale) + tuple(v[2:])
                    if c == 34264 and scale != 1:                       # full transformation matrix
                        v = list(v)
                        for k in (0, 1, 4, 5):
                            v[k] *= scale
                        v = tuple(v)
                    extra.append((c, int(tags[c].dtype), tags[c].count, v, True))
            extra.append((42113, "s", 0, str(NODATA_OUT), True))
            tifffile.imwrite(path, arr, compression="zlib", tile=(256, 256), extratags=extra)

    def close(self):
        try:
            self.ds.close()
        except Exception:
            pass
        self.whole = None


class Image:
    """The bands the network takes, from one or more files: [(file, 1-based band in that file), ...] in the
    network's band order (blue, green, red, red edge 1-3, NIR)."""

    def __init__(self, iid, layout, parts, lib):
        self.id, self.layout, self.lib = iid, layout, lib
        self.files = {}
        self.parts = []
        for path, band in parts:
            if path not in self.files:
                self.files[path] = Raster(path, lib)
            self.parts.append((self.files[path], band))
        first = self.parts[0][0]
        self.height, self.width = first.height, first.width
        for r, _ in self.parts:
            if (r.height, r.width) != (self.height, self.width):
                self.close()
                raise ValueError(f"bands of different sizes ({r.height} x {r.width} and {self.height} x {self.width})")
        self.ref = first
        self.shifts = [(0, 0)] * len(self.parts)                # (dy, dx) per band: band(r + dy, c + dx) is used
        self.profiles = [None] * len(self.parts)                # or per row: (dy[r], dx[r]) int arrays of height H
        self.last_pad = None

    def rows(self, r0, h):
        """(bands, h, width) in the network's band order, each band moved by its shift (one per band, or one per row
        where the offset changes along the chip); the pixels a shift leaves without data are in self.last_pad."""
        if not any(self.shifts) and not any(p is not None for p in self.profiles):
            self.last_pad = None
            return self.raw_rows(r0, h)
        out, pad = None, np.zeros((h, self.width), bool)
        for k, ((r, b), (dy0, dx0)) in enumerate(zip(self.parts, self.shifts)):
            if self.profiles[k] is not None:
                sy = self.profiles[k][0][r0:r0 + h].astype(np.int64)
                sx = self.profiles[k][1][r0:r0 + h].astype(np.int64)
            else:
                sy, sx = np.full(h, dy0, np.int64), np.full(h, dx0, np.int64)
            src = np.arange(r0, r0 + h) + sy
            lo, hi = max(0, int(src.min())), min(self.height, int(src.max()) + 1)
            seg = r.rows([b], lo, hi - lo)[0] if hi > lo else None
            if out is None:
                out = np.zeros((len(self.parts), h, self.width), seg.dtype if seg is not None else np.uint16)
            filled = np.zeros((h, self.width), bool)
            if seg is not None:
                change = np.flatnonzero((np.diff(sy) != 0) | (np.diff(sx) != 0)) + 1
                for t0, t1 in zip(np.r_[0, change], np.r_[change, h]):        # runs of rows with the same shift
                    dx = int(sx[t0])
                    rr = src[t0:t1]
                    ok = (rr >= lo) & (rr < hi)
                    if not ok.any():
                        continue
                    t = np.arange(t0, t1)[ok]
                    c_lo, c_hi = max(0, -dx), self.width - max(0, dx)
                    out[k, t, c_lo:c_hi] = seg[rr[ok] - lo][:, c_lo + dx:c_hi + dx]
                    filled[t, c_lo:c_hi] = True
            pad |= ~filled
        self.last_pad = pad
        return out

    def raw_rows(self, r0, h):
        """(bands, h, width) as stored, in the network's band order; a file with several bands is read once."""
        out, groups = [None] * len(self.parts), {}
        for k, (r, b) in enumerate(self.parts):
            groups.setdefault(r.path, []).append((k, b))
        for path, kb in groups.items():
            got = self.files[path].rows([b for _, b in kb], r0, h)
            for j, (k, _) in enumerate(kb):
                out[k] = got[j]
        return np.stack(out)

    def nodata_values(self, configured):
        v = {configured}
        own = self.ref.nodata()
        if own is not None and np.isfinite(own):
            v.add(own)
        return sorted(v)

    def close(self):
        for r in self.files.values():
            r.close()


# ---- finding the images ---------------------------------------------------------------------------------------
def stack_bands(names, count):
    """1-based bands of the network's 7 in an image stack, as in training: by band name when the file has the names,
    else 7 bands in the network's order, else 8 bands with PAN first."""
    up = [(n or "").strip().upper() for n in names]
    if all(n in up for n in STACK_NAMES):
        return [up.index(n) + 1 for n in STACK_NAMES]
    if count == 7:
        return list(range(1, 8))
    if count == 8:
        return list(range(2, 9))
    return None


def product_id(folder, prefix):
    name = os.path.basename(os.path.normpath(folder))
    if name.upper() in ("IMG_DATA", "IMAGE_DATA", "DATA", "IMG"):
        name = os.path.basename(os.path.dirname(os.path.normpath(folder))) or name
    return name or prefix


def find_images(img_dir, st, lib):
    """Every image in img_dir and below, in the layouts the package accepts. Returns (images, skipped, extra):
    images as (id, layout, [(file, band), ...]) in the network's band order; skipped as {file or id: reason}; extra, the
    files that are not TIFFs (up to 50)."""
    layouts = st.get("layouts", ["chips"])
    chip_bands = st.get("chip_bands", st.get("bands", [1, 2, 3, 4, 5, 6, 7]))
    product_bands = st.get("product_bands", [1, 2, 3, 4, 5, 6, 7])
    chips, products, others, skipped, extra = {}, {}, [], {}, []
    for d, subdirs, files in os.walk(img_dir, followlinks=True):
        subdirs.sort()
        for name in sorted(files):
            path = os.path.join(d, name)
            m, p = CHIP_FILE.match(name), PRODUCT_FILE.match(name)
            if m and "chips" in layouts:                        # chips of different products may share a number
                chips.setdefault((d, m.group(1)), {})[int(m.group(2))] = path
            elif p and "product" in layouts:
                products.setdefault((d, p.group(1)), {})[int(p.group(2))] = path
            elif TIFF_FILE.search(name):
                others.append(path)
            elif len(extra) < 50:
                try:
                    extra.append(dict(file=os.path.relpath(path, img_dir), kb=round(os.path.getsize(path) / 1024, 1)))
                except OSError:
                    pass
    images = []
    one_folder = len({d for d, _ in chips}) <= 1
    for (d, cid), files in sorted(chips.items(), key=lambda kv: (kv[0][0], len(kv[0][1]), kv[0][1])):
        iid = f"chip-{cid}" if one_folder else f"{product_id(d, 'chips')}_chip-{cid}"
        missing = [b for b in chip_bands if b not in files]
        if missing:
            skipped[iid] = f"no band file {missing}"
        else:
            images.append((iid, "chips", [(files[b], 1) for b in chip_bands]))
    for (d, prefix), files in sorted(products.items()):
        iid = product_id(d, prefix)
        missing = [b for b in product_bands if b not in files]
        if missing:
            skipped[iid] = f"no band file B0{missing}"
        else:
            images.append((iid, "product", [(files[b], 1) for b in product_bands]))
    for path in others:
        name = os.path.basename(path)
        if "stack" not in layouts:
            skipped[name] = "not in a layout this package reads"
            continue
        try:
            r = Raster(path, lib)
            bands = stack_bands(r.descriptions(), r.count)
            count = r.count
            r.close()
        except Exception as e:
            skipped[name] = f"cannot be read ({str(e)[:120]})"
            continue
        if bands is None:
            skipped[name] = f"{count} band(s): not an image stack the app reads"
        else:
            images.append((TIFF_FILE.sub("", name), "stack", [(path, b) for b in bands]))
    return images, skipped, extra


# ---- band registration on board ---------------------------------------------------------------------------------
def _grad(a):
    g = np.zeros_like(a)
    g[1:-1, 1:-1] = np.hypot(a[2:, 1:-1] - a[:-2, 1:-1], a[1:-1, 2:] - a[1:-1, :-2])
    return g


def _phase(a, b):
    """(dy, dx, peak) with a(r, c) ~ b(r + dy, c + dx), by phase correlation (numpy only)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    A = np.fft.rfft2((a - a.mean()) * win)
    B = np.fft.rfft2((b - b.mean()) * win)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    r = np.fft.irfft2(R, s=a.shape)
    i, j = np.unravel_index(int(np.argmax(r)), r.shape)
    n0, n1 = r.shape

    def sub(m, c, p):
        d = m - 2 * c + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    si = i + sub(r[(i - 1) % n0, j], r[i, j], r[(i + 1) % n0, j])
    sj = j + sub(r[i, (j - 1) % n1], r[i, j], r[i, (j + 1) % n1])
    si = si - n0 if si > n0 / 2 else si
    sj = sj - n1 if sj > n1 / 2 else sj
    return -float(si), -float(sj), float(r[i, j])


CHAIN = {0: 2, 1: 2, 3: 2, 4: 3, 5: 4, 6: 5}   # each band against red (blue, green, red edge 1) or against its
                                                # spectral neighbour (red edge 2, 3, NIR): adjacent bands correlate
                                                # better than red with the red edge, and the offsets add up the chain


def _profile(rows_c, vals, H):
    """Per-row values from per-strip values (NaN where a strip had no match): linear between strip centres, constant
    beyond the first and last; None if no strip matched."""
    ok = np.isfinite(vals)
    if not ok.any():
        return None
    return np.interp(np.arange(H), np.asarray(rows_c)[ok], np.asarray(vals)[ok])


def band_offsets(img, cfg):
    """Offset of every band against the reference band (red), measured in strips of rows (the offset of the on-board
    L1B changes along the chip), each band against red or its spectral neighbour (CHAIN). Returns the whole-pixel
    shifts (the median, for img.shifts), the per-row profiles (for img.profiles, where the offset changes by more
    than half a pixel along the chip), and a record for the summary."""
    ref, n = int(cfg.get("reference", 2)), int(cfg.get("window", 384))
    strips, cols = int(cfg.get("strips", 8)), int(cfg.get("grid", 3))
    min_peak, max_shift = float(cfg.get("min_peak", 0.03)), float(cfg.get("max_shift", 96))
    chain = {int(k): int(v) for k, v in cfg.get("chain", CHAIN).items()} if cfg.get("chained", True) else \
        {k: ref for k in range(len(img.parts)) if k != ref}
    H, W = img.height, img.width
    n = min(n, H, W)
    rows_c, link = [], {k: [] for k in chain}                  # link[k][strip] = (dy, dx) of k against chain[k]
    tried = 0
    for gr in range(strips):
        r0 = int(np.clip(H * (gr + 0.5) / strips - n / 2, 0, H - n))
        rows_c.append(r0 + n / 2)
        blk = img.raw_rows(r0, n)
        est = {k: [] for k in chain}
        for gc in range(cols):
            c0 = int(np.clip(W * (gc + 0.5) / cols - n / 2, 0, W - n))
            win = blk[:, :, c0:c0 + n]
            if (win == 0).any(0).mean() > 0.02:                 # the edge of the data
                continue
            tried += 1
            g = {}
            for k, rk in chain.items():
                for q in (k, rk):
                    if q not in g:
                        g[q] = _grad(win[q].astype(np.float32))
                dy, dx, pk = _phase(g[rk], g[k])
                if pk >= min_peak and abs(dy) <= max_shift and abs(dx) <= max_shift:
                    est[k].append((dy, dx))
        for k in chain:
            e = np.asarray(est[k]) if est[k] else None
            link[k].append((float(np.median(e[:, 0])), float(np.median(e[:, 1]))) if e is not None else (np.nan, np.nan))
        del blk
    shifts, profiles, rec = [(0, 0)] * len(img.parts), [None] * len(img.parts), {}
    total = {ref: (np.zeros(H), np.zeros(H))}

    def resolve(k, seen=()):
        if k in total:
            return total[k]
        if k not in chain or k in seen:
            return None
        base = resolve(chain[k], seen + (k,))
        L = np.asarray(link[k])
        py, px = _profile(rows_c, L[:, 0], H), _profile(rows_c, L[:, 1], H)
        total[k] = None if base is None or py is None else (base[0] + py, base[1] + px)
        return total[k]
    for k in chain:
        t = resolve(k)
        matched = int(np.isfinite(np.asarray(link[k])[:, 0]).sum())
        if t is None:
            rec[str(k + 1)] = dict(strips=matched, of=strips, against=chain[k] + 1, applied=[0, 0],
                                   note="no strip matched along the chain: not moved")
            continue
        ty, tx = t
        med = (int(round(float(np.median(ty)))), int(round(float(np.median(tx)))))
        var = float(max(ty.max() - ty.min(), tx.max() - tx.min()))
        shifts[k] = med
        if var > float(cfg.get("profile_above", 0.5)):
            profiles[k] = (np.rint(ty).astype(np.int16), np.rint(tx).astype(np.int16))
        at = [int(c) for c in rows_c]
        rec[str(k + 1)] = dict(dy=round(float(np.median(ty)), 2), dx=round(float(np.median(tx)), 2), applied=list(med),
                               against=chain[k] + 1, strips=matched, of=strips, windows_tried=tried,
                               change_along_chip_px=round(var, 1),
                               profile=dict(rows=at, dy=[round(float(ty[min(r, H - 1)]), 1) for r in at],
                                            dx=[round(float(tx[min(r, H - 1)]), 1) for r in at]),
                               **({"note": "offset changes along the chip: shifted row by row"}
                                  if profiles[k] is not None and var > float(cfg.get("max_spread", 2.0)) else {}))
    return shifts, profiles, rec


# ---- position and sun, for the conversion to reflectance -------------------------------------------------------
def utm_to_latlon(x, y, zone, north=True):
    """WGS 84 latitude and longitude (degrees) of UTM coordinates (Krueger series, mm accuracy)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    b1, b2, b3 = n / 2 - 2 * n ** 2 / 3 + 37 * n ** 3 / 96, n ** 2 / 48 + n ** 3 / 15, 17 * n ** 3 / 480
    d1, d2, d3 = 2 * n - 2 * n ** 2 / 3 - 2 * n ** 3, 7 * n ** 2 / 3 - 8 * n ** 3 / 5, 56 * n ** 3 / 15
    xi, eta = (y - (0 if north else 10000000.0)) / (k0 * A), (x - 500000.0) / (k0 * A)
    xp, ep = xi, eta
    for j, bj in enumerate((b1, b2, b3), 1):
        xp -= bj * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        ep -= bj * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xp) / np.cosh(ep))
    lat = chi + sum(dj * np.sin(2 * j * chi) for j, dj in enumerate((d1, d2, d3), 1))
    lon = np.radians(6 * zone - 183) + np.arctan2(np.sinh(ep), np.cos(xp))
    return float(np.degrees(lat)), float(np.degrees(lon))


def sun_elevation(t, lat, lon):
    """Solar elevation (degrees) at UTC time t (datetime) and a place (NOAA formulas, refraction left out)."""
    import math
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    ha = math.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cz))))


def acquisition(img):
    """Time (from the product name), chip centre and sun of an image, as far as they can be known."""
    import datetime as dt
    info = {}
    for part in reversed(os.path.normpath(img.ref.path).split(os.sep)):
        m = PRODUCT_TIME.search("_" + part + "_")
        if m:
            info["time_utc"] = dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
            break
    g = img.ref.geo()
    if g is not None and g[1] and 32601 <= g[1] <= 32760:
        (a, b, c, d, e, f), epsg = g
        x, y = c + a * img.width / 2 + b * img.height / 2, f + d * img.width / 2 + e * img.height / 2
        info["lat"], info["lon"] = utm_to_latlon(x, y, epsg % 100, epsg < 32700)
    if "time_utc" in info and "lat" in info:
        import math
        info["sun_elevation"] = sun_elevation(info["time_utc"], info["lat"], info["lon"])
        doy = info["time_utc"].timetuple().tm_yday
        d = 1 - 0.01672 * math.cos(math.radians(0.9856 * (doy - 4)))
        info["u"] = d * d / math.sin(math.radians(info["sun_elevation"]))
    return info


def _calibration_entry(cal, folder):
    """The entry of a calibration.json for a chip folder: the one named as the folder; else the one whose key holds
    the satellite and start time of the folder's product name (e.g. "IMH03_20260813T122658"); else, if the file is a
    single set (gain at the top), that set; else None (this file has nothing for these chips)."""
    if isinstance(cal.get(folder), dict):
        return cal[folder]
    t, sat = PRODUCT_TIME.search("_" + folder + "_"), re.match(r"(IMH\d\d)", folder)
    if t and sat:
        for k, v in cal.items():
            if isinstance(v, dict) and t.group(1) in k and k.startswith(sat.group(1)):
                return v
    if sat and isinstance(cal.get(sat.group(1)), dict):       # one entry per flight model
        return cal[sat.group(1)]
    return cal if "gain" in cal else None


def calibration_of(img, st, override):
    """Per-band gain and offset from stored values to reflectance for one image, and where they come from."""
    R = st.get("radiance")
    if not R:
        return np.asarray(st["gain"], np.float32), np.asarray(st["offset"], np.float32), dict(source="model_input.json")
    cal, source = dict(R), "model_input.json (provisional)"
    d = os.path.dirname(img.ref.path)
    here, above = os.path.join(d, "calibration.json"), os.path.join(os.path.dirname(d), "calibration.json")
    packaged = os.path.join(HERE, "calibration.json")         # shipped inside the app (data-only update)
    provisional = bool(R.get("provisional", True))
    for path in [p for p in (override, here, above, packaged) if p and os.path.isfile(p)]:
        try:
            got = _calibration_entry(json.load(open(path)), os.path.basename(os.path.dirname(img.ref.path)))
            if got is None:
                continue
            cal.update({k: got[k] for k in ("gain", "offset", "esun", "dn_offset", "u", "sun_elevation") if k in got})
            source = os.path.basename(path) + (" (in the app)" if path == packaged else "")
            provisional = bool(got.get("provisional", False))
            break
        except Exception as e:
            log(f"{path} not read ({e})")
    info = acquisition(img)
    if "u" in cal:
        info["u"] = float(cal["u"])
    elif "sun_elevation" in cal and "time_utc" in info:
        import math
        doy = info["time_utc"].timetuple().tm_yday
        d = 1 - 0.01672 * math.cos(math.radians(0.9856 * (doy - 4)))
        info["sun_elevation"] = float(cal["sun_elevation"])
        info["u"] = d * d / math.sin(math.radians(info["sun_elevation"]))
    u = info.get("u")
    if u is None:
        u = float(R.get("u_default", 1.15))
        info["u_note"] = "time or position unknown: default U"
    G, O = np.asarray(cal["gain"], np.float32), np.asarray(cal["offset"], np.float32)
    E, dn0 = np.asarray(cal["esun"], np.float32), float(cal.get("dn_offset", 1.0))
    k = np.float32(np.pi * u) / E
    info.update(source=source, provisional=provisional, u=round(float(u), 5))
    if "time_utc" in info:
        info["time_utc"] = info["time_utc"].strftime("%Y-%m-%dT%H:%M:%SZ")
    for key in ("lat", "lon", "sun_elevation"):
        if key in info:
            info[key] = round(float(info[key]), 4)
    return k * G, k * (O - G * dn0), info


# ---- the network --------------------------------------------------------------------------------------------
class Network:
    def __init__(self, xml, device, cpu_threads=1):
        try:
            from openvino.runtime import Core, get_version
        except ImportError:
            from openvino import Core, get_version
        self.ov_version = get_version()
        core = Core()
        model = core.read_model(xml)
        want = "MYRIAD" if device == 1 else "CPU"
        try:
            compiled = core.compile_model(model, want) if want == "MYRIAD" else self._cpu(core, model, cpu_threads)
            self.device = want
        except Exception as e:
            if want == "CPU":
                raise
            log(f"MYRIAD not available ({str(e).splitlines()[0][:200]}); running on the CPU")
            compiled = self._cpu(core, model, cpu_threads)
            self.device = "CPU (MYRIAD not available)"
        self.cpu_threads = cpu_threads if self.device != "MYRIAD" else None
        self.core, self.compiled = core, compiled
        self.request = compiled.create_infer_request()
        self.inp, self.out = compiled.input(0), compiled.output(0)
        self.shape = [int(d) for d in self.inp.shape]           # (1, bands, tile, tile)
        self.queue, self.jobs = None, 1
        if self.device == "MYRIAD":                             # several tiles in flight on the VPU
            try:
                from openvino.runtime import AsyncInferQueue
                try:
                    n = int(compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
                except Exception:
                    n = 4
                self.jobs = max(1, min(n, 4))
                self.queue = AsyncInferQueue(compiled, self.jobs)
                self.queue.set_callback(self._done)
            except Exception as e:
                log(f"asynchronous requests not available ({e}); one tile at a time")
                self.queue, self.jobs = None, 1

    @staticmethod
    def _cpu(core, model, threads):
        """The CPU plugin with a fixed number of inference threads (the app may use 2 cores at most)."""
        for key in ("INFERENCE_NUM_THREADS", "CPU_THREADS_NUM"):
            try:
                return core.compile_model(model, "CPU", {key: str(threads)})
            except Exception:
                pass
        return core.compile_model(model, "CPU")

    @staticmethod
    def _store(logits, job):
        if job[0] == "blend":
            _, strip, c0, h, w, win, lock, _ = job
            arr = np.asarray(logits, dtype=np.float32)[0][:, :h, :w] * win[:, :h, :w]
            with lock:
                strip[:, :h, c0:c0 + w] += arr
            return
        out, r0, c0, h, w, empty, _ = job
        cls = np.asarray(logits)[0].argmax(0).astype(np.uint8)
        cls[empty] = NODATA_OUT
        out[r0:r0 + h, c0:c0 + w] = cls[:h, :w]

    def _done(self, request, job):
        self._store(request.get_output_tensor(0).data, job)

    def submit(self, x, job):
        """Classify tile x; job = (out, r0, c0, h, w, empty, x): where its classes go."""
        if self.queue is None:
            self._store(self.request.infer({self.inp: x})[self.out], job)
        else:
            self.queue.start_async({self.inp: x}, job)

    def wait(self):
        if self.queue is not None:
            self.queue.wait_all()

    def close(self):
        """Free the OpenVINO objects in order (queue, request, compiled model, core): left to the interpreter at exit,
        they were freed in the wrong order on the flatsat (1.1.2, 23 Nov 2026: 'double free or corruption' after the
        output was written, so the exit status was not 0)."""
        import gc
        self.wait()
        for name in ("queue", "request", "inp", "out", "compiled", "core"):
            setattr(self, name, None)
            gc.collect()


def spectral_check(refl, cfg):
    """Is the reflectance of an image physically plausible? Over vegetation (NIR > 2 x red and NIR > 0.15) land keeps
    red edge rising (re2/re1, re3/re2) and red edge 3 close to NIR. Ground products with wrong red-edge gains (two of
    them, processed on 6 Mar 2026) give re3/re2 ~0.3 and NIR/re3 ~3, so a badly scaled image is caught. refl: (7, n)
    sampled reflectance, blue..NIR."""
    cfg = cfg or {}
    if refl.shape[1] == 0:
        return dict(result="not checked", reason="no pixels")
    veg = (refl[6] > 2 * refl[2]) & (refl[6] > 0.15)
    n = int(veg.sum())
    med = [round(float(np.median(refl[k][veg])), 4) if n else None for k in range(7)]
    out = dict(vegetation_px=n, vegetation_median=med,
               all_median=[round(float(np.median(refl[k])), 4) for k in range(7)])
    if n < int(cfg.get("min_veg_px", 300)):
        out.update(result="not checked", reason="too little vegetation")
        return out
    ratios = dict(re2_re1=med[4] / med[3], re3_re2=med[5] / med[4], nir_re3=med[6] / med[5])
    out["ratios"] = {k: round(v, 3) for k, v in ratios.items()}
    bad = [k for k, v in ratios.items() if not (cfg.get(k, [0, 1e9])[0] <= v <= cfg.get(k, [0, 1e9])[1])]
    out.update(result="implausible" if bad else "ok", outside=bad)
    return out



def _otsu_land_mask(nir_1d, eta_thresh=0.75):
    if nir_1d.size < 16:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    v = nir_1d[::max(1, nir_1d.size // 4096)]
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=128, range=(float(lo), float(hi)))
    tot = hist.sum()
    if tot <= 0:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    p = hist.astype(np.float64) / tot
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    mu_t = np.sum(p * centers)
    mu0 = np.cumsum(p * centers) / np.maximum(w0, 1e-12)
    mu1 = (mu_t - np.cumsum(p * centers)) / np.maximum(w1, 1e-12)
    var_b = w0 * w1 * (mu0 - mu1) ** 2
    var_t = np.sum(p * (centers - mu_t) ** 2)
    idx = int(np.argmax(var_b))
    eta = float(var_b[idx] / max(var_t, 1e-12))
    thr = float(centers[idx])
    if eta >= eta_thresh:
        keep = nir_1d >= thr
        if float(keep.mean()) >= 0.05:
            return keep, eta
    return np.ones(nir_1d.shape, dtype=bool), eta


def _compute_joint_p10_p90_otsu(samples_list, gain_1d, offset_1d, st):
    p_lo = float(st.get("norm_p_lo", 10.0))
    p_hi = float(st.get("norm_p_hi", 90.0))
    eta_thr = float(st.get("otsu_eta_thresh", 0.75))
    z_clip = float(st.get("norm_z_clip", 5.0))
    if not samples_list:
        mean = np.asarray(st["mean"], np.float32)[:, None, None]
        std = np.asarray(st["std"], np.float32)[:, None, None]
        return mean, std, z_clip
    raw_s = np.concatenate(samples_list, axis=1).astype(np.float32)
    # Exclude nodata (<=0) or saturated (>=65535) raw pixels from stats
    valid_px = np.all((raw_s > 0) & (raw_s < 65535), axis=0)
    raw_v = raw_s[:, valid_px] if valid_px.sum() >= 32 else raw_s
    vals = raw_v * gain_1d[:, None] + offset_1d[:, None]
    nir = vals[-1]
    keep, _ = _otsu_land_mask(nir, eta_thresh=eta_thr)
    sub = vals[:, keep] if keep.any() else vals
    lo = np.percentile(sub, p_lo, axis=1)
    hi = np.percentile(sub, p_hi, axis=1)
    mu = 0.5 * (lo + hi)
    sd = np.maximum((hi - lo) / 2.563, 1e-4)
    return mu.astype(np.float32)[:, None, None], sd.astype(np.float32)[:, None, None], z_clip



def _dilate3_bool(m):
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] |
        p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
        p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )


def _cloud_halo_guard(cls_map, classes):
    """Suppress burn false positives inside a ~8-12 px halo around cloud edges only."""
    if "cloud" not in classes:
        return cls_map
    c_id = classes.index("cloud")
    b_ids = [classes.index(c) for c in ("fresh", "old") if c in classes]
    if not b_ids:
        return cls_map
    H, W = cls_map.shape
    near_c = np.repeat(np.repeat(_dilate3_bool(cls_map[::4, ::4] == c_id), 4, axis=0), 4, axis=1)[:H, :W]
    is_burn = np.zeros((H, W), dtype=bool)
    for b in b_ids:
        is_burn |= (cls_map == b)
    cls_map[is_burn & near_c] = c_id
    return cls_map


def classify(img, st, net, gain=None, offset=None):
    """Class index per pixel of one image (uint8, NODATA_OUT where the image has no data)."""
    S = int(st.get("scale", 1))
    H, W = img.height // S, img.width // S                     # the grid the network sees
    _, C, T, _ = net.shape
    if C != len(img.parts):
        raise ValueError(f"the model takes {C} bands, the package gives {len(img.parts)}")
    gain = np.asarray(st["gain"] if gain is None else gain, np.float32)[:, None, None]
    offset = np.asarray(st["offset"] if offset is None else offset, np.float32)[:, None, None]
    mean = np.asarray(st["mean"], np.float32)[:, None, None]
    std = np.asarray(st["std"], np.float32)[:, None, None]
    nodata = img.nodata_values(st["nodata"])
    out = np.full((H, W), NODATA_OUT, np.uint8)
    report = bool(st.get("report"))
    samples, zeros, tops, dtype = [], np.zeros(C, np.int64), np.zeros(C, np.int64), None
    use_otsu_p10_p90 = st.get("norm") == "joint_p10_p90_otsu"
    n_mu = n_sd = z_clip = None
    if use_otsu_p10_p90:
        pre_samples = []
        for r0 in range(0, H, T):
            h = min(T, H - r0)
            block = img.rows(r0 * S, h * S)[:, :, :W * S]
            nod = np.zeros(block.shape[1:], bool)
            for v in nodata:
                nod |= (block == v).all(0)
            if img.last_pad is not None:
                nod |= img.last_pad[:, :W * S] | (block == 0).any(0)
            pre_samples.append(block[:, ::8, ::8][:, ~nod[::8, ::8]])
        n_mu, n_sd, z_clip = _compute_joint_p10_p90_otsu(pre_samples, gain[:, 0, 0], offset[:, 0, 0], st)
        del pre_samples
    stride = max(1, (T * 7) // 8)  # 224 for T=256 (32 px overlap -> 324 tiles; ~15s Myriad X net time)
    num_classes = int(net.out.shape[1])
    w1 = np.maximum(np.hanning(T).astype(np.float32), 1e-3)
    win = (w1[:, None] * w1[None, :])[None, :, :]
    strip = np.zeros((num_classes, T, W), dtype=np.float32)
    nod_mask = np.zeros((H, W), dtype=bool)
    lock = threading.Lock()

    ys = list(range(0, max(1, H - T + 1), stride))
    if H > T and ys[-1] != H - T:
        ys.append(H - T)
    xs = list(range(0, max(1, W - T + 1), stride))
    if W > T and xs[-1] != W - T:
        xs.append(W - T)

    prev_y = 0
    sampled_up_to = 0
    for idx_y, r0 in enumerate(ys):
        if idx_y > 0:
            net.wait()
            dy = r0 - prev_y
            out[prev_y:r0, :] = strip[:, :dy, :].argmax(0).astype(np.uint8)
            rem = T - dy
            if rem > 0:
                strip[:, :rem, :] = strip[:, dy:, :]
            strip[:, rem:, :] = 0.0

        h = min(T, H - r0)
        block = img.rows(r0 * S, h * S)[:, :, :W * S]          # (bands, h*S, W*S), as stored
        nod = np.zeros(block.shape[1:], bool)
        for v in nodata:
            nod |= (block == v).all(0)
        if img.last_pad is not None:                            # moved bands: no data where a band has none
            nod |= img.last_pad[:, :W * S] | (block == 0).any(0)

        new_start = max(0, sampled_up_to - r0) * S
        if new_start < block.shape[1]:
            b_new = block[:, new_start:, :]
            n_new = nod[new_start:, :]
            samples.append(b_new[:, ::8, ::8][:, ~n_new[::8, ::8]])
            if report:
                dtype = block.dtype
                zeros += (b_new == 0).sum((1, 2))
                if np.issubdtype(block.dtype, np.integer):
                    tops += (b_new == np.iinfo(block.dtype).max).sum((1, 2))
            sampled_up_to = r0 + h

        if S > 1:
            block = block.reshape(C, h, S, W, S).mean((2, 4), dtype=np.float32)
            nod = nod.reshape(h, S, W, S).all((1, 3))
        nod_mask[r0:r0 + h, :] |= nod

        for c0 in xs:
            w = min(T, W - c0)
            raw = np.zeros((C, T, T), np.float32)
            raw[:, :h, :w] = block[:, :, c0:c0 + w]
            empty = np.ones((T, T), bool)
            empty[:h, :w] = nod[:, c0:c0 + w]
            if empty.all():
                continue
            if use_otsu_p10_p90:
                x = np.clip(((raw * gain + offset) - n_mu) / n_sd, -z_clip, z_clip)
            else:
                x = (np.clip(raw * gain + offset, 0.0, st["clip"]) - mean) / std
            x[:, empty] = 0.0
            x = np.ascontiguousarray(x[None], dtype=np.float32)
            net.submit(x, ("blend", strip, c0, h, w, win, lock, x))
        prev_y = r0

    net.wait()
    h_last = min(T, H - prev_y)
    out[prev_y:prev_y + h_last, :] = strip[:, :h_last, :].argmax(0).astype(np.uint8)
    out = _cloud_halo_guard(out, st["classes"])
    out[nod_mask] = NODATA_OUT
    px = img.ref.pixel_m()
    stats = None
    a = np.concatenate(samples, 1).astype(np.float32) if samples else np.zeros((C, 0), np.float32)
    check = spectral_check(a * gain[:, :, 0] + offset[:, :, 0], st.get("spectral_check")) if C == 7 else \
        dict(result="not checked", reason="not 7 bands")
    if report:
        stats = []
        for k in range(C):
            q = np.percentile(a[k], [0, 1, 50, 99, 100]).tolist() if a.shape[1] else [None] * 5
            stats.append(dict(band=k + 1, dtype=str(dtype), sampled_px=int(a.shape[1]), min=q[0], p1=q[1], median=q[2],
                              p99=q[3], max=q[4], zero_px=int(zeros[k]), max_value_px=int(tops[k])))
    return out, (px * S if px else None), stats, check


def folder_mb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]


def main():
    ap = argparse.ArgumentParser(description="Burn scars in HEO images (PyNAS network on the Myriad X)")
    ap.add_argument("--run_id", required=True, help="id of this run (up to 64 characters, sanitized)")
    ap.add_argument("--device", type=int, default=1, choices=(0, 1), help="0: CPU, 1: Myriad X")
    ap.add_argument("--model", required=True, help="the model's .xml (its .bin next to it)")
    ap.add_argument("--img-dir", required=True, help="folder with the images (chips, L1C products or image stacks)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--settings", default=os.path.join(HERE, "model_input.json"))
    ap.add_argument("--min-burn-px", type=int, default=2000, help="burn pixels (fresh + old) for an image's map to be kept")
    ap.add_argument("--max-output-mb", type=float, default=90.0, help="no more maps once the output reaches this")
    ap.add_argument("--cpu-threads", type=int, default=1, help="inference threads when the network runs on the CPU")
    ap.add_argument("--calibration", default=None, help="JSON with gain, offset, esun per band (else a calibration.json "
                                                        "next to the chips, else model_input.json)")
    ap.add_argument("--no-register", action="store_true", help="do not register the bands (for comparison)")
    a = ap.parse_args()
    t_start = time.time()
    run_id = safe(str(a.run_id).strip()).strip("._")[:64] or "burnscar"
    st = json.load(open(a.settings))
    classes = st["classes"]
    burn = [classes.index(c) for c in ("fresh", "old") if c in classes]
    lib = backend()
    os.makedirs(a.output_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"burnscar_{run_id}_")
    zpath = os.path.join(a.output_dir, f"{run_id}_burnscar.zip")
    zpath_tmp = os.path.join(a.output_dir, f".{run_id}_{os.getpid()}.burnscar.zip.tmp")
    net = None
    try:
        images, skipped, extra = find_images(a.img_dir, st, lib)
        log(f"package {st.get('package', '-')}: {len(images)} images in {a.img_dir} "
            f"({', '.join(sorted(set(l for _, l, _ in images))) or 'none'}), {len(skipped)} files or images skipped; "
            f"GeoTIFF library: {lib}")
        for k, v in skipped.items():
            log(f"skipped {k}: {v}")
        if st.get("maps_valid") is False:
            log(f"conversion provisional ({st.get('conversion', '')}): maps are valid only for images with a confirmed "
                "calibration.json and a passed spectral check")
        net = Network(a.model, a.device, a.cpu_threads)
        log(f"model {os.path.basename(a.model)} on {net.device}, input {net.shape}, {net.jobs} request(s) in flight, "
            f"OpenVINO {net.ov_version}")
        summary = dict(app="burnscar", version=VERSION, package=st.get("package"), run_id=run_id,
                       model=os.path.basename(a.model), device=net.device, cpu_threads=net.cpu_threads,
                       requests_in_flight=net.jobs, gdal_cachemax_mb=os.environ.get("GDAL_CACHEMAX"),
                       openvino=net.ov_version, python=sys.version.split()[0], numpy=np.__version__,
                       geotiff_library=lib, classes=classes, nodata_value=NODATA_OUT,
                       conversion=st.get("conversion"), maps_valid=st.get("maps_valid", True),
                       settings={k: st.get(k) for k in ("layouts", "chip_bands", "product_bands", "gain", "offset",
                                                        "nodata", "scale", "radiance", "register")},
                       min_burn_px=a.min_burn_px, images=[], skipped=skipped)
        if st.get("report"):
            summary["other_files"] = extra
        for iid, layout, parts in images:
            t0 = time.time()
            try:
                img = Image(iid, layout, parts, lib)
            except Exception as e:
                summary["skipped"][iid] = f"cannot be read ({str(e)[:160]})"
                log(f"skipped {iid}: {e}")
                continue
            rec_extra, gain, offset = {}, None, None
            try:
                reg = st.get("register")
                if reg and reg.get("enabled", True) and not a.no_register and layout == "chips":
                    t1 = time.time()
                    img.shifts, img.profiles, rec_extra["registration"] = band_offsets(img, reg)
                    rec_extra["registration_s"] = round(time.time() - t1, 2)
                    log(f"{iid}: bands moved by " + ", ".join(
                        f"{k}:{tuple(v['applied'])}" + (f"~{v['change_along_chip_px']:.0f}px" if 'note' in v else '')
                        for k, v in rec_extra["registration"].items()))
                if st.get("radiance"):
                    gain, offset, rec_extra["conversion"] = calibration_of(img, st, a.calibration)
                    st = dict(st, _provisional_cal=bool(rec_extra["conversion"].get("provisional", True)),
                              clip=float(st.get("clip", 1.2)))

                t2 = time.time()
                cls, px_m, stats, rec_extra["spectral_check"] = classify(img, st, net, gain, offset)
                rec_extra["classify_s"] = round(time.time() - t2, 2)
            except Exception as e:
                img.close()
                summary["skipped"][iid] = f"failed ({str(e)[:160]})"
                log(f"failed {iid}: {e}")
                continue
            counts = np.array([int(np.count_nonzero(cls == k)) for k in range(len(classes))])   # no int64 copy of the map
            rec = dict(image=iid, layout=layout, product=os.path.basename(os.path.dirname(parts[0][0])), files=len(img.files),
                       height=int(cls.shape[0]), width=int(cls.shape[1]),
                       pixel_m=px_m, pixels_with_data=int(counts.sum()), **{f"{c}_px": int(n) for c, n in zip(classes, counts)})
            if px_m:
                rec.update({f"{classes[k]}_ha": round(float(counts[k]) * px_m * px_m / 1e4, 2) for k in burn})
            burn_px = int(sum(counts[k] for k in burn))
            rec.update(rec_extra)
            if "conversion" in rec_extra:
                rec["maps_valid"] = (st.get("norm") == "joint_p10_p90_otsu"   # maps independent of the radiance scale
                                     or (not rec_extra["conversion"].get("provisional", True)
                                         and rec_extra["spectral_check"].get("result") != "implausible"))
            if stats is not None:
                rec["band_stats"] = stats
                rec["metadata"] = img.ref.metadata()
            rec["map"] = None
            if burn_px >= a.min_burn_px:
                if folder_mb(work) < a.max_output_mb:
                    name = f"{run_id}_{safe(iid)}_classes.tif"
                    img.ref.write_like(os.path.join(work, name), cls, int(st.get("scale", 1)))
                    rec["map"] = name
                else:
                    rec["map_skipped"] = f"output already at {a.max_output_mb} MB"
            img.close()
            rec["seconds"] = round(time.time() - t0, 1)
            summary["images"].append(rec)
            sc = rec_extra.get("spectral_check", {})
            log(f"{iid} ({layout}): {burn_px} burn px, {rec['seconds']} s" + (f", map {rec['map']}" if rec["map"] else "")
                + f"; spectral check {sc.get('result')} {sc.get('ratios', '')}" + ("; maps valid" if rec.get("maps_valid") else ""))
        summary["seconds"] = round(time.time() - t_start, 1)
        with open(os.path.join(work, f"{run_id}_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        with zipfile.ZipFile(zpath_tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(os.listdir(work)):
                z.write(os.path.join(work, name), arcname=name)
        os.replace(zpath_tmp, zpath)
        log(f"done in {summary['seconds']} s: {zpath} ({os.path.getsize(zpath) / 1e6:.2f} MB)")
    finally:
        if os.path.exists(zpath_tmp):
            os.remove(zpath_tmp)
        shutil.rmtree(work, ignore_errors=True)
        if net is not None:
            net.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)                 # the output is written: skip the interpreter's teardown of native objects
