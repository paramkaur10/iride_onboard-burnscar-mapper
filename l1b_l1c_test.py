#!/usr/bin/env python3
"""HEO L1B against L1C: can the burn-scar model run on L1B, with only what is available on board?

For every acquisition in the folder with both an L1B and an L1C product (zips as delivered by IRIDE):

 1. L1C, as in training: the seven bands at 2.5 m (red edge 1-3 brought from 5 m by bilinear interpolation),
    reflectance = value / QUANTIFICATION_VALUE.
 2. L1B, with the steps an on-board version would do, from the L1B product alone plus one constant per band:
      radiance    = GAIN x (value - 1) + OFFSET                   (GAIN, OFFSET per band: L1B metadata)
      reflectance = pi x radiance x U / E_sun                      (E_sun per band: a constant of the sensor)
      U           = d^2 / cos(sun zenith)                          (IRIDE's formula; date and sun angle: L1B metadata)
    red edge 1-3 (half resolution, top-left aligned) brought to the full grid by bilinear x2; the shifts left
    between the bands are measured and reported, not applied.
 3. The delivered network (OpenVINO IR, CPU) with the delivered normalisation on L1C and on L1B, the latter three
    times: with U computed as above at the native L1B pixel (about 2.85 m, as on board); with the U of the L1C metadata;
    and with U computed, the L1B resampled to the 2.5 m pixel of training before the network.
 4. Comparison on the L1C grid. The L1B image and maps are placed with the RPCs of the L1B metadata, refined by image
    correlation: reflectance per band, classes, burnt area.
 5. Noise (first pass): over open sea, per band, in L1B (each band on its own grid, red edge at half resolution as
    stored) and in L1C: robust spread of the differences between neighbouring pixels / sqrt(2).
 6. Stress test: the L1B input degraded one way at a time (steps of the conversion skipped, down to the raw values;
    radiometric errors; misaligned red-edge bands; coarser resolution; noise in absolute terms and in multiples of
    the measured noise; the red edge as on board, not binned), each map against the map of the properly converted
    L1B: how far the input can go before the maps break.

    python l1b_l1c_test.py data/new_test_serco                    # results in results/l1b_l1c_test_v3/
    python l1b_l1c_test.py data/new_test_serco --only 20260824T122543

Needs numpy, scipy, matplotlib, rasterio and openvino (pip install openvino, if missing).
Version 3.1: the noise pass no longer stops on a field-name clash ('level' was both the product level and the
signal level, so every acquisition failed and was skipped).
"""
import argparse
import datetime as dt
import glob
import json
import math
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

BANDS = [1, 2, 3, 4, 5, 6, 7]          # the network's bands: blue, green, red, red edge 1-3, NIR (B00 is PAN)
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
REF = 3                                 # bands are registered to the red band
CLASSES = ["clear", "fresh", "old", "cloud", "shadow", "water"]
BURN = (1, 2)
NODATA_OUT = 255


# ---- products ------------------------------------------------------------------------------------------------------
def pairs(folder, only=None):
    """{acquisition: {"1B": zip, "1C": zip}} for the acquisitions with both levels."""
    out = {}
    for z in sorted(Path(folder).glob("*.zip")):
        m = re.match(r"(IMH\d\d)_(1B|1C)ST__\w+?_(\d{8}T\d{6})_", z.name)
        if m:
            out.setdefault(f"{m.group(1)}_{m.group(3)}", {})[m.group(2)] = z
    return {k: v for k, v in out.items() if len(v) == 2 and (only is None or only in k)}


def unpack(zpath, dst):
    """The band files and the metadata (XML) of a product: ({band: path}, xml path)."""
    bands, xml = {}, None
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            m = re.search(r"\.B(\d\d)\.tif$", n)
            if m and "IMG_DATA" in n:
                bands[int(m.group(1))] = Path(z.extract(n, dst))
            elif n.endswith(".xml") and "/" not in n.strip("/"):
                xml = Path(z.extract(n, dst))
    return bands, xml


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def metadata(xml):
    """What the conversion and the geometry need from a product's XML."""
    root = ET.parse(xml).getroot()
    md = dict(gain={}, offset={}, u={}, esun={})
    for e in root.iter():
        t = _local(e.tag)
        if t == "Calibration_Gains":
            b = int(e.get("Band_ID"))
            for c in e:
                if _local(c.tag) == "GAIN":
                    md["gain"][b] = float(c.text)
                elif _local(c.tag) == "OFFSET":
                    md["offset"][b] = float(c.text)
        elif t == "U" and e.get("Band_ID") is not None:
            md["u"][int(e.get("Band_ID"))] = float(e.text)
        elif t == "SOLAR_IRRADIANCE":
            md["esun"][int(e.get("Band_ID"))] = float(e.text)
        elif t == "SOLAR_ELEVATION_ANGLE" and "sun_elevation" not in md:
            md["sun_elevation"] = float(e.text)
        elif t == "PRODUCT_SENSING_START_TIME":
            md["start"] = dt.datetime.fromisoformat(e.text.strip().replace("Z", "+00:00"))
        elif t == "QUANTIFICATION_VALUE":
            md["quantification"] = float(e.text)
        elif t == "Ground_Sampling_Distance" and "gsd" not in md:
            v = {_local(c.tag): float(c.text) for c in e}
            md["gsd"] = (v.get("GSD_X"), v.get("GSD_Y"))
        elif t == "RPC" and "rpc" not in md:
            rpc = {}
            for c in e:
                n = _local(c.tag)
                if n.endswith("Coefficients"):
                    rpc[n] = [float(x.text) for x in c.iter() if _local(x.tag) == "Coefficient"]
                elif c.text and c.text.strip():
                    rpc[n] = float(c.text)
            md["rpc"] = rpc
    return md


def earth_sun_d(start):
    """Earth-Sun distance in AU on the day of acquisition."""
    doy = start.timetuple().tm_yday
    return 1 - 0.01672 * math.cos(math.radians(0.9856 * (doy - 4)))


def u_factor(start, sun_elevation):
    """U = d^2 / cos(sun zenith): the formula of the IRIDE L1C processor (d: Earth-Sun distance in AU)."""
    d = earth_sun_d(start)
    return d * d / math.cos(math.radians(90.0 - sun_elevation))


def implied_elevation(start, u):
    """The sun elevation for which d^2 / cos(zenith) gives u: to compare the U stored in the L1C with its metadata."""
    c = earth_sun_d(start) ** 2 / u
    return 90.0 - math.degrees(math.acos(c)) if 0 < c <= 1 else float("nan")


def to_pixel(refl, gsd, target=2.5):
    """The L1B (sensor geometry; pixel gsd = (x, y) in m; rows are lines) resampled to a square target pixel, bilinear,
    pixel edges aligned: (refl, zoom of the rows, zoom of the columns)."""
    zr, zc = gsd[1] / target, gsd[0] / target
    H, W = refl.shape[1:]
    Hr, Wr = int(round(H * zr)), int(round(W * zc))
    r = (np.arange(Hr, dtype=np.float32) + 0.5) / np.float32(zr) - 0.5
    c = (np.arange(Wr, dtype=np.float32) + 0.5) / np.float32(zc) - 0.5
    R, C = np.meshgrid(r, c, indexing="ij")
    nod = ndimage.map_coordinates((refl[0] == 0).astype(np.float32), [R, C], order=0, mode="nearest") > 0.5
    out = np.zeros((7, Hr, Wr), np.float32)
    for k in range(7):
        out[k] = ndimage.map_coordinates(refl[k], [R, C], order=1, mode="nearest")
    out[:, nod] = 0.0
    return out, zr, zc


# ---- L1C as in training -------------------------------------------------------------------------------------------
def l1c_stack(bands):
    """(7, H, W) uint16 on the 2.5 m grid of the blue band; 5 m bands by bilinear interpolation at the pixel centres."""
    import rasterio
    with rasterio.open(bands[1]) as d:
        H, W, T, crs = d.height, d.width, d.transform, d.crs
    out = np.zeros((7, H, W), np.uint16)
    for k, b in enumerate(BANDS):
        with rasterio.open(bands[b]) as d:
            a = d.read(1)
            t = d.transform
        if a.shape == (H, W):
            out[k] = a
            continue
        x = T.c + (np.arange(W) + 0.5) * T.a                        # pixel centres of the 2.5 m grid
        y = T.f + (np.arange(H) + 0.5) * T.e
        grid = np.meshgrid(((y - t.f) / t.e - 0.5).astype(np.float32),  # in pixels of the coarser band
                           ((x - t.c) / t.a - 0.5).astype(np.float32), indexing="ij")
        v = ndimage.map_coordinates(a.astype(np.float32), grid, order=1, mode="nearest")
        v[ndimage.map_coordinates((a == 0).astype(np.float32), grid, order=1, mode="nearest") > 0.5] = 0
        del grid
        out[k] = np.clip(np.rint(v), 0, 65535).astype(np.uint16)
    return out, T, crs


# ---- L1B as on board ------------------------------------------------------------------------------------------------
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


def band_shift(ref, b, size=512, min_peak=0.05):
    """Median shift of band b against the reference band over nine windows of the image."""
    H, W = ref.shape
    got = []
    for fy in (0.25, 0.5, 0.75):
        for fx in (0.25, 0.5, 0.75):
            r0, c0 = int(H * fy - size / 2), int(W * fx - size / 2)
            a, c = grad(ref[r0:r0 + size, c0:c0 + size]), grad(b[r0:r0 + size, c0:c0 + size])
            dy, dx, p = phase_shift(a, c)
            if p >= min_peak:
                got.append((dy, dx))
    if not got:
        return 0.0, 0.0, 0
    g = np.median(np.array(got), 0)
    return float(g[0]), float(g[1]), len(got)


def upsample2(a):
    """Bilinear x2 of a half-resolution band, aligned at the top-left corner: half-resolution pixel i covers full
    pixels 2i and 2i+1 (as the L1B red-edge bands do; measured on the six acquisitions)."""
    def one(x, axis):
        x = np.moveaxis(x, axis, 0)
        prev = np.concatenate([x[:1], x[:-1]], 0)
        nxt = np.concatenate([x[1:], x[-1:]], 0)
        out = np.empty((2 * x.shape[0],) + x.shape[1:], np.float32)
        out[0::2] = 0.75 * x + 0.25 * prev
        out[1::2] = 0.75 * x + 0.25 * nxt
        return np.moveaxis(out, 0, axis)
    return one(one(a.astype(np.float32), 0), 1)


def l1b_reflectance(bands, md, esun):
    """(7, H, W) float32 reflectance on the full grid of the L1B, with only the steps of an on-board version:
    per band radiance = GAIN x (value - 1) + OFFSET, reflectance = pi x radiance x U / E_sun, U from the date and the
    sun elevation of the L1B metadata; the red-edge bands (half resolution) by bilinear x2, top-left aligned."""
    import rasterio
    t0 = time.perf_counter()
    u = u_factor(md["start"], md["sun_elevation"])
    with rasterio.open(bands[REF]) as d:
        H, W = d.height, d.width
    out = np.zeros((7, H, W), np.float32)
    nod = None
    for k, b in enumerate(BANDS):
        with rasterio.open(bands[b]) as d:
            dn = d.read(1)
        rho = np.float32(np.pi * u / esun[b] * md["gain"][b]) * (dn.astype(np.float32) - 1.0) \
            + np.float32(np.pi * u / esun[b] * md["offset"][b])
        rho[dn == 0] = 0.0
        if dn.shape != (H, W):
            rho = upsample2(rho)[:H, :W]
        out[k] = rho
        if b == REF:
            nod = dn == 0
    out[:, nod] = 0.0
    return out, dict(u=u, seconds=time.perf_counter() - t0, shape=(H, W))


def measure_shifts(refl):
    """Residual shift of every band against red after the conversion (reported, not applied)."""
    ref = refl[BANDS.index(REF)]
    return {b: (0.0, 0.0, 9) if b == REF else band_shift(ref, refl[k]) for k, b in enumerate(BANDS)}


# ---- the network --------------------------------------------------------------------------------------------------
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

    def classify(self, refl):
        """refl(r0, h) -> (7, h, W) reflectance; returns the class map (uint8, 255 where there is no data)."""
        _, C, T, _ = self.shape
        H, W = refl.shape
        out = np.full((H, W), NODATA_OUT, np.uint8)
        for r0 in range(0, H, T):
            h = min(T, H - r0)
            block = refl(r0, h)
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


class Lazy:
    """A (7, H, W) source read row block by row block, with a function from stored values to reflectance."""

    def __init__(self, arr, scale=1.0, op=None):
        self.arr, self.scale, self.op = arr, scale, op
        self.shape = (arr.shape[1], arr.shape[2]) if op is None else op_shape(op, arr.shape[1:])
        self._full = None

    def __call__(self, r0, h):
        if self.op is None:
            return self.arr[:, r0:r0 + h].astype(np.float32) * self.scale
        if self._full is None:
            self._full = np.stack([apply_op(self.op, a) for a in self.arr])
        return self._full[:, r0:r0 + h].astype(np.float32) * self.scale


# ---- orientation ---------------------------------------------------------------------------------------------------
OPS = {"none": ((1, 0), (0, 1)), "rot90": ((0, -1), (1, 0)), "rot180": ((-1, 0), (0, -1)), "rot270": ((0, 1), (-1, 0)),
       "transpose": ((0, 1), (1, 0)), "fliplr": ((1, 0), (0, -1)), "flipud": ((-1, 0), (0, 1)),
       "antitranspose": ((0, -1), (-1, 0))}


def apply_op(op, a, inverse=False):
    f = {"none": lambda x: x, "rot90": np.rot90, "rot180": lambda x: np.rot90(x, 2), "rot270": lambda x: np.rot90(x, 3),
         "transpose": lambda x: x.T, "fliplr": np.fliplr, "flipud": np.flipud,
         "antitranspose": lambda x: np.rot90(x, 2).T}
    inv = {"rot90": "rot270", "rot270": "rot90"}
    return np.ascontiguousarray(f[inv.get(op, op) if inverse else op](a))


def op_shape(op, shape):
    return shape if op in ("none", "rot180", "fliplr", "flipud") else (shape[1], shape[0])


def north_up(rpc, axes, shape, h):
    """The turn (of the 8 of a square) that brings north to the top and east to the right of the stored L1B."""
    lat0, lon0 = rpc["LatOffset"], rpc["LonOffset"]
    p = [rpc_image(rpc, np.array([lon0, lon0, lon0 + 0.001]), np.array([lat0, lat0 + 0.001, lat0]), h)]
    rows, cols = to_rowcol(p[0][0], p[0][1], axes)
    north = np.array([rows[1] - rows[0], cols[1] - cols[0]])
    east = np.array([rows[2] - rows[0], cols[2] - cols[0]])
    north, east = north / np.linalg.norm(north), east / np.linalg.norm(east)
    best, score = "none", -9
    for op, M in OPS.items():
        M = np.array(M, float)
        s = (M @ north) @ np.array([-1.0, 0.0]) + (M @ east) @ np.array([0.0, 1.0])
        if s > score:
            best, score = op, s
    return best


# ---- geometry: L1B onto the L1C grid -------------------------------------------------------------------------------
def rpc_image(rpc, lon, lat, h):
    """(line, sample) of ground points with the RPCs (RPC00B term order)."""
    L = (np.asarray(lon, np.float64) - rpc["LonOffset"]) / rpc["LonScale"]
    P = (np.asarray(lat, np.float64) - rpc["LatOffset"]) / rpc["LatScale"]
    L, P = np.broadcast_arrays(L, P)
    Hn = np.broadcast_to((np.asarray(h, np.float64) - rpc["HeightOffset"]) / rpc["HeightScale"], L.shape)
    t = np.stack([np.ones_like(L), L, P, Hn, L * P, L * Hn, P * Hn, L * L, P * P, Hn * Hn, P * L * Hn, L ** 3, L * P * P,
                  L * Hn * Hn, L * L * P, P ** 3, P * Hn * Hn, L * L * Hn, P * P * Hn, Hn ** 3])
    lc, sc = np.asarray(rpc["LineCoefficients"]), np.asarray(rpc["SampleCoefficients"])
    line = np.tensordot(lc[:20], t, 1) / np.tensordot(lc[20:40], t, 1) * rpc["LineScale"] + rpc["LineOffset"]
    samp = np.tensordot(sc[:20], t, 1) / np.tensordot(sc[20:40], t, 1) * rpc["SampleScale"] + rpc["SampleOffset"]
    return line, samp


def to_rowcol(line, samp, axes):
    return (line, samp) if axes == "row=line" else (samp, line)


def l1c_to_l1b(T, crs, shape, rpc, h, axes, step=16):
    """For every pixel of the L1C grid, its (row, col) in the stored L1B: RPCs at a constant height on a coarse grid,
    interpolated."""
    from rasterio.warp import transform as warp_xy
    H, W = shape
    rr = np.arange(0, H + step, step, dtype=np.float64)
    cc = np.arange(0, W + step, step, dtype=np.float64)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    x = T.c + (C + 0.5) * T.a
    y = T.f + (R + 0.5) * T.e
    lon, lat = warp_xy(crs, "EPSG:4326", x.ravel().tolist(), y.ravel().tolist())
    line, samp = rpc_image(rpc, np.asarray(lon), np.asarray(lat), h)
    r, c = to_rowcol(line.reshape(R.shape), samp.reshape(R.shape), axes)
    gr, gc = np.meshgrid(np.arange(H, dtype=np.float32) / step, np.arange(W, dtype=np.float32) / step, indexing="ij")
    return (ndimage.map_coordinates(r.astype(np.float32), [gr, gc], order=1),
            ndimage.map_coordinates(c.astype(np.float32), [gr, gc], order=1))


def warp(a, rows, cols, order=1, fill=0):
    return ndimage.map_coordinates(a, [rows, cols], order=order, mode="constant", cval=fill)


def _nanmedian3(f):
    return ndimage.generic_filter(f, np.nanmedian, size=3, mode="nearest", cval=np.nan)


def displacement(ref, mov, valid, size=256, step=192, min_peak=0.06):
    """Shifts (dy, dx) on a grid of windows with ref(r, c) ~ mov(r + dy, c + dx); outliers against the median of the
    neighbouring windows; filled from the neighbours; at full resolution. Also the share of windows matched and the
    median shift found (the residual, when the two are already placed)."""
    import warnings
    H, W = ref.shape
    ys = list(range(0, max(H - size, 0) + 1, step))
    xs = list(range(0, max(W - size, 0) + 1, step))
    dy = np.full((len(ys), len(xs)), np.nan, np.float32)
    dx = dy.copy()
    tried = 0
    for i, r0 in enumerate(ys):
        for j, c0 in enumerate(xs):
            if valid[r0:r0 + size, c0:c0 + size].mean() < 0.9:
                continue
            tried += 1
            a, b = grad(ref[r0:r0 + size, c0:c0 + size]), grad(mov[r0:r0 + size, c0:c0 + size])
            sy, sx, p = phase_shift(a, b)
            if p >= min_peak:
                dy[i, j], dx[i, j] = sy, sx
    ok = np.isfinite(dy)
    share = ok.sum() / max(tried, 1)
    residual = float(np.median(np.hypot(dy[ok], dx[ok]))) if ok.any() else np.nan
    if ok.sum() < 3:
        return np.zeros(ref.shape, np.float32), np.zeros(ref.shape, np.float32), share, residual
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        my, mx = _nanmedian3(dy), _nanmedian3(dx)
        bad = np.hypot(dy - my, dx - mx) > 2.0
        dy[bad], dx[bad] = np.nan, np.nan
        for _ in range(50):                                     # fill from the neighbours, outwards
            miss = ~np.isfinite(dy)
            if not miss.any():
                break
            fy, fx = _nanmedian3(dy), _nanmedian3(dx)
            dy[miss], dx[miss] = fy[miss], fx[miss]
        dy[~np.isfinite(dy)] = np.nanmedian(dy) if np.isfinite(dy).any() else 0.0
        dx[~np.isfinite(dx)] = np.nanmedian(dx) if np.isfinite(dx).any() else 0.0
    dy, dx = ndimage.median_filter(dy, 3, mode="nearest"), ndimage.median_filter(dx, 3, mode="nearest")
    gy = (np.arange(H, dtype=np.float32) - size / 2) / step
    gx = (np.arange(W, dtype=np.float32) - size / 2) / step
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    return (ndimage.map_coordinates(dy, [GY, GX], order=1, mode="nearest"),
            ndimage.map_coordinates(dx, [GY, GX], order=1, mode="nearest"), share, residual)


def place_l1b(l1c_nir, l1c_valid, T, crs, l1b_nir, rpc, h):
    """(rows, cols) of the L1B for every L1C pixel, the axes convention and the quality of the placement."""
    H, W = l1c_nir.shape
    c0, r0, n = W // 2 - 512, H // 2 - 512, 1024
    best = None
    for axes in ("row=sample", "row=line"):
        rows, cols = l1c_to_l1b(T, crs, (H, W), rpc, h, axes)
        mov = warp(l1b_nir, rows[r0:r0 + n, c0:c0 + n], cols[r0:r0 + n, c0:c0 + n])
        dy, dx, p = phase_shift(grad(l1c_nir[r0:r0 + n, c0:c0 + n]), grad(mov))
        if best is None or p > best[0]:
            best = (p, axes, rows, cols, dy, dx)
    p, axes, rows, cols, dy, dx = best
    rows, cols = shift_fields(rows, cols, np.full((H, W), dy, np.float32), np.full((H, W), dx, np.float32))
    res, share = np.nan, 0.0
    for _ in range(3):
        mov = warp(l1b_nir, rows, cols)
        fdy, fdx, share, res = displacement(l1c_nir, mov, l1c_valid & (mov > 0))
        rows, cols = shift_fields(rows, cols, fdy, fdx)
    mov = warp(l1b_nir, rows, cols)
    _, _, share, res = displacement(l1c_nir, mov, l1c_valid & (mov > 0))
    return rows, cols, dict(axes=axes, global_peak=p, global_shift=(dy, dx), patches_ok=share, residual_px=res)


def shift_fields(rows, cols, dy, dx):
    H, W = rows.shape
    gy, gx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    gy += dy
    gx += dx
    return (ndimage.map_coordinates(rows, [gy, gx], order=1, mode="nearest"),
            ndimage.map_coordinates(cols, [gy, gx], order=1, mode="nearest"))


# ---- comparison ------------------------------------------------------------------------------------------------------
def agreement(a, b):
    """Classes of map b against map a where both have one: share alike, burn IoU, confusion (rows a, columns b)."""
    m = (a < 6) & (b < 6)
    cm = np.bincount(a[m].astype(np.int64) * 6 + b[m], minlength=36).reshape(6, 6)
    ba, bb = np.isin(a, BURN) & m, np.isin(b, BURN) & m
    inter, union, na, nb = int((ba & bb).sum()), int((ba | bb).sum()), int(ba.sum()), int(bb.sum())
    return dict(same=float(np.trace(cm) / max(cm.sum(), 1)), burn_iou=inter / union if union else np.nan,
                burn_precision=inter / nb if nb else np.nan, burn_recall=inter / na if na else np.nan,
                burn_f1=2 * inter / (na + nb) if na + nb else np.nan, burn_inter_px=inter, burn_union_px=union,
                burn_ref_px=na, burn_test_px=nb, compared_px=int(m.sum())), cm


def radiometry(l1c_dn, q, l1b_refl, rows, cols, valid, every=4):
    """Per band, on every 4th pixel of the L1C grid away from the edges: L1B reflectance (placed) against L1C."""
    inner = ndimage.binary_erosion(valid, iterations=12)[::every, ::every]
    r, c = rows[::every, ::every], cols[::every, ::every]
    out = {}
    for k, b in enumerate(BANDS):
        x = warp(l1b_refl[k], r, c)
        y = l1c_dn[k][::every, ::every].astype(np.float32) / q
        m = inner & (x > 0) & (y > 0)
        x, y = x[m], y[m]
        if x.size < 100:
            out[b] = dict(ratio=np.nan, slope=np.nan, r2=np.nan)
            continue
        s = np.random.default_rng(0).choice(x.size, min(x.size, 400000), replace=False)
        slope, icept = np.polyfit(y[s], x[s], 1)
        r2 = np.corrcoef(y[s], x[s])[0, 1] ** 2
        out[b] = dict(ratio=float(np.median(x) / np.median(y)), slope=float(slope), offset=float(icept), r2=float(r2))
    return out


def sea_mask(classes, nir, nir_max=0.08, erode=30, min_px=200_000):
    """Open sea: mapped as water or shadow, dark in the NIR, away from the coast and boats (eroded); its largest part."""
    m = np.isin(classes, (4, 5)) & (nir > 0) & (nir < nir_max)
    m = ndimage.binary_erosion(m, iterations=erode)
    if m.sum() < min_px:
        return None
    lab, n = ndimage.label(m)
    if n > 1:
        size = np.bincount(lab.ravel())
        size[0] = 0
        m = lab == size.argmax()
    return m if m.sum() >= min_px else None


def noise_of(x, m):
    """Noise over a uniform area: robust spread (1.4826 MAD) of the differences between neighbouring pixels / sqrt(2),
    along the columns and along the rows, and the median level."""
    def one(d, mm):
        v = d[mm]
        if v.size < 1000:
            return np.nan
        return float(1.4826 * np.median(np.abs(v - np.median(v))) / math.sqrt(2))
    sc = one(x[:, 1:] - x[:, :-1], m[:, 1:] & m[:, :-1])
    sr = one(x[1:, :] - x[:-1, :], m[1:, :] & m[:-1, :])
    lev = float(np.median(x[m])) if m.any() else np.nan
    sig = float(np.nanmean([sc, sr]))
    return dict(sigma=sig, sigma_along_rows=sc, sigma_along_cols=sr, signal=lev, snr=lev / sig if sig else np.nan,
                pixels=int(m.sum()))


def band_noise(bands, to_refl, mask):
    """Noise per band on each band's own grid (the red edge at half resolution as stored, so that the interpolation to
    the full grid does not hide it); the mask is brought to a coarser grid where all its pixels are in it."""
    import rasterio
    out = {}
    for b in BANDS:
        with rasterio.open(bands[b]) as d:
            dn = d.read(1)
        h, w = dn.shape
        if (h, w) == mask.shape:
            m = mask
        else:
            f = max(1, int(round(mask.shape[1] / w)))
            mm = np.zeros((f * h, f * w), bool)
            hh, ww = min(f * h, mask.shape[0]), min(f * w, mask.shape[1])
            mm[:hh, :ww] = mask[:hh, :ww]
            m = np.ones((h, w), bool)
            for i in range(f):
                for j in range(f):
                    m &= mm[i::f, j::f]
        out[b] = dict(noise_of(to_refl(b, dn), m & (dn > 0)), grid=f"{h}x{w}")
    return out


def burn_ha(m, px_area):
    return float(np.isin(m, BURN).sum() * px_area / 1e4)


def stretch(rgb, valid):
    out = np.zeros(rgb.shape, np.float32)
    for k in range(3):
        v = rgb[k][valid]
        lo, hi = np.percentile(v, [2, 98]) if v.size else (0, 1)
        out[k] = np.clip((rgb[k] - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.9
    out[:, ~valid] = 1.0
    return np.moveaxis(out, 0, -1)


PALETTE = ["#e6e6e6", "#d7191c", "#7b3f00", "#c6d6e8", "#555555", "#2166ac"]


def panels(path, title, l1c_rgb, l1b_rgb, map_c, map_b, f=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})

    def codes(m):
        rgba = np.ones(m.shape + (4,))
        for k, c in enumerate(PALETTE):
            rgba[m == k] = to_rgba(c)
        return rgba
    a, b = map_c[::f, ::f], map_b[::f, ::f]
    both = (a < 6) & (b < 6)
    diff = np.ones(a.shape + (4,))
    diff[both] = to_rgba("#e6e6e6")
    diff[both & (a != b)] = to_rgba("#9a9a9a")
    diff[both & np.isin(a, BURN) & np.isin(b, BURN)] = to_rgba("#67000d")
    diff[both & np.isin(a, BURN) & ~np.isin(b, BURN)] = to_rgba("#2166ac")
    diff[both & ~np.isin(a, BURN) & np.isin(b, BURN)] = to_rgba("#e66101")
    fig, ax = plt.subplots(1, 5, figsize=(22, 5.2))
    tt = ["(a) L1C, true colour", "(b) L1B converted on board, placed on the L1C grid", "(c) map from L1C",
          "(d) map from L1B, placed on the L1C grid", "(e) burn: both / L1C only / L1B only"]
    for k, (x, t) in enumerate(zip([l1c_rgb, l1b_rgb, codes(a), codes(b), diff], tt)):
        ax[k].imshow(x, interpolation="nearest")
        ax[k].set_title(t, fontsize=10.5, loc="left")
        ax[k].set_xticks([]); ax[k].set_yticks([])
    hs = [Patch(fc=c, ec="#808080", label=n) for c, n in zip(PALETTE, ["clear", "fresh burn", "old burn", "cloud",
                                                                        "cloud shadow", "water"])]
    hs += [Patch(fc="#67000d", label="burn in both"), Patch(fc="#2166ac", label="burn only from L1C"),
           Patch(fc="#e66101", label="burn only from L1B"), Patch(fc="#9a9a9a", label="other difference")]
    fig.legend(handles=hs, loc="lower center", ncol=10, frameon=False, fontsize=9.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


# ---- stress test: how far the L1B input can be from the proper conversion before the maps break ----------------
def stress_variants(refl, md, esun, u, sigma=None):
    """(name, group, input) one at a time: the properly converted L1B, degraded in one way each. sigma: the measured
    noise per band (reflectance), for noise in multiples of it."""
    E = np.array([esun[b] for b in BANDS], np.float32)[:, None, None]
    yield "proper conversion", "baseline", refl
    yield "no sun term (U = 1)", "skipped steps", refl / np.float32(u)
    yield "one E_sun for all bands", "skipped steps", refl * (E / E.mean())
    G = np.array([md["gain"][b] for b in BANDS], np.float32)[:, None, None]
    O = np.array([md["offset"][b] for b in BANDS], np.float32)[:, None, None]
    dn = np.where(refl > 0, (refl * E / np.float32(np.pi * u) - O) / G + 1, 0).astype(np.float32)
    yield "raw L1B values / 4094, no conversion", "skipped steps", dn / np.float32(4094.0)
    del dn
    for g in (0.8, 0.9, 1.1, 1.2):
        yield f"all bands x {g:g}", "radiometric error", refl * np.float32(g)
    for g in (0.9, 1.1):
        x = refl.copy()
        x[6] *= np.float32(g)
        yield f"NIR only x {g:g}", "radiometric error", x
    for px in (2, 5, 10):
        x = refl.copy()
        for k in (3, 4, 5):
            x[k] = ndimage.shift(x[k], (px, 0), order=0, mode="nearest")
        yield f"red edge {px} px off", "band alignment", x
    for f in (2, 4):
        H, W = refl.shape[1:]
        Hc, Wc = H // f * f, W // f * f
        x = refl.copy()
        coarse = refl[:, :Hc, :Wc].reshape(7, Hc // f, f, Wc // f, f).mean((2, 4))
        up = coarse
        for _ in range(int(math.log2(f))):
            up = np.stack([upsample2(c) for c in up])
        x[:, :Hc, :Wc] = up[:, :Hc, :Wc]
        x[:, refl[0] == 0] = 0
        yield f"resolution {2.85 * f:.1f} m", "resolution and noise", x
    rng = np.random.default_rng(0)
    for sd in (0.01, 0.03):
        x = rng.standard_normal(refl.shape, dtype=np.float32)
        x *= np.float32(sd)
        x += refl
        np.clip(x, 0.0001, None, out=x)
        x[:, refl[0] == 0] = 0
        yield f"noise {sd * 100:g}% reflectance", "resolution and noise", x
    if sigma is not None:
        s = np.asarray(sigma, np.float32)[:, None, None]
        for k in (1, 2, 4, 8):
            x = rng.standard_normal(refl.shape, dtype=np.float32)
            x *= np.float32(k) * s
            x += refl
            np.clip(x, 0.0001, None, out=x)
            x[:, refl[0] == 0] = 0
            yield f"noise {k} x measured", "noise (measured)", x
        # the red edge as on board: not binned 2 x 2, so about twice the noise of the ground L1B (add sqrt(3) sigma)
        x = refl.copy()
        add = rng.standard_normal((3,) + refl.shape[1:], dtype=np.float32)
        add *= np.float32(math.sqrt(3.0)) * s[3:6]
        x[3:6] += add
        np.clip(x, 0.0001, None, out=x)
        x[:, refl[0] == 0] = 0
        yield "red edge not binned (noise x 2)", "noise (measured)", x


def stress(key, refl, md, esun, u, net, base, px_b, out, sigma=None):
    """Every variant through the network, compared with the map of the properly converted L1B (same grid)."""
    rows, thumbs = [], []
    nb = np.isin(base, BURN)
    for name, group, x in stress_variants(refl, md, esun, u, sigma):
        m = base if group == "baseline" else net.classify(Lazy(x, 1.0))
        g, _ = agreement(base, m)
        b = np.isin(m, BURN)
        both = (base < 6) & (m < 6)
        rows.append(dict(scene=key, variant=name, group=group, same_class=g["same"], burn_iou=g["burn_iou"],
                         burn_ha=burn_ha(m, px_b), burn_ha_proper=burn_ha(base, px_b),
                         burn_inter_px=int((nb & b & both).sum()), burn_union_px=int(((nb | b) & both).sum())))
        thumbs.append((name, m[::8, ::8]))
        print(f"    {name:38s} same class {g['same']:7.2%}   burn IoU {g['burn_iou']:.3f}   burnt "
              f"{rows[-1]['burn_ha']:7.1f} ha (proper {rows[-1]['burn_ha_proper']:.1f})")
        del x
    stress_panels(out / f"{key}_stress.png", key, thumbs)
    return rows


def stress_panels(path, key, thumbs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    n = len(thumbs)
    cols = 6
    fig, ax = plt.subplots((n + cols - 1) // cols, cols, figsize=(3.3 * cols, 3.5 * ((n + cols - 1) // cols)))
    ax = ax.ravel()
    for a in ax:
        a.axis("off")
    for a, (name, m) in zip(ax, thumbs):
        rgba = np.ones(m.shape + (4,))
        for k, c in enumerate(PALETTE):
            rgba[m == k] = to_rgba(c)
        a.imshow(rgba, interpolation="nearest")
        a.set_title(name, fontsize=9, loc="left")
    fig.suptitle(f"{key}: the map of the L1B when its input is degraded", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def stress_summary(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    d = pd.DataFrame(rows)
    d.to_csv(out / "stress.csv", index=False)
    agg = d.groupby(["group", "variant"], sort=False).agg(
        burn_iou=("burn_inter_px", "sum"), union=("burn_union_px", "sum"), same_class=("same_class", "mean"),
        burn_ha=("burn_ha", "sum"), burn_ha_proper=("burn_ha_proper", "sum")).reset_index()
    agg["burn_iou"] = agg.burn_iou / agg.union.where(agg.union > 0)
    agg["burn_area_ratio"] = agg.burn_ha / agg.burn_ha_proper
    agg = agg.drop(columns="union")
    fig, ax = plt.subplots(1, 3, figsize=(16, 0.42 * len(agg) + 1.6), sharey=True)
    y = np.arange(len(agg))[::-1]
    for a, col, title, ref in ((ax[0], "burn_iou", "burn IoU against the proper conversion", 1.0),
                               (ax[1], "burn_area_ratio", "burnt area / burnt area of the proper conversion", 1.0),
                               (ax[2], "same_class", "pixels in the same class (mean of the scenes)", 1.0)):
        a.barh(y, agg[col], color=["#404040" if g == "baseline" else "#8c8c8c" for g in agg.group], height=0.7)
        a.axvline(ref, color="black", lw=0.8)
        a.set_title(title, fontsize=10, loc="left")
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        for yi, v in zip(y, agg[col]):
            if np.isfinite(v):
                a.text(v, yi, f" {v:.2f}" if col != "same_class" else f" {v:.1%}", va="center", fontsize=8)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([f"{v}  [{g}]" for v, g in zip(agg.variant, agg.group)], fontsize=9)
    ax[0].set_xlim(0, 1.15)
    ax[2].set_xlim(min(0.5, float(np.nanmin(agg.same_class)) - 0.05), 1.08)
    fig.suptitle("How far the L1B input can go before the maps break (all acquisitions together)", x=0.01,
                 ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "stress_summary.png", dpi=120, facecolor="white")
    plt.close(fig)
    pd.set_option("display.width", 200)
    print("\nstress test, all acquisitions together:\n" + agg.round(3).to_string(index=False))


# ---- settings of the delivered network ----------------------------------------------------------------------------
def _search(root, pattern):
    for base in ("deliveries", "argos_app", "models", "."):
        hits = [p for p in glob.glob(f"{root}/{base}/**/{pattern}", recursive=True) if ".ipynb_checkpoints" not in p]
        if hits:
            return hits
    return []


def delivered_model(root):
    xmls = _search(root, "burnscar_pynas_r2f4.xml")
    if not xmls:
        raise SystemExit("burnscar_pynas_r2f4.xml not found under the repository: give it with --model")
    return Path(sorted(xmls, key=lambda p: ("L1C" not in p, len(p)))[0])


def delivered_settings(root):
    """mean, std and clip of the delivered normalisation, from a model_input.json of the delivery (L1C package)."""
    cands = sorted(_search(root, "model_input.json"), key=lambda p: ("L1C" not in p, len(p)))

    def find(o):
        if isinstance(o, dict):
            if "mean" in o and "std" in o:
                return o
            for k in sorted(o, key=lambda k: "L1C" not in str(k)):
                r = find(o[k])
                if r:
                    return r
        return None
    for p in cands:
        s = find(json.load(open(p)))
        if s:
            return Path(p), s
    raise SystemExit("no model_input.json with mean and std found under the repository: give it with --settings")


def training_stack(root, key):
    sat, t = key.split("_")
    hits = sorted(glob.glob(f"{root}/data/heo/images/{sat}_*_{t}_*_img.tif"))
    hits = [h for h in hits if "_1C" in Path(h).name] or hits
    return Path(hits[0]) if hits else None


def flatsat_map(root, key):
    p = Path(root, "results", "flatsat_20261123", "maps", f"{key}_flatsat_classes.tif")
    return p if p.exists() else None


def same_grid_compare(a, Ta, b, Tb):
    """Pixels of b on the grid of a (same CRS and pixel size): (a_part, b_part) over their overlap, or None."""
    if abs(Ta.a - Tb.a) > 1e-6 or abs(Ta.e - Tb.e) > 1e-6:
        return None
    dc, dr = (Tb.c - Ta.c) / Ta.a, (Tb.f - Ta.f) / Ta.e
    if abs(dc - round(dc)) > 0.01 or abs(dr - round(dr)) > 0.01:
        return None
    dr, dc = int(round(dr)), int(round(dc))
    r0, c0 = max(0, dr), max(0, dc)
    r1, c1 = min(a.shape[-2], dr + b.shape[-2]), min(a.shape[-1], dc + b.shape[-1])
    if r1 <= r0 or c1 <= c0:
        return None
    return a[..., r0:r1, c0:c1], b[..., r0 - dr:r1 - dr, c0 - dc:c1 - dc]


# ---- main -----------------------------------------------------------------------------------------------------------
def load_network(root, model=None, settings=None):
    root = Path(root)
    xml = Path(model) if model else delivered_model(root)
    sp, st = (Path(settings), json.load(open(settings))) if settings else delivered_settings(root)
    print(f"model {xml}\nnormalisation {sp}: clip {st.get('clip')}, mean {np.round(st['mean'], 4).tolist()}, "
          f"std {np.round(st['std'], 4).tolist()}")
    return Network(xml, st)


def measure_noise(folder, out, net, only=None):
    """First pass: the noise of L1B and L1C over open sea, in every acquisition where enough open sea is mapped.
    Returns the L1B noise per band (reflectance, mean of the acquisitions) for the stress test, or None."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, z in pairs(folder, only).items():
        print(f"==== noise: {key}")
        try:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                bc, xc = unpack(z["1C"], Path(tmp, "1C"))
                bb, xb = unpack(z["1B"], Path(tmp, "1B"))
                mc, mb = metadata(xc), metadata(xb)
                esun, q = mc["esun"], mc.get("quantification", 4094.0)
                dn, _, _ = l1c_stack(bc)
                mask_c = sea_mask(net.classify(Lazy(dn, 1.0 / q)), dn[6].astype(np.float32) / q)
                del dn
                refl_b, info = l1b_reflectance(bb, mb, esun)
                mask_b = sea_mask(net.classify(Lazy(refl_b, 1.0)), refl_b[6])
                del refl_b
                u = info["u"]

                def conv(b, dn_, u=u, mb=mb, esun=esun):
                    return np.float32(np.pi * u / esun[b] * mb["gain"][b]) * (dn_.astype(np.float32) - 1.0) \
                        + np.float32(np.pi * u / esun[b] * mb["offset"][b])
                for level, mask, bands, f in (("L1B", mask_b, bb, conv),
                                              ("L1C", mask_c, bc, lambda b, d_: d_.astype(np.float32) / q)):
                    if mask is None:
                        print(f"  {level}: not enough open sea")
                        continue
                    for b, v in band_noise(bands, f, mask).items():
                        rows.append(dict(scene=key, level=level, band=NAMES[BANDS.index(b)], **v))
                    print(f"  {level}: sea {int(mask.sum()):,} px; noise per band (reflectance): " + ", ".join(
                        f"{r['band']} {r['sigma']:.4f}" for r in rows if r["scene"] == key and r["level"] == level))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  {key}: noise not measured ({e})")
    if not rows:
        print("no open sea found: the stress test keeps only the absolute noise levels")
        return None
    d = pd.DataFrame(rows)
    d.to_csv(out / "noise.csv", index=False)
    t = d.pivot_table(index="band", columns="level", values=["sigma", "signal", "snr"], aggfunc="mean").reindex(NAMES)
    pd.set_option("display.width", 200)
    print("\nnoise over open sea, mean of the acquisitions (reflectance):\n" + t.round(5).to_string())
    l1b = d[d.level == "L1B"].groupby("band").sigma.mean().reindex(NAMES)
    if l1b.isna().any():
        return None
    json.dump(dict(zip(NAMES, l1b.tolist())), open(out / "stress_noise_sigma.json", "w"), indent=1)
    return l1b.to_numpy(np.float32)


def run(folder, out, net, root=".", only=None, do_stress=True, sigma=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P = pairs(folder, only)
    print(f"{len(P)} acquisitions with L1B and L1C: {', '.join(P)}\n")
    rows_out, consts = [], {}
    stress_rows = [] if do_stress else None
    for key, z in P.items():
        print(f"==== {key}")
        rec = dict(scene=key, l1b=z["1B"].name, l1c=z["1C"].name)
        try:
            run_one(key, z, rec, root, out, net, consts, stress_rows, sigma)
        except Exception as e:
            import traceback
            traceback.print_exc()
            rec["error"] = repr(e)
            print(f"  {key}: stopped ({e}); going on with the next acquisition")
        rows_out.append(rec)
        pd.DataFrame(rows_out).to_csv(out / "summary.csv", index=False)
    finish(rows_out, consts, out)
    if stress_rows:
        stress_summary(stress_rows, out)
    return rows_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the L1B and L1C zips")
    ap.add_argument("--out", default="results/l1b_l1c_test_v3")
    ap.add_argument("--only", help="only the acquisitions whose name contains this")
    ap.add_argument("--model", help="the IR (.xml); default: burnscar_pynas_r2f4.xml of the delivery")
    ap.add_argument("--settings", help="model_input.json; default: the one of the L1C delivery")
    ap.add_argument("--root", default=".", help="the repository (to find the model, the training stacks and maps)")
    ap.add_argument("--no-stress", action="store_true", help="skip the stress test of the L1B input")
    ap.add_argument("--no-noise", action="store_true", help="skip the noise pass (stress test with absolute noise only)")
    a = ap.parse_args()
    net = load_network(a.root, a.model, a.settings)
    sigma = None if (a.no_stress or a.no_noise) else measure_noise(a.folder, a.out, net, a.only)
    run(a.folder, a.out, net, a.root, a.only, not a.no_stress, sigma)


def run_one(key, z, rec, root, out, net, consts, stress_rows=None, sigma=None):
    import rasterio
    if True:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            bc, xc = unpack(z["1C"], Path(tmp, "1C"))
            bb, xb = unpack(z["1B"], Path(tmp, "1B"))
            mc, mb = metadata(xc), metadata(xb)
            esun = mc["esun"]                                   # a constant of the sensor: from L1C, kept in the app
            consts[key] = dict(esun=esun, gain=mb["gain"], offset=mb["offset"], u_l1c=mc["u"])
            u_calc = u_factor(mb["start"], mb["sun_elevation"])
            u_l1c = mc["u"].get(REF)
            rec.update(date=mb["start"].strftime("%Y-%m-%d %H:%M"), sun_elevation_l1b=mb["sun_elevation"],
                       sun_elevation_l1c=mc.get("sun_elevation"), d2=earth_sun_d(mb["start"]) ** 2, u_l1c=u_l1c,
                       u_calc=u_calc, u_calc_over_l1c=u_calc / u_l1c if u_l1c else np.nan,
                       sun_elevation_implied_by_u_l1c=implied_elevation(mb["start"], u_l1c) if u_l1c else np.nan)
            print(f"  U = d^2 / cos(zenith): {u_calc:.5f} from the L1B date and sun elevation "
                  f"({mb['sun_elevation']:.2f} deg); in the L1C metadata {u_l1c} (ratio {rec['u_calc_over_l1c']:.4f}); "
                  f"the U of the L1C needs a sun elevation of {rec['sun_elevation_implied_by_u_l1c']:.2f} deg")
            # L1C, as in training
            dn, T, crs = l1c_stack(bc)
            q = mc.get("quantification", 4094.0)
            valid_c = (dn > 0).any(0)
            t0 = time.perf_counter()
            map_c = net.classify(Lazy(dn, 1.0 / q))
            rec["infer_l1c_s"] = time.perf_counter() - t0
            ts = training_stack(root, key)
            if ts is not None:
                with rasterio.open(ts) as d:
                    tr, Tt = d.read(), d.transform
                pair = same_grid_compare(dn, T, tr[-7:] if tr.shape[0] >= 7 else tr, Tt)
                if pair is not None:
                    x, y = pair
                    rec["training_stack_identical"] = float((x == y).mean())
                    rec["training_stack_mean_abs_diff"] = float(np.abs(x.astype(np.int32) - y).mean())
                    print(f"  L1C stack against the training stack: {rec['training_stack_identical']:.2%} of the values "
                          f"identical, mean difference {rec['training_stack_mean_abs_diff']:.2f}")
                del tr
            fm = flatsat_map(root, key)
            if fm is not None:
                with rasterio.open(fm) as d:
                    pair = same_grid_compare(map_c, T, d.read(1), d.transform)
                if pair is not None:
                    g, _ = agreement(pair[1], pair[0])
                    rec["l1c_vs_flatsat_same"] = g["same"]
                    print(f"  map from L1C here against the flatsat map: {g['same']:.2%} of the pixels alike")
            # L1B, as on board
            refl_b, info = l1b_reflectance(bb, mb, esun)
            H, W = info["shape"]
            rec["convert_s"] = info["seconds"]
            rec["convert_s_per_4096_chip"] = info["seconds"] * 4096 * 4096 / (H * W)
            shifts = measure_shifts(refl_b)
            for b, (dy, dx, n) in shifts.items():
                rec[f"shift_{NAMES[BANDS.index(b)]}_px"] = f"{dy:+.2f}/{dx:+.2f}"
            print(f"  L1B {H} x {W} px, converted in {info['seconds']:.1f} s "
                  f"({rec['convert_s_per_4096_chip']:.1f} s per 4096 x 4096 chip); bands left against red after the "
                  f"conversion (rows/cols): " + ", ".join(f"{NAMES[BANDS.index(b)]} {v[0]:+.1f}/{v[1]:+.1f}"
                                                         for b, v in shifts.items() if b != REF))
            # placement on the L1C grid
            h = mb["rpc"]["HeightOffset"]
            rows, cols, geo = place_l1b(dn[6].astype(np.float32) / q, valid_c, T, crs, refl_b[6], mb["rpc"], h)
            rec.update(geometry_axes=geo["axes"], geometry_peak=geo["global_peak"],
                       geometry_patches_ok=geo["patches_ok"], geometry_residual_px=geo["residual_px"])
            print(f"  placement: L1B {geo['axes']}, correlation peak {geo['global_peak']:.3f}, "
                  f"{geo['patches_ok']:.0%} of the windows matched, residual {geo['residual_px']:.2f} px")
            if geo["global_peak"] < 0.05 or geo["patches_ok"] < 0.2:
                print("  the L1B could not be placed on the L1C grid: the comparisons on the grid are not meaningful")
                rec["placement_failed"] = True
            rad = radiometry(dn, q, refl_b, rows, cols, valid_c)
            for b, v in rad.items():
                n = NAMES[BANDS.index(b)]
                rec[f"refl_ratio_{n}"], rec[f"refl_r2_{n}"] = v["ratio"], v["r2"]
            kb = {b: mc["u"].get(b, mc["u"][REF]) / info["u"] for b in BANDS}     # U of L1C over U computed
            for b, v in rad.items():
                rec[f"refl_ratio_{NAMES[BANDS.index(b)]}_u_l1c"] = v["ratio"] * kb[b]
            print("  reflectance L1B / L1C, median ratio (R2), with U computed: " + ", ".join(
                f"{NAMES[BANDS.index(b)]} {v['ratio']:.3f} ({v['r2']:.3f})" for b, v in rad.items())
                + "; with the U of the L1C: " + ", ".join(f"{NAMES[BANDS.index(b)]} {v['ratio'] * kb[b]:.3f}"
                                                        for b, v in rad.items()))
            op = north_up(mb["rpc"], geo["axes"], (H, W), h)
            rec["north_up_turn"] = op
            if op != "none":
                print(f"  note: the stored L1B is not north up ({op} would turn it); the network sees it as stored")
            px_b = (mb["gsd"][0] * mb["gsd"][1]) if mb.get("gsd") else (2.5 * 2.5)
            px_c = abs(T.a * T.e)
            rec["l1c_burn_ha"] = burn_ha(map_c, px_c)
            # the network on L1B: with U computed on board, and with the U of the L1C metadata (as if IRIDE gave it)
            k_l1c = np.array([kb[b] for b in BANDS], np.float32)[:, None, None]
            maps_b = {}
            gsd = mb.get("gsd") or (2.852, 2.835)
            what = {"u_calc": "U computed on board, native pixel", "u_l1c": "U of the L1C metadata, native pixel",
                    "u_calc_2p5m": "U computed on board, resampled to 2.5 m"}
            for name in ("u_calc", "u_l1c", "u_calc_2p5m"):
                t0 = time.perf_counter()
                if name == "u_calc_2p5m":
                    refl_r, zr, zc = to_pixel(refl_b, gsd, 2.5)
                    m = net.classify(Lazy(refl_r, 1.0))
                    del refl_r
                    placed = warp(m, (rows + 0.5) * np.float32(zr) - 0.5, (cols + 0.5) * np.float32(zc) - 0.5,
                                  order=0, fill=NODATA_OUT)
                    px_v = 2.5 * 2.5
                else:
                    m = net.classify(Lazy(refl_b, 1.0 if name == "u_calc" else k_l1c))
                    placed = warp(m, rows, cols, order=0, fill=NODATA_OUT)
                    px_v = px_b
                rec[f"infer_l1b_{name}_s"] = time.perf_counter() - t0
                placed[~valid_c] = NODATA_OUT
                g, cm = agreement(map_c, placed)
                rec[f"l1b_{name}_burn_ha"] = burn_ha(m, px_v)
                rec[f"l1b_{name}_burn_ha_on_l1c_grid"] = burn_ha(placed, px_c)
                rec[f"l1b_{name}_same_class"] = g["same"]
                for k_ in ("burn_iou", "burn_precision", "burn_recall", "burn_f1", "burn_inter_px", "burn_union_px",
                           "burn_ref_px", "burn_test_px"):
                    rec[f"l1b_{name}_{k_}"] = g[k_]
                maps_b[name] = (m, placed)
                print(f"  L1B, {what[name]}: {g['same']:.2%} of the pixels in the same class as from L1C; burn IoU "
                      f"{g['burn_iou']:.3f}, precision {g['burn_precision']:.3f}, recall {g['burn_recall']:.3f} "
                      f"(L1C as reference); burnt area {rec[f'l1b_{name}_burn_ha']:.1f} ha (L1C {rec['l1c_burn_ha']:.1f} ha)")
            if stress_rows is not None:
                print("  stress test (against the map of the properly converted L1B, on the L1B grid):")
                stress_rows += stress(key, refl_b, mb, esun, info["u"], net, maps_b["u_calc"][0], px_b, out, sigma)
            # outputs
            prof = dict(driver="GTiff", count=1, dtype="uint8", crs=crs, transform=T, nodata=NODATA_OUT,
                        compress="deflate", height=map_c.shape[0], width=map_c.shape[1])
            best = "u_calc"
            with rasterio.open(out / f"{key}_map_from_l1c.tif", "w", **prof) as d:
                d.write(map_c, 1)
            with rasterio.open(out / f"{key}_map_from_l1b_on_l1c_grid.tif", "w", **prof) as d:
                d.write(maps_b[best][1], 1)
            with rasterio.open(out / f"{key}_map_from_l1b_2p5m_on_l1c_grid.tif", "w", **prof) as d:
                d.write(maps_b["u_calc_2p5m"][1], 1)
            np.save(out / f"{key}_map_from_l1b_sensor_geometry.npy", maps_b[best][0])
            f = 6
            rgb_c = stretch(dn[[2, 1, 0], ::f, ::f].astype(np.float32) / q, valid_c[::f, ::f])
            rb = np.stack([warp(refl_b[k], rows[::f, ::f], cols[::f, ::f]) for k in (2, 1, 0)])
            rgb_b = stretch(rb, valid_c[::f, ::f] & (rb > 0).all(0))
            panels(out / f"{key}_l1b_vs_l1c.png", f"{key}: L1B converted with the on-board steps against L1C",
                   rgb_c, rgb_b, map_c, maps_b[best][1], f)
            del dn, refl_b, rows, cols, maps_b, map_c


def finish(rows_out, consts, out):
    json.dump({k: {kk: {str(b): v for b, v in vv.items()} for kk, vv in c.items()} for k, c in consts.items()},
              open(out / "coefficients.json", "w"), indent=1)
    S = pd.DataFrame(rows_out).set_index("scene")
    V = []
    for name in ("u_calc", "u_l1c", "u_calc_2p5m"):
        c = {k: f"l1b_{name}_{k}" for k in ("burn_inter_px", "burn_union_px", "burn_ref_px", "burn_test_px",
                                            "same_class", "burn_ha_on_l1c_grid")}
        if not all(v in S for v in c.values()):
            continue
        i, u_, r_, t_ = (float(S[c[k]].sum()) for k in ("burn_inter_px", "burn_union_px", "burn_ref_px", "burn_test_px"))
        V.append(dict(variant=name, pooled_burn_iou=i / u_ if u_ else np.nan,
                      pooled_burn_f1=2 * i / (r_ + t_) if r_ + t_ else np.nan,
                      pooled_burn_precision=i / t_ if t_ else np.nan, pooled_burn_recall=i / r_ if r_ else np.nan,
                      min_burn_iou=float(S[f"l1b_{name}_burn_iou"].min()), max_burn_iou=float(S[f"l1b_{name}_burn_iou"].max()),
                      mean_same_class=float(S[c["same_class"]].mean()),
                      burn_ha_l1b_on_l1c_grid=float(S[c["burn_ha_on_l1c_grid"]].sum()),
                      burn_ha_l1c=float(S["l1c_burn_ha"].sum()) if "l1c_burn_ha" in S else np.nan))
    if V:
        pd.DataFrame(V).to_csv(out / "l1b_variants.csv", index=False)
        print("\nL1B against L1C, the three variants, all acquisitions together (L1C as reference):\n"
              + pd.DataFrame(V).set_index("variant").round(3).T.to_string())
    show = [c for c in ("u_calc_over_l1c", "sun_elevation_l1c", "sun_elevation_implied_by_u_l1c", "geometry_residual_px", "refl_ratio_red", "refl_r2_red", "refl_ratio_nir",
                        "refl_r2_nir", "l1c_burn_ha", "l1b_u_calc_burn_ha", "l1b_u_l1c_burn_ha",
                        "l1b_u_calc_same_class", "l1b_u_l1c_same_class", "l1b_u_calc_burn_iou", "l1b_u_l1c_burn_iou",
                        "l1b_u_calc_2p5m_burn_iou", "l1b_u_calc_2p5m_burn_ha",
                        "convert_s_per_4096_chip") if c in S]
    pd.set_option("display.width", 250)
    print("\n" + S[show].round(3).T.to_string())
    print(f"\nresults: {out}/summary.csv (everything per acquisition), coefficients.json (gains, offsets, E_sun), "
          f"*_l1b_vs_l1c.png (panels), *_map_from_*.tif")


if __name__ == "__main__":
    main()
