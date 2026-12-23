"""Is the radiometry of a ground HEO product physically plausible? The TOA reflectance spectrum of every L1B and L1C.

For each product (zips or unpacked folders, searched recursively): the median TOA reflectance per band, blue..NIR, over
all valid pixels and over vegetation (pixels with NIR/red > 2 in that product), read at 1/8 resolution. L1B: radiance
= GAIN x (DN - 1) + OFFSET from its XML, reflectance = pi L U / E_sun with U = d^2 / sin(sun elevation), the sun
computed from the RPC centre and the start time (the XML elevation is printed beside it). L1C: DN / QUANTIFICATION.

Land cannot have a red-edge spectrum that zig-zags: over vegetation, reflectance rises from red edge 1 to red edge 3
and red edge 3 is close to NIR. The script flags a product when, over vegetation, re3/re2 < 0.8, re2/re1 < 0.8 or
NIR/re3 outside 0.7-1.5: its gains (L1B) or its bands are then wrong. From the repository root:

    python l1b_onboard_1_2_2/ground_spectra.py data/new_test_serco results/l1b_1_2_2/loom_vs_ground/ground_unpacked \
        --out results/l1b_1_2_2/ground_spectra.csv
"""
import argparse
import datetime as dt
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
ESUN = [2081.0, 1815.0, 1555.0, 1424.0, 1286.0, 1181.0, 1027.0]
PROD = re.compile(r"(IMH\d\d)_(1B|1C)ST_+\w+?_(\d{8}T\d{6})_")
F = 8


def sun_elevation(t, lat, lon):
    """NOAA solar position (degrees)."""
    jd = (t - dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)).total_seconds() / 86400 + 2451545.0
    T = (jd - 2451545) / 36525
    r = math.radians
    L0 = (280.46646 + T * (36000.76983 + 0.0003032 * T)) % 360
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (math.sin(r(M)) * (1.914602 - T * (0.004817 + 0.000014 * T)) + math.sin(r(2 * M)) * (0.019993 - 0.000101 * T)
         + 0.000289 * math.sin(r(3 * M)))
    lam = L0 + C - 0.00569 - 0.00478 * math.sin(r(125.04 - 1934.136 * T))
    eps = 23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60 + 0.00256 * math.cos(r(125.04 - 1934.136 * T))
    dec = math.degrees(math.asin(math.sin(r(eps)) * math.sin(r(lam))))
    y = math.tan(r(eps / 2)) ** 2
    eot = 4 * math.degrees(y * math.sin(2 * r(L0)) - 2 * e * math.sin(r(M)) + 4 * e * y * math.sin(r(M)) * math.cos(2 * r(L0))
                           - 0.5 * y * y * math.sin(4 * r(L0)) - 1.25 * e * e * math.sin(2 * r(M)))
    tst = (t.hour * 60 + t.minute + t.second / 60 + eot + 4 * lon) % 1440
    ha = tst / 4 - 180
    z = math.degrees(math.acos(math.sin(r(lat)) * math.sin(r(dec)) + math.cos(r(lat)) * math.cos(r(dec)) * math.cos(r(ha))))
    return 90 - z


def products(paths):
    """[(name, level, {band: gdal path}, xml reader)] from zips (read in place) and folders."""
    out = []
    for p in map(Path, paths):
        zips = [p] if p.suffix == ".zip" else sorted(p.rglob("*.zip"))
        for z in zips:
            if not PROD.search(z.name):
                continue
            with zipfile.ZipFile(z) as zz:
                names = zz.namelist()
            bands = {int(m.group(1)): f"/vsizip/{z}/{n}" for n in names if (m := re.search(r"\.B0(\d)\.tif$", n))}
            xml = [n for n in names if n.endswith(".xml") and PROD.search(Path(n).name)]
            if xml:
                out.append((z.stem, PROD.search(z.name).group(2), bands, ("zip", z, sorted(xml, key=len)[0])))
        if p.is_dir():
            for b7 in sorted(p.rglob("*.B07.tif")):
                if not PROD.search(b7.name):
                    continue
                stem = b7.name.split(".B07")[0]
                bands = {k: str(q) for k in range(1, 8) for q in b7.parent.glob(f"{stem}.B0{k}.tif")}
                xml = [x for d in (b7.parent, b7.parent.parent) for x in d.glob(f"{stem}*.xml")]
                if xml:
                    out.append((stem, PROD.search(stem).group(2), bands, ("file", xml[0], None)))
    seen, res = set(), []
    for o in out:                                   # a product both zipped and unpacked: once
        if o[0] not in seen:
            seen.add(o[0])
            res.append(o)
    return res


def read_small(path, shape=None):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as d:
        H, W = shape or (d.height // F, d.width // F)
        return d.read(1, out_shape=(H, W), resampling=Resampling.average).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="folders or zips of ground L1B/L1C products")
    ap.add_argument("--out", default="results/l1b_1_2_2/ground_spectra.csv")
    a = ap.parse_args()
    import tempfile
    import l1b_l1c_test as T
    rows = []
    for name, level, bands, (kind, src, member) in products(a.paths):
        if len(bands) < 7:
            print(f"{name}: bands {sorted(bands)}: skipped")
            continue
        if kind == "zip":
            with zipfile.ZipFile(src) as z, tempfile.NamedTemporaryFile(suffix=".xml") as f:
                f.write(z.read(member))
                f.flush()
                md = T.metadata(f.name)
        else:
            md = T.metadata(src)
        shape = None
        stack = []
        for b in range(1, 8):
            v = read_small(bands[b], shape)
            shape = shape or v.shape
            stack.append(v)
        X = np.stack(stack)
        valid = (X > 0).all(0)
        rec = dict(product=name, level=level)
        if level == "1B":
            rpc = md.get("rpc")
            start = md.get("start")
            el = sun_elevation(start, rpc["LatOffset"], rpc["LonOffset"]) if rpc and start else md.get("sun_elevation")
            d = T.earth_sun_d(start)
            u = d * d / math.sin(math.radians(el))
            rec.update(sun_elevation_computed=round(el, 2), sun_elevation_xml=md.get("sun_elevation"))
            R = np.stack([math.pi * u / md["esun"].get(b + 1, ESUN[b]) * (md["gain"][b + 1] * (X[b] - 1) + md["offset"].get(b + 1, 0))
                          for b in range(7)])
            for b in range(7):
                rec[f"gain_{NAMES[b]}"] = md["gain"][b + 1]
        else:
            q = md.get("quantification", 10000.0)
            R = X / q
            rec.update(sun_elevation_xml=md.get("sun_elevation"))
        veg = valid & (R[6] > 2 * R[2]) & (R[6] > 0.15)
        rec.update(valid_px=int(valid.sum()), veg_px=int(veg.sum()))
        for b in range(7):
            rec[f"rho_{NAMES[b]}"] = float(np.median(R[b][valid])) if valid.any() else np.nan
            rec[f"veg_{NAMES[b]}"] = float(np.median(R[b][veg])) if veg.sum() > 50 else np.nan
        v = [rec[f"veg_{n}"] for n in NAMES]
        rec.update(re2_re1=v[4] / v[3], re3_re2=v[5] / v[4], nir_re3=v[6] / v[5], re1_red=v[3] / v[2])
        bad = (rec["re3_re2"] < 0.8) or (rec["re2_re1"] < 0.8) or not (0.7 <= rec["nir_re3"] <= 1.5)
        rec["flag"] = "IMPLAUSIBLE red edge" if bad else ("ok" if np.isfinite(rec["re3_re2"]) else "no vegetation")
        rows.append(rec)
        print(f"{name} ({level}): vegetation spectrum " + " ".join(f"{n} {x:.3f}" for n, x in zip(NAMES, v))
              + f"  -> {rec['flag']}", flush=True)
    if not rows:
        sys.exit("no products found")
    D = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print("\nover vegetation (NIR/red > 2): ratios of neighbouring red-edge bands, which land keeps near or above 1")
    print(D[["product", "level", "veg_px", "re1_red", "re2_re1", "re3_re2", "nir_re3", "flag"]].round(2).to_string(index=False))
    g = [c for c in D.columns if c.startswith("gain_")]
    if g:
        print("\nL1B gains in the XML:")
        print(D[D.level == "1B"][["product", "sun_elevation_xml", "sun_elevation_computed"] + g].to_string(index=False))
    print(f"\n{a.out}")


if __name__ == "__main__":
    main()
