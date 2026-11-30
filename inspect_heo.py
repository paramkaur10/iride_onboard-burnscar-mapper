#!/usr/bin/env python3
"""Look inside HEO L1B and L1C product zips: their files, the band GeoTIFFs, the metadata needed to turn L1B radiance
into reflectance, and how the L1B values relate to the L1C values of the same scene.

    python inspect_heo.py data/new_test_serco > heo_inspect.txt              # the scene 20260824T122543
    python inspect_heo.py data/new_test_serco 20260813T122658 > heo_inspect.txt
"""
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import rasterio

KEYS = re.compile(r"radian|reflect|gain|offset|scal|factor|calib|irradian|esun|solar|sun|zenith|elevation|azimuth|"
                  r"earth|distance|quantif|nodata|no_data|fill|unit|bias|coef|wavelength|time|date|angle|epsg|crs|"
                  r"geometr|ortho|rpc|lat|lon", re.I)
META = (".xml", ".json", ".txt", ".mtd", ".met", ".hdr", ".kml", ".csv", ".ini", ".yaml", ".yml", ".properties")


def open_band(z, member, tmp):
    try:
        return rasterio.open(f"zip://{z.resolve()}!/{member}")
    except Exception:
        with zipfile.ZipFile(z) as f:
            return rasterio.open(f.extract(member, tmp))


def sample(d, step=8):
    a = d.read(1, out_shape=(max(1, d.height // step), max(1, d.width // step)))
    return a.ravel()


def describe(z, tmp):
    print("=" * 110)
    print(z.name)
    out = {}
    with zipfile.ZipFile(z) as f:
        infos = f.infolist()
        print(f"\n  {len(infos)} files:")
        for i in infos:
            print(f"    {i.file_size / 1e6:10.3f} MB  {i.filename}")
        for i in infos:
            if i.filename.lower().endswith(META) and i.file_size < 20e6:
                lines = f.read(i.filename).decode("utf-8", "replace").splitlines()
                hits = [l.strip() for l in lines if KEYS.search(l)]
                print(f"\n  --- {i.filename}: {len(lines)} lines, {len(hits)} with calibration, geometry or time keys")
                for l in hits[:250]:
                    print("    " + l[:240])
                if len(hits) > 250:
                    print(f"    ... {len(hits) - 250} more")
        tifs = [i.filename for i in infos if i.filename.lower().endswith((".tif", ".tiff"))]
    for n in tifs:
        try:
            with open_band(z, n, tmp) as d:
                print(f"\n  --- {n}")
                print(f"    {d.count} band(s) {d.dtypes[0]}, {d.height} x {d.width} px, nodata {d.nodata}, "
                      f"descriptions {d.descriptions}")
                print(f"    crs {d.crs}, transform {tuple(round(v, 4) for v in tuple(d.transform)[:6])}, "
                      f"rpcs {'yes' if d.rpcs else 'no'}, gcps {len(d.gcps[0]) if d.gcps and d.gcps[0] else 0}")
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
                        print(f"    tag{'[' + ns + ']' if ns else ''} {k} = {str(v)[:200]}")
                for k, v in list(d.tags(1).items())[:40]:
                    print(f"    band tag {k} = {str(v)[:200]}")
                a = sample(d)
                nz = a[a > 0]
                q = np.percentile(nz, [0, 1, 10, 50, 90, 99, 100]) if nz.size else [np.nan] * 7
                print(f"    values (every 8th px): zero {1 - nz.size / max(a.size, 1):.1%}, min/p1/p10/median/p90/p99/max "
                      + " / ".join(f"{v:.1f}" for v in q))
                m = re.search(r"B(\d\d)", Path(n).name)
                if m and nz.size:
                    out[int(m.group(1))] = nz
        except Exception as e:
            print(f"\n  --- {n}: could not read ({e})")
    return out


def main():
    folder = Path(sys.argv[1])
    scene = sys.argv[2] if len(sys.argv) > 2 else "20260824T122543"
    zips = sorted(folder.glob("*.zip"))
    print(f"{len(zips)} zips in {folder}:")
    for z in zips:
        print(f"  {z.stat().st_size / 1e6:8.0f} MB  {z.name}")
    pair = {lvl: next((z for z in zips if scene in z.name and f"_{lvl}ST_" in z.name), None) for lvl in ("1B", "1C")}
    with tempfile.TemporaryDirectory() as tmp:
        vals = {lvl: describe(z, tmp) if z else {} for lvl, z in pair.items()}
    print("=" * 110)
    print(f"L1C against L1B, scene {scene}, per band (quantiles 1-99 of the non-zero values; the two products cover "
          f"the scene in different geometry, so this compares the distributions, not pixel by pixel)")
    qs = np.arange(1, 100)
    for b in sorted(set(vals["1B"]) & set(vals["1C"])):
        x, y = np.percentile(vals["1B"][b], qs), np.percentile(vals["1C"][b], qs)
        slope, icept = np.polyfit(x, y, 1)
        r2 = 1 - ((y - (slope * x + icept)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"  B{b:02d}: L1C = {slope:.5f} x L1B {icept:+.2f}   R2 {r2:.5f}   median ratio "
              f"{np.median(vals['1C'][b]) / np.median(vals['1B'][b]):.5f}")


if __name__ == "__main__":
    main()
