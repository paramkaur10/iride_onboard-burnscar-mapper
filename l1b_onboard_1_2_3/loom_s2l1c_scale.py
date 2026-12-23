"""The scale of each band of the on-board L1B, measured against Sentinel-2 L1C (top of atmosphere), chip by chip.

The earlier check (loom_s2_scale.py) used Sentinel-2 L2A, which is surface reflectance (the atmosphere biases blue and
green), and compared 32-px blocks without aligning the chip to Sentinel-2 first. The chip grids are 70-140 m off
(IMH08 chip-0 against its ground L1B), more than a 90 m block, which is why only one chip correlated. This version:
  1. registers the bands of each chip with the app itself (the same code that runs on board);
  2. takes the nearest clear Sentinel-2 L1C (TOA) within --days, read from Google Cloud's public Sentinel-2 archive
     (anonymous), clear sky from the matching L2A scene classification (Earth Search);
  3. aligns the chip to Sentinel-2 in 4 strips of rows (phase correlation of NIR at 1/4 resolution, ~11 m);
  4. compares blocks of 16 x 16 quarter-pixels (~180 m) that are clear and homogeneous: on-board value against the
     radiance that the Sentinel-2 TOA reflectance gives at the HEO sun, L = rho x E_sun / (pi x U);
  5. per band: the scale k (value = k x L), its spread over the blocks and the correlation; then k relative to NIR
     and to red (the inter-band calibration the maps need within 2-3%), and over the chips.
Sentinel-2 and HEO bands are not identical, and the two images are taken on different days and hours, so expect a few
per cent per band from each chip; agreement between chips and satellites is the test. Minutes, needs the internet.
From the repository root, after run_l1b_1_2_3.sh (the app in argos_app/burnscar_l1b):

    python l1b_onboard_1_2_3/loom_s2l1c_scale.py --days 10    # -> results/l1b_1_2_3/s2l1c_scale.csv, .log
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "paper_fill"))
APP = Path("argos_app/burnscar_l1b/app/burnscar_app.py")
IMG = Path("results/loom_v1/unpacked")
OUT = Path("results/l1b_1_2_3")
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
ASSETS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir"]
Q = 4          # quarter resolution (~11.4 m)
B = 16         # block of quarter pixels (~180 m)
STRIPS = 4


def qmean(a, f=Q):
    H, W = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:H, :W].reshape(H // f, f, W // f, f).mean((1, 3))


def phase_shift(a, b):
    """(dy, dx) such that b(r + dy, c + dx) ~ a(r, c), integer, with the peak height."""
    def prep(x):
        x = np.nan_to_num(x - np.nanmean(x))
        gy, gx = np.gradient(x)
        g = np.hypot(gy, gx)
        return g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    A, Bf = np.fft.fft2(prep(a)), np.fft.fft2(prep(b))
    R = np.conj(A) * Bf
    R /= np.abs(R) + 1e-12
    c = np.real(np.fft.ifft2(R))
    i = np.unravel_index(np.argmax(c), c.shape)
    dy, dx = [int(v) if v <= s // 2 else int(v - s) for v, s in zip(i, c.shape)]
    return dy, dx, float(c.max())


GCS = "https://storage.googleapis.com"
BUCKET = "gcp-public-data-sentinel-2"
S2BAND = {"blue": "B02", "green": "B03", "red": "B04", "rededge1": "B05", "rededge2": "B06", "rededge3": "B07",
          "nir": "B08"}


def gcs_list(prefix):
    """Sub-folders and objects under a prefix of the public bucket (anonymous JSON API)."""
    import urllib.parse
    import urllib.request
    url = f"{GCS}/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode({"prefix": prefix, "delimiter": "/"})
    with urllib.request.urlopen(url, timeout=60) as r:
        d = json.load(r)
    return d.get("prefixes", []), [o["name"] for o in d.get("items", [])]


def l1c_on_gcs(it):
    """{asset: /vsicurl/ path} and the processing-baseline offset of the L1C scene matching an Earth Search L2A item
    (same satellite, tile and sensing date), from Google Cloud's public Sentinel-2 archive; None if absent."""
    p = it.properties
    zone, band, sq = p.get("mgrs:utm_zone"), p.get("mgrs:latitude_band"), p.get("mgrs:grid_square")
    if not (zone and band and sq):
        m = __import__("re").search(r"_(\d{2})([A-Z])([A-Z]{2})_", it.id)
        if not m:
            return None
        zone, band, sq = m.groups()
    sat = it.id[:3]
    day = pd.Timestamp(it.datetime).strftime("%Y%m%d")
    tile = f"{int(zone):02d}{band}{sq}"
    folders, _ = gcs_list(f"tiles/{int(zone)}/{band}/{sq}/{sat}_MSIL1C_{day}T")
    folders = [f for f in folders if f"_T{tile}_" in f]
    if not folders:
        return None
    safe = sorted(folders)[-1]
    gran, _ = gcs_list(safe + "GRANULE/")
    if not gran:
        return None
    _, files = gcs_list(gran[0] + "IMG_DATA/")
    out = {}
    for asset, b in S2BAND.items():
        f = [x for x in files if x.endswith(f"_{b}.jp2")]
        if f:
            out[asset] = f"/vsicurl/{GCS}/{BUCKET}/{f[0]}"
    pb = __import__("re").search(r"_N(\d{2})(\d{2})_", safe)
    offset = -0.1 if pb and f"{pb.group(1)}.{pb.group(2)}" >= "04.00" else 0.0
    return (out, offset, safe.rstrip("/").split("/")[-1]) if len(out) == 7 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=10, help="Sentinel-2 within this many days of the HEO acquisition")
    ap.add_argument("--max-cv", type=float, default=0.15, help="block homogeneity: std/mean of S2 NIR inside a block")
    a = ap.parse_args()
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from pystac_client import Client
    import s2 as S2
    spec = importlib.util.spec_from_file_location("burnscar_app", APP)
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    st = json.load(open(APP.parent / "model_input.json"))
    E = np.asarray(st["radiance"]["esun"], np.float64)
    lib = A.backend()
    cli = Client.open(S2.STAC)
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    roots = sorted({p.parent.parent for p in IMG.rglob("chip-*_band-1.tif")})
    seen = set()
    for root in roots:
        for iid, layout, parts in A.find_images(str(root), st, lib)[0]:
            if iid in seen:
                continue
            seen.add(iid)
            img = A.Image(iid, layout, parts, lib)
            info = A.acquisition(img)
            tm = A.PRODUCT_TIME.search("_" + iid + "_")
            short = iid.split("_")[0] + "_" + (tm.group(1) if tm else "") + "_" + iid.rsplit("_", 1)[1]
            g = img.ref.geo()
            if g is None or "u" not in info:
                print(f"{short}: no georeference or time: skipped")
                continue
            (a0, b0, c0, d0, e0, f0), epsg = g
            T = Affine(a0, b0, c0, d0, e0, f0)
            crs = f"EPSG:{epsg}"
            H, W = img.height, img.width
            # 1. bands registered by the app, read at quarter resolution
            img.shifts, img.profiles, _ = A.band_offsets(img, st["register"])
            q = []
            valid = np.ones((H // Q, W // Q), bool)
            for r0 in range(0, H // Q * Q, 512):
                blk = img.rows(r0, min(512, H // Q * Q - r0)).astype(np.float64)
                v = (blk > 0).all(0)
                if img.last_pad is not None:
                    v &= ~img.last_pad[:, :blk.shape[2]]
                q.append(np.stack([qmean(blk[k]) for k in range(7)]))
                valid[r0 // Q:(r0 + blk.shape[1]) // Q] &= qmean(v.astype(float)) == 1
            heo = np.concatenate(q, axis=1)
            Tq, shape = T * Affine.scale(Q), heo.shape[1:]
            xs = [T * (0, 0), T * (W, 0), T * (0, H), T * (W, H)]
            bb = (min(p[0] for p in xs), min(p[1] for p in xs), max(p[0] for p in xs), max(p[1] for p in xs))
            b4326 = transform_bounds(crs, "EPSG:4326", *bb, densify_pts=21)
            t = pd.Timestamp(info["time_utc"])
            win = f"{t - pd.Timedelta(days=a.days):%Y-%m-%d}/{t + pd.Timedelta(days=a.days):%Y-%m-%d}"
            l2a = S2.items_of(cli.search(collections=["sentinel-2-l2a"], bbox=b4326, datetime=win,
                                         query={"eo:cloud_cover": {"lt": 60}}, max_items=50))
            l2a.sort(key=lambda it: abs(pd.Timestamp(it.datetime).tz_convert(None) - t))
            done = False
            for it in l2a:
                with rasterio.Env(**{**S2.GDAL_ENV, "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".jp2,.tif,.TIF", "GDAL_HTTP_MAX_RETRY": "4"}):
                    cs, _ = S2.clear_share(it, b4326)
                    if cs < 0.6:
                        continue
                    found = l1c_on_gcs(it)
                    if not found:
                        print(f"{short}: no L1C of {it.id} in Google Cloud's public Sentinel-2 archive; next image")
                        continue
                    hrefs, l1c_off, l1c_name = found

                    def warp(href, how):
                        with rasterio.open(href) as src, \
                                WarpedVRT(src, crs=crs, transform=Tq, width=shape[1], height=shape[0], resampling=how) as v:
                            return v.read(1).astype(np.float64)
                    scl = warp(it.assets["scl"].href, Resampling.nearest)
                    s2 = []
                    for asset in ASSETS:
                        dn = warp(hrefs[asset], Resampling.average)
                        s2.append(np.where(dn > 0, dn * 1e-4 + l1c_off, np.nan))
                    s2 = np.stack(s2)
                # 3. align the chip to S2 in strips of rows (NIR)
                hs = shape[0] // STRIPS
                rec_shift = []
                days = (pd.Timestamp(it.datetime).tz_convert(None) - t).total_seconds() / 86400
                rec = dict(chip=short, time=str(t), u=round(info["u"], 4), sun_elevation=round(info["sun_elevation"], 2),
                           s2_item=l1c_name, s2_days=round(days, 1))
                pairs = []
                for s in range(STRIPS):
                    r0, r1 = s * hs, (s + 1) * hs if s < STRIPS - 1 else shape[0]
                    hn, sn = heo[6, r0:r1], s2[6, r0:r1]
                    dy, dx, pk = phase_shift(hn, np.nan_to_num(sn, nan=np.nanmean(sn)))
                    rec_shift.append((dy, dx, round(pk, 3)))
                    # compare heo(r, c) with s2(r + dy, c + dx) inside the strip
                    rr = np.arange(r0, r1)
                    ok_r = (rr + dy >= 0) & (rr + dy < shape[0])
                    rr = rr[ok_r]
                    cc = np.arange(shape[1])
                    cc = cc[(cc + dx >= 0) & (cc + dx < shape[1])]
                    hh = heo[:, rr][:, :, cc]
                    ss = s2[:, rr + dy][:, :, cc + dx]
                    vv = valid[rr][:, cc] & np.isin(scl[rr + dy][:, cc + dx], S2.CLEAR) & np.isfinite(ss).all(0)
                    pairs.append((hh, ss, vv))
                rec["strip_shifts_qpx"] = str(rec_shift)
                # 4. blocks
                bl = []
                for hh, ss, vv in pairs:
                    nb_r, nb_c = hh.shape[1] // B, hh.shape[2] // B
                    for i in range(nb_r):
                        for j in range(nb_c):
                            sl = (slice(i * B, (i + 1) * B), slice(j * B, (j + 1) * B))
                            if not vv[sl].all():
                                continue
                            sn = ss[6][sl]
                            if np.std(sn) / max(np.mean(sn), 1e-6) > a.max_cv:
                                continue
                            bl.append([hh[k][sl].mean() for k in range(7)] + [ss[k][sl].mean() for k in range(7)])
                bl = np.asarray(bl)
                rec["blocks"] = len(bl)
                if len(bl) < 20:
                    print(f"{short}: {it.id} ({days:+.1f} d): only {len(bl)} clear homogeneous blocks; next image")
                    continue
                for k in range(7):
                    L = bl[:, 7 + k] * E[k] / (np.pi * info["u"])
                    m = L > 0
                    ratio = bl[m, k] / L[m]
                    rec[f"k_{NAMES[k]}"] = float(np.median(ratio))
                    rec[f"iqr_pct_{NAMES[k]}"] = float(100 * (np.percentile(ratio, 75) - np.percentile(ratio, 25))
                                                       / np.median(ratio))
                    rec[f"r_{NAMES[k]}"] = float(np.corrcoef(bl[m, k], L[m])[0, 1])
                    # bootstrap of the ratio to NIR and to red (uncertainty of the inter-band calibration)
                rng = np.random.default_rng(0)
                Lall = bl[:, 7:] * E / (np.pi * info["u"])
                kb = []
                for _ in range(300):
                    i = rng.integers(0, len(bl), len(bl))
                    kb.append(np.median(bl[i, :7] / Lall[i], axis=0))
                kb = np.asarray(kb)
                for k in range(7):
                    rel = kb[:, k] / kb[:, 6]
                    rec[f"k_rel_nir_{NAMES[k]}"] = float(np.median(rel))
                    rec[f"k_rel_nir_ci_pct_{NAMES[k]}"] = float(100 * (np.percentile(rel, 97.5) - np.percentile(rel, 2.5)) / 2
                                                                / np.median(rel))
                rec["k_nir_over_red"] = float(np.median(kb[:, 6] / kb[:, 2]))
                np.savetxt(OUT / f"s2l1c_blocks_{short}.csv", bl, delimiter=",", fmt="%.5g",
                           header=",".join([f"heo_{n}" for n in NAMES] + [f"s2rho_{n}" for n in NAMES]), comments="")
                rows.append(rec)
                print(f"{short}: S2 L1C {l1c_name} ({days:+.1f} d), {len(bl)} blocks, strip shifts {rec_shift}; "
                      "k / r: " + ", ".join(f"{n} {rec['k_' + n]:.2f}/{rec['r_' + n]:.2f}" for n in NAMES), flush=True)
                done = True
                break
            if not done:
                print(f"{short}: no usable clear Sentinel-2 L1C within {a.days} days")
            img.close()
    if not rows:
        sys.exit("no chip measured")
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "s2l1c_scale.csv", index=False)
    pd.set_option("display.width", 250)
    K = D.set_index("chip")[[f"k_{n}" for n in NAMES]].rename(columns=lambda c: c[2:])
    print("\nscale k per chip and band (on-board value per W m-2 sr-1 um-1):")
    print(K.round(2).to_string())
    print("\nk relative to NIR, per chip (with the half-width of its 95% bootstrap interval, %):")
    R = D.set_index("chip")[[f"k_rel_nir_{n}" for n in NAMES]].rename(columns=lambda c: c.split("_")[-1])
    C = D.set_index("chip")[[f"k_rel_nir_ci_pct_{n}" for n in NAMES]].rename(columns=lambda c: c.split("_")[-1])
    print((R.round(3).astype(str) + " +-" + C.round(1).astype(str) + "%").to_string())
    print("\nover the chips: median k, and spread (max/min - 1, %) of k and of k relative to NIR:")
    print(pd.DataFrame(dict(k=K.median(), spread_k_pct=100 * (K.max() / K.min() - 1),
                            k_rel_nir=R.median(), spread_rel_pct=100 * (R.max() / R.min() - 1))).round(3).to_string())
    print(f"\nNIR/red scale ratio per chip: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(D.chip, D.k_nir_over_red)))
    print(f"\n{OUT}/s2l1c_scale.csv")


if __name__ == "__main__":
    main()
