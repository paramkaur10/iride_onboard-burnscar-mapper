"""The on-board L1B (Loom v1 chips) against the ground L1B of the same acquisitions (Enrico's zip).

Same acquisition, same pre-launch coefficients (the CCDB that the preprocessor and the ground processor share), so the
two must agree up to a scale per band. For every sample chip this script:
  1. finds the ground L1B of the same satellite and day (nearest start time);
  2. finds the chip inside the ground product by image matching on the NIR band, at 1/8 resolution, over the 8 ways a
     square can be turned or mirrored (the on-board chip may be stored in another orientation);
  3. matches every band again in blocks of 512 px (the on-board bands are offset by up to ~30 px, changing along the
     chip) and compares the block means: on-board value against ground radiance L = GAIN x (DN - 1) + OFFSET from the
     XML of the ground product, and against the ground DN itself;
  4. compares the georeference of the chip (its rotated UTM grid) with where the ground RPCs put the matched centre.

Per band it gives the scale k (on-board value = k x L + c), its spread over the blocks, the correlation of the pixels
(near 1 if the two are the same data), and the scale relative to NIR (the inter-band calibration that the product
needs within 3%, NIR/red within 2%). From the repository root:

    python l1b_onboard_1_2_2/loom_vs_ground.py --ground data/L1B_Enrico_1_2_3_deocker.zip \
        --loom results/loom_v1/unpacked --out results/l1b_1_2_2/loom_vs_ground

Writes scale_blocks.csv (every matched block), scale.csv (per chip and band), geo.csv (per chip), match_<chip>.png
(quick look) and prints a summary. A few minutes. Needs rasterio, opencv (cv2), pyproj, matplotlib.
"""
import argparse
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
ACQ = re.compile(r"(IMH\d\d)_1BST_+\w+?_(\d{8}T\d{6})_")
TIME = re.compile(r"_(\d{8}T\d{6})_")
CHIP = re.compile(r"^chip-(.+)_band-(\d+)\.tiff?$", re.I)
F = 8          # coarse matching at 1/8
BS = 512       # block size of the fine matching
EDGE = 32      # border of a block left out of its template
K_ONBOARD = 18.7   # on-board scale measured against Sentinel-2 on IMH01 chip-10 (value per W m-2 sr-1 um-1)
MIN_NCC = 0.6
ESUN = [2081.0, 1815.0, 1555.0, 1424.0, 1286.0, 1181.0, 1027.0]
SEARCH = 96    # search radius around the coarse position (px), larger than the on-board band offsets


# ---- ground products ----------------------------------------------------------------------------------------------
def ground_products(src, work):
    """{(sat, start): dict(bands={1..7: path}, xml=path, name=...)} from a zip of zips, a zip or a folder."""
    src, work = Path(src), Path(work)
    if src.is_file():
        dst = work / "ground_unpacked"
        if not dst.exists():
            dst.mkdir(parents=True)
            with zipfile.ZipFile(src) as z:
                z.extractall(dst)
        src = dst
    for inner in list(src.rglob("*.zip")):                     # product zips inside the zip
        d = inner.with_suffix("")
        if ACQ.search(inner.name) and not d.exists():
            d.mkdir(parents=True)
            with zipfile.ZipFile(inner) as z:
                z.extractall(d)
    out = {}
    for b7 in src.rglob("*.B07.tif*"):
        m = ACQ.search(b7.name)
        if not m:
            continue
        stem = b7.name.split(".B07")[0]
        bands = {}
        for k in range(1, 8):
            c = list(b7.parent.glob(f"{stem}.B0{k}.tif*"))
            if c:
                bands[k] = c[0]
        xmls = [x for p in (b7.parent, b7.parent.parent, b7.parent.parent.parent) for x in p.glob(f"{stem}*.xml")]
        if len(bands) < 7 or not xmls:
            print(f"  {stem}: incomplete product (bands {sorted(bands)}, xml {len(xmls)}): skipped")
            continue
        out[(m.group(1), m.group(2))] = dict(bands=bands, xml=xmls[0], name=stem)
    return out


# ---- on-board chips ----------------------------------------------------------------------------------------------
def loom_chips(root):
    """[(folder, chip, {0..7: path}, sat, start)] for every on-board chip under root."""
    out = {}
    for p in Path(root).rglob("chip-*_band-*.tif*"):
        m = CHIP.match(p.name)
        if m:
            out.setdefault((p.parent, m.group(1)), {})[int(m.group(2))] = p
    res = []
    for (folder, chip), bands in sorted(out.items()):
        name = "_" + "_".join(q.name for q in (folder, folder.parent)) + "_"
        t, s = TIME.search(name), re.search(r"(IMH\d\d)", name)
        if not (t and s) or not all(k in bands for k in range(1, 8)):
            print(f"  {folder.name} chip {chip}: no satellite/time in the folder name or bands missing: skipped")
            continue
        res.append((folder, chip, bands, s.group(1), t.group(1)))
    return res


# ---- helpers --------------------------------------------------------------------------------------------------------
def op(a, k):
    """The k-th (0..7) of the 8 turns/mirrors of the last two axes."""
    if k >= 4:
        a = a[..., ::-1]
    return np.rot90(a, k % 4, axes=(-2, -1))


def op_point(r, c, H, W, k):
    """Where pixel (r, c) of an H x W array lands after op(., k)."""
    if k >= 4:
        c = W - 1 - c
    for _ in range(k % 4):                    # np.rot90 (counter-clockwise): (r, c) -> (W-1-c, r), shape (W, H)
        r, c, H, W = W - 1 - c, r, W, H
    return r, c


def bmean(a, f):
    H, W = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:H, :W].reshape(H // f, f, W // f, f).mean((1, 3))


def ncc(img, tpl):
    import cv2
    r = cv2.matchTemplate(img.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return mx, (loc[1], loc[0])


def read_window(path, r0, c0, h, w, full_shape):
    """A window of a ground band in full-resolution pixels; a half-resolution band is read at half and doubled."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(path) as d:
        f = full_shape[0] // d.height
        if f == 1:
            return d.read(1, window=Window(c0, r0, w, h), boundless=True, fill_value=0).astype(np.float64)
        a = d.read(1, window=Window(c0 // f, r0 // f, w // f + 2, h // f + 2), boundless=True, fill_value=0)
        a = np.repeat(np.repeat(a, f, 0), f, 1).astype(np.float64)
        return a[r0 % f:r0 % f + h, c0 % f:c0 % f + w]


def rpc_ground(T, rpc, row, col, axes, h):
    """(lon, lat) of a pixel of the ground product with its RPCs (Newton on the forward model)."""
    line, samp = (row, col) if axes == "row=line" else (col, row)
    lon, lat = rpc["LonOffset"], rpc["LatOffset"]
    for _ in range(30):
        l0, s0 = T.rpc_image(rpc, lon, lat, h)
        e = 1e-4
        l1, s1 = T.rpc_image(rpc, lon + e, lat, h)
        l2, s2 = T.rpc_image(rpc, lon, lat + e, h)
        J = np.array([[(l1 - l0) / e, (l2 - l0) / e], [(s1 - s0) / e, (s2 - s0) / e]], float)
        d = np.linalg.solve(J, np.array([line - l0, samp - s0], float))
        lon, lat = lon + d[0], lat + d[1]
        if abs(d).max() < 1e-9:
            break
    return float(lon), float(lat)


# ---- one chip ------------------------------------------------------------------------------------------------------
def one(T, chip_id, cbands, g, md, out):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(cbands[7]) as d:
        tr, crs, H, W = d.transform, d.crs, d.height, d.width
    chip = []
    for k in range(1, 8):
        with rasterio.open(cbands[k]) as d:
            a = d.read(1).astype(np.float64)
        if a.shape != (H, W):
            f = H // a.shape[0]
            a = np.repeat(np.repeat(a, f, 0), f, 1)[:H, :W]
        chip.append(a)
    chip = np.stack(chip)                                    # (7, H, W) on-board values, blue..NIR
    with rasterio.open(g["bands"][7]) as d:
        GH, GW = d.height, d.width
        gsmall = d.read(1, out_shape=(GH // F, GW // F), resampling=Resampling.average).astype(np.float64)

    # 2. coarse: NIR at 1/8, the 8 orientations; if the ground product is narrower or shorter than the chip, match
    #    the central part of the chip (the rest of it then falls outside the product and is left out)
    print(f"  {chip_id}: chip {H} x {W} px, ground product {GH} x {GW} px", flush=True)
    csmall = bmean(chip[6], F)
    best = (-2, None, None, 1.0)
    for frac in (1.0, 0.75, 0.5, 0.35):
        for k in range(8):
            t = op(csmall, k)
            mr, mc = int(t.shape[0] * (1 - frac) / 2), int(t.shape[1] * (1 - frac) / 2)
            tc = t[mr:t.shape[0] - mr, mc:t.shape[1] - mc]
            if tc.shape[0] >= gsmall.shape[0] or tc.shape[1] >= gsmall.shape[1]:
                continue
            p, loc = ncc(gsmall, tc)
            if p > best[0]:
                best = (p, k, (loc[0] - mr, loc[1] - mc), frac)
        if best[1] is not None:
            break
    peak, k, loc, frac = best
    if k is None:
        print(f"  {chip_id}: even 35% of the chip is larger than the ground product: skipped")
        return None, None
    co = op(chip, k)                                         # chip turned into the orientation of the ground product
    h, w = co.shape[1:]
    R0, C0 = loc[0] * F, loc[1] * F                          # top-left of the chip in the ground product
    print(f"  {chip_id}: found in {g['name']} at row {R0}, col {C0} (top-left of the chip; may lie outside), "
          f"orientation {k}, coarse NCC {peak:.2f} on the central {frac:.0%} of the chip", flush=True)

    # 3. fine: blocks of BS, each band matched on its own
    rows = []
    gwin = None
    for b in range(7):
        gb = read_window(g["bands"][b + 1], R0 - SEARCH, C0 - SEARCH, h + 2 * SEARCH, w + 2 * SEARCH, (GH, GW))
        if b == 6:
            gwin = gb
        gain, off = md["gain"][b + 1], md["offset"].get(b + 1, 0.0)
        for r in range(0, h - BS + 1, BS):
            for c in range(0, w - BS + 1, BS):
                tpl = co[b, r + EDGE:r + BS - EDGE, c + EDGE:c + BS - EDGE]
                if (tpl == 0).mean() > 0.01 or tpl.std() == 0:
                    continue
                area = gb[r + EDGE:r + BS - EDGE + 2 * SEARCH, c + EDGE:c + BS - EDGE + 2 * SEARCH]
                if (area == 0).mean() > 0.01:
                    continue
                p, (dr, dc) = ncc(area, tpl)
                gdn = area[dr:dr + tpl.shape[0], dc:dc + tpl.shape[1]]
                L = gain * (gdn - 1.0) + off
                x, y = tpl[::4, ::4].ravel(), gdn[::4, ::4].ravel()
                rows.append(dict(chip=chip_id, band=NAMES[b], r=r, c=c, ncc=round(float(p), 4),
                                 shift_r=dr - SEARCH, shift_c=dc - SEARCH,
                                 onboard_mean=float(tpl.mean()), ground_dn_mean=float(gdn.mean()),
                                 ground_L_mean=float(L.mean()), pixel_r=float(np.corrcoef(x, y)[0, 1])))
    B = pd.DataFrame(rows)

    # 4. georeference: the chip's own grid against the ground RPCs at the matched centre
    geo = dict(chip=chip_id, ground=g["name"], orientation=k, coarse_ncc=round(peak, 3), matched_fraction=frac, row=R0, col=C0,
               chip_shape=f"{H}x{W}", ground_shape=f"{GH}x{GW}")
    try:
        from pyproj import Transformer
        x, y = tr * (W / 2, H / 2)
        lon_c, lat_c = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
        rc, cc = op_point(H / 2, W / 2, H, W, k)
        rpc = md.get("rpc")
        geo.update(chip_lon=lon_c, chip_lat=lat_c)
        if rpc:
            hh = rpc["HeightOffset"]
            for axes in ("row=line", "row=sample"):
                lon_g, lat_g = rpc_ground(T, rpc, R0 + rc, C0 + cc, axes, hh)
                dx = (lon_g - lon_c) * 111320 * np.cos(np.radians(lat_c))
                dy = (lat_g - lat_c) * 110540
                geo[f"offset_m_{axes}"] = float(np.hypot(dx, dy))
                geo[f"ground_lon_{axes}"], geo[f"ground_lat_{axes}"] = lon_g, lat_g
            lines = 2 * rpc["LineOffset"]
            geo["axes_likely"] = "row=line" if abs(lines - GH) <= abs(lines - GW) else "row=sample"
            geo["offset_m"] = geo[f"offset_m_{geo['axes_likely']}"]
            # corners: where the chip's grid puts each corner against where the ground RPCs put the same pixel
            tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            names = ["TL", "TR", "BL", "BR"]
            pts = [(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)]
            gridll = [tf.transform(*(tr * (c + 0.5, r + 0.5))) for r, c in pts]
            rpcll = []
            for r, c in pts:
                rr, cc = op_point(r, c, H, W, k)
                rpcll.append(rpc_ground(T, rpc, R0 + rr, C0 + cc, geo["axes_likely"], hh))
            def dist(p, q):
                return float(np.hypot((p[0] - q[0]) * 111320 * np.cos(np.radians(p[1])), (p[1] - q[1]) * 110540))
            geo["corner_offsets_m"] = " ".join(f"{n}:{dist(g, t):.0f}" for n, g, t in zip(names, gridll, rpcll))
            geo["corner_grid_vs_true"] = " ".join(
                f"{n}->{names[int(np.argmin([dist(t, g) for g in gridll]))]}" for n, t in zip(names, rpcll))
    except Exception as e:                                    # the scale does not depend on this
        geo["geo_error"] = str(e)[:200]

    # TOA reflectance over the matched blocks: from the ground radiance, and from the on-board values / K_ONBOARD
    try:
        u = T.u_factor(md["start"], md["sun_elevation"])
        ok = B[B.ncc >= MIN_NCC]
        geo["sun_elevation"] = md["sun_elevation"]
        for i, b in enumerate(NAMES):
            q = ok[ok.band == b]
            if len(q):
                E = md["esun"].get(i + 1, ESUN[i])
                geo[f"rho_ground_{b}"] = float(np.pi * q.ground_L_mean.median() * u / E)
                geo[f"rho_onboard_{b}"] = float(np.pi * q.onboard_mean.median() / K_ONBOARD * u / E)
                geo[f"gain_xml_{b}"] = md["gain"][i + 1]
    except Exception as e:
        geo["rho_error"] = str(e)[:200]

    # quick look
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        s = slice(None, None, 8)
        gcut = gwin[SEARCH:SEARCH + h, SEARCH:SEARCH + w]
        for a_, img, t in ((ax[0], co[6], "on board, NIR (turned)"), (ax[1], gcut, "ground L1B, NIR DN")):
            v = img[s, s]
            lo, hi = np.percentile(v[v > 0], [2, 98]) if (v > 0).any() else (0, 1)
            a_.imshow(v, cmap="gray", vmin=lo, vmax=hi)
            a_.set_title(t)
            a_.axis("off")
        for b in NAMES:
            q = B[(B.band == b) & (B.ncc > 0.6)]
            ax[2].scatter(q.ground_L_mean, q.onboard_mean, s=8, label=b)
        ax[2].set_xlabel("ground radiance, block mean (W m-2 sr-1 um-1)")
        ax[2].set_ylabel("on-board value, block mean")
        ax[2].legend(fontsize=7)
        fig.suptitle(f"{chip_id}: orientation {k}, coarse NCC {peak:.2f}")
        fig.tight_layout()
        fig.savefig(out / f"match_{chip_id}.png", dpi=80)
        plt.close(fig)
    except Exception as e:
        print(f"  quick look not drawn: {e}")
    return B, geo


def fit(q):
    """k and c of on-board = k L + c (least squares over block means), the median ratio, and their spread."""
    x, y = q.ground_L_mean.to_numpy(), q.onboard_mean.to_numpy()
    if len(x) < 3 or np.ptp(x) == 0:
        return dict(n=len(x))
    k, c = np.polyfit(x, y, 1)
    ratio = y / x
    a_dn, b_dn = np.polyfit(q.ground_dn_mean.to_numpy(), y, 1)
    return dict(n=len(x), k=k, c=c, k_ratio_median=float(np.median(ratio)),
                k_ratio_iqr_pct=float(100 * (np.percentile(ratio, 75) - np.percentile(ratio, 25)) / np.median(ratio)),
                r_blocks=float(np.corrcoef(x, y)[0, 1]), r_pixels_median=float(q.pixel_r.median()),
                onboard_per_dn=a_dn, onboard_at_dn0=b_dn, shift_r_med=float(q.shift_r.median()),
                shift_c_med=float(q.shift_c.median()))


def main():
    global MIN_NCC, K_ONBOARD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ground", required=True, help="Enrico's zip (of product zips), a product zip or a folder")
    ap.add_argument("--loom", default="results/loom_v1/unpacked", help="the on-board chips (Loom v1 product folders)")
    ap.add_argument("--out", default="results/l1b_1_2_2/loom_vs_ground")
    ap.add_argument("--min-ncc", type=float, default=0.6, help="blocks matched below this are left out of the fit")
    ap.add_argument("--k", type=float, default=18.7, help="on-board scale used for the on-board reflectance")
    a = ap.parse_args()
    MIN_NCC, K_ONBOARD = a.min_ncc, a.k
    import l1b_l1c_test as T
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    G = ground_products(a.ground, out)
    print("ground L1B products: " + (", ".join(f"{s}_{t}" for s, t in sorted(G)) or "none"))
    C = loom_chips(a.loom)
    print(f"on-board chips: {len(C)}")
    blocks, geos = [], []
    for folder, chip, cb, sat, start in C:
        cand = [(s, t) for s, t in G if s == sat and t[:8] == start[:8]]
        chip_id = f"{sat}_{start}_chip-{chip}"
        if not cand:
            print(f"  {chip_id}: no ground L1B of the same satellite and day")
            geos.append(dict(chip=chip_id, ground=None))
            continue
        best = None
        for key in sorted(cand, key=lambda st: abs(pd.Timestamp(st[1]) - pd.Timestamp(start))):
            md = T.metadata(G[key]["xml"])
            try:
                B, geo = one(T, chip_id, cb, G[key], md, out)
            except Exception as e:
                print(f"  {chip_id} vs {G[key]['name']}: failed ({type(e).__name__}: {e})")
                continue
            if B is None:
                continue
            nb = int((B.ncc >= MIN_NCC).sum()) if len(B) else 0
            print(f"  {chip_id} vs {G[key]['name'][:48]}: coarse NCC {geo.get('coarse_ncc')}, {nb} good blocks", flush=True)
            if best is None or (geo.get("coarse_ncc", -1), nb) > (best[1].get("coarse_ncc", -1), best[2]):
                best = (B, geo, nb, key)
        if best is None:
            geos.append(dict(chip=chip_id, ground=None))
            continue
        B, geo, _, key = best
        dt = (pd.Timestamp(key[1]) - pd.Timestamp(start)).total_seconds()
        geo["start_difference_s"] = dt
        blocks.append(B)
        geos.append(geo)
    if not blocks:
        sys.exit("no chip matched: check the paths and the product names")
    B = pd.concat(blocks)
    B.to_csv(out / "scale_blocks.csv", index=False)
    Gd = pd.DataFrame(geos)
    Gd.to_csv(out / "geo.csv", index=False)
    good = B[B.ncc >= a.min_ncc]
    S = pd.DataFrame([dict(chip=ch, band=b, **fit(q)) for (ch, b), q in good.groupby(["chip", "band"], sort=False)])
    S.to_csv(out / "scale.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nper chip and band (blocks with NCC >= %.2f): on-board = k x radiance + c" % a.min_ncc)
    cols = ["chip", "band", "n", "k", "c", "k_ratio_median", "k_ratio_iqr_pct", "r_blocks", "r_pixels_median",
            "onboard_per_dn", "onboard_at_dn0", "shift_r_med", "shift_c_med"]
    print(S[[x for x in cols if x in S]].round(4).to_string(index=False))
    print("\nmatched blocks per chip (all bands): " + good.groupby("chip").size().to_string().replace("\n", "; "))
    if "k" in S:
        P = S.pivot(index="chip", columns="band", values="k_ratio_median")[[n for n in NAMES if n in set(S.band)]]
        print("\nscale k per chip and band (median of on-board / ground radiance over the blocks; the line fit k, c "
              "above is the check that c is about 0):\n" + P.round(3).to_string())
        if "nir" in P:
            print("\nk relative to NIR (inter-band calibration on board vs ground; product needs within 3%, "
                  "NIR/red within 2%):\n" + (P.div(P["nir"], axis=0) - 1).mul(100).round(2).to_string())
        K124 = pd.Series([6.79, 7.50, 8.54, 8.92, 9.56, 10.83, 13.77], index=NAMES)
        print("\nk divided by the 1.2.4 factor (IMH01 vs Sentinel-2; 1.00 = 1.2.4 is right for this chip):")
        print((P / K124[P.columns]).round(3).to_string())
        print("\nk over the chips, per band: median and spread (max/min - 1, %):")
        print(pd.DataFrame(dict(median=P.median(), spread_pct=100 * (P.max() / P.min() - 1))).round(3).to_string())
    print("\ngeoreference of the chips against the ground RPCs:")
    gc = [x for x in ("chip", "chip_shape", "ground_shape", "matched_fraction", "orientation", "coarse_ncc", "offset_m", "axes_likely",
                      "offset_m_row=line", "offset_m_row=sample", "start_difference_s") if x in Gd]
    print(Gd[gc].round(1).to_string(index=False))
    if "corner_offsets_m" in Gd:
        print("\ncorners of the chip: offset between the chip's grid and the ground RPCs (m), and which corner of the "
              "chip's grid lies nearest to each true corner (TL->TL ... if the grid is right; TL->TR etc. if mirrored or "
              "turned):")
        print(Gd[["chip", "coarse_ncc", "corner_offsets_m", "corner_grid_vs_true"]].dropna().to_string(index=False))
    rc = [c for c in Gd.columns if c.startswith("rho_")]
    if rc:
        R = Gd[Gd.coarse_ncc >= 0.8].set_index("chip") if "coarse_ncc" in Gd else Gd.set_index("chip")
        for src in ("ground", "onboard"):
            cols = [f"rho_{src}_{n}" for n in NAMES if f"rho_{src}_{n}" in R]
            if cols and len(R):
                lab = ("from the ground L1B radiance (XML gains)" if src == "ground" else
                       f"from the on-board values / {K_ONBOARD}")
                print(f"\nTOA reflectance, median over the matched blocks, {lab} (well-matched chips only):")
                print(R[cols].rename(columns=lambda c: c.split("_")[-1]).round(3).to_string())
        gcols = [c for c in Gd.columns if c.startswith("gain_xml_")]
        if gcols and len(R):
            print("\nground L1B gains in the XML (radiance per DN):")
            print(R[gcols].rename(columns=lambda c: c.split("_")[-1]).to_string())
    weak = Gd[Gd.get("coarse_ncc", pd.Series(dtype=float)) < 0.5] if "coarse_ncc" in Gd else Gd.iloc[:0]
    if len(weak):
        print("\nWARNING: weak match (coarse NCC < 0.5) for " + ", ".join(weak.chip) + ": the chip may not lie in that "
              "ground product, or it is mostly sea/cloud. Check match_<chip>.png before using its scale.")
    print(f"\n{out}/scale.csv, scale_blocks.csv, geo.csv, match_*.png")


if __name__ == "__main__":
    main()
