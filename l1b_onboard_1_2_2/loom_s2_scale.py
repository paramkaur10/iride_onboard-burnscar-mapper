"""The radiance scale of the Loom v1 L1B values, measured against Sentinel-2 instead of asked for.

For every sample chip: the stored values averaged in blocks of 32 x 32 px (about 90 m, larger than the band offsets
of the chips), against the radiance that the closest clear Sentinel-2 L2A image (within 15 days, Earth Search)
implies over the same blocks, L = rho * E_sun / (pi * U), with U from the time in the product name and the sun at the
chip centre. Per band: the median ratio stored value / implied radiance over clear blocks (the scale k, with
L = value / k), and the correlation of the two (a check that the chip and the Sentinel-2 image are on the same ground).
Sentinel-2 L2A is surface reflectance: the atmosphere makes the blue and green ratios larger than the true scale, so
the red edge and near infrared give the scale; a scale that is the same in these bands is also a check of the
relative calibration between them. Minutes, needs the internet. From the repository root:
    python l1b_onboard_1_2_2/loom_s2_scale.py          # -> results/l1b_1_2_2/loom_s2_scale.csv
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "paper_fill"))
APP = Path("argos_app/burnscar_l1b/app/burnscar_app.py")
IMG = Path("results/loom_v1/unpacked")
OUT = Path("results/l1b_1_2_2")
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
ASSETS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir"]
B = 32


def blocks(a, valid):
    H, W = a.shape[0] // B * B, a.shape[1] // B * B
    x = a[:H, :W].astype(np.float64).reshape(H // B, B, W // B, B)
    v = valid[:H, :W].reshape(H // B, B, W // B, B).all((1, 3))
    return x.mean((1, 3)), v


def main():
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
    rows, seen = [], set()
    for root in sorted({p.parent.parent for p in IMG.rglob("chip-*_band-1.tif")}):
        for iid, layout, parts in A.find_images(str(root), st, lib)[0]:
            if iid in seen:
                continue
            seen.add(iid)
            img = A.Image(iid, layout, parts, lib)
            info = A.acquisition(img)
            short = iid.split("_")[0] + "_" + iid.rsplit("_", 1)[1]
            g = img.ref.geo()
            if g is None or "u" not in info:
                print(f"{short}: no georeference or time: skipped")
                continue
            (a, b, c, d, e, f), epsg = g
            T = Affine(a, b, c, d, e, f)
            crs = f"EPSG:{epsg}"
            H, W = img.height, img.width
            Tc, shape = T * Affine.scale(B), (H // B, W // B)
            raw = np.concatenate([img.raw_rows(r0, min(512, H - r0)) for r0 in range(0, H, 512)], axis=1)
            valid = (raw > 0).all(0)
            heo = [blocks(raw[k], valid)[0] for k in range(7)]
            hv = blocks(raw[0], valid)[1]
            del raw
            xs = [T * (0, 0), T * (W, 0), T * (0, H), T * (W, H)]
            bb = (min(p[0] for p in xs), min(p[1] for p in xs), max(p[0] for p in xs), max(p[1] for p in xs))
            b4326 = transform_bounds(crs, "EPSG:4326", *bb, densify_pts=21)
            t = pd.Timestamp(info["time_utc"])
            items = S2.items_of(cli.search(collections=["sentinel-2-l2a"], bbox=b4326,
                                           datetime=f"{t - pd.Timedelta(days=15):%Y-%m-%d}/{t + pd.Timedelta(days=15):%Y-%m-%d}",
                                           query={"eo:cloud_cover": {"lt": 50}}, max_items=50))
            items.sort(key=lambda it: abs(pd.Timestamp(it.datetime).tz_convert(None) - t))
            done = False
            for it in items:
                with rasterio.Env(**S2.GDAL_ENV):
                    cs, _ = S2.clear_share(it, b4326)
                    if cs < 0.7:
                        continue

                    def warp(asset, how):
                        with rasterio.open(it.assets[asset].href) as src, \
                                WarpedVRT(src, crs=crs, transform=Tc, width=shape[1], height=shape[0], resampling=how) as v:
                            return v.read(1).astype(np.float64)
                    scl = warp("scl", Resampling.mode)
                    ok = hv & np.isin(scl, S2.CLEAR)
                    days = (pd.Timestamp(it.datetime).tz_convert(None) - t).total_seconds() / 86400
                    rec = dict(chip=short, time=str(t), sun_elevation=round(info["sun_elevation"], 2), u=round(info["u"], 4),
                               s2_item=it.id, s2_days=round(days, 1), clear_blocks=int(ok.sum()))
                    for k, asset in enumerate(ASSETS):
                        sc, off = S2.scaling(it, asset)
                        dn = warp(asset, Resampling.average)
                        rho = dn * sc + off
                        m = ok & (dn > 0) & (rho > 0.005)
                        L = rho * E[k] / (np.pi * info["u"])
                        ratio = heo[k][m] / L[m]
                        rec[f"k_{NAMES[k]}"] = float(np.median(ratio)) if ratio.size else np.nan
                        rec[f"r_{NAMES[k]}"] = float(np.corrcoef(heo[k][m], rho[m])[0, 1]) if m.sum() > 10 else np.nan
                        rec[f"heo_median_{NAMES[k]}"] = float(np.median(heo[k][m])) if m.any() else np.nan
                        rec[f"s2_rho_median_{NAMES[k]}"] = float(np.median(rho[m])) if m.any() else np.nan
                    rows.append(rec)
                    print(f"{short}: Sentinel-2 {it.id} ({days:+.1f} d), {int(ok.sum())} clear blocks; "
                          "scale k (stored value per W m-2 sr-1 um-1) / correlation: "
                          + ", ".join(f"{n} {rec['k_' + n]:.1f}/{rec['r_' + n]:.2f}" for n in NAMES), flush=True)
                    done = True
                    break
            if not done:
                print(f"{short}: no clear Sentinel-2 image within 15 days")
            img.close()
    if not rows:
        return
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "loom_s2_scale.csv", index=False)
    good = D[[f"r_{n}" for n in NAMES[3:]]].min(axis=1) >= 0.5
    K = D.loc[good, [f"k_{n}" for n in NAMES]]
    print("\nscale k per band, median over the chips whose red-edge and NIR correlation >= 0.5:")
    print(K.median().round(2).to_string())
    k = float(np.median(K[[f"k_{n}" for n in NAMES[3:]]].to_numpy()))
    print(f"\nscale from the red edge and NIR: value = {k:.2f} x radiance (W m-2 sr-1 um-1), i.e. radiance = value / {k:.2f}")
    print("spread of the per-band scale between red edge 1-3 and NIR (relative calibration, before atmosphere): "
          + ", ".join(f"{n} {K['k_' + n].median() / k - 1:+.1%}" for n in NAMES[3:]))
    print(f"{OUT}/loom_s2_scale.csv")


if __name__ == "__main__":
    main()
