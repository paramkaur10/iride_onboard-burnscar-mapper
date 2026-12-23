"""Revision batch, part 2 (minutes, CPU, no internet): how detection of the EFFIS fires (>= 5 ha, observed after the
fire) depends on the rule, for the product and for the bi-temporal Sentinel-2 dNBR map with the same rules, the dNBR
map at several thresholds (a tuned baseline instead of 0.1 alone), and bootstrap intervals over scenes.

Reads what the paper_fill stages wrote in results/paper_fill_fresh: effis/fires.csv, scenes/effis.gpkg, maps/<key>.tif,
s2/effis_<fire>_dnbr.tif (and _burnt.tif). From the repository root:
    python e14_tools/rev15_detect.py       # -> results/rev15/detect/{fires_rules.csv, rules.csv, bootstrap.csv}
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

MMU = 3.0
THRESHOLDS = (0.10, 0.15, 0.20, 0.27)
INDEPENDENT = {"test", "l1btest"}


def true(x):
    return x.astype(str).str.lower().eq("true")


def burn_metrics(burn, P, px_ha):
    """Burn inside the perimeter mask P, as pixels and in 8-connected patches >= MMU; whether such a patch touches P."""
    lab, n = ndimage.label(burn, structure=np.ones((3, 3), bool))
    if n:
        area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * px_ha
        big = np.zeros(n + 1, bool)
        big[1:] = area >= MMU
        bigpx = big[lab]
        touching = np.unique(lab[P & bigpx])
        touching = touching[touching > 0]
        touch_ha = float(area[touching - 1].sum()) if len(touching) else 0.0
    else:
        bigpx, touch_ha = np.zeros_like(burn), 0.0
    return dict(px_in=float((burn & P).sum() * px_ha), patch_in=float((burn & bigpx & P).sum() * px_ha),
                touch_ha=touch_ha)


def rules(m, prefix):
    return {f"{prefix} | >= 3 ha of 3-ha patches inside (paper)": m["patch_in"] >= 3,
            f"{prefix} | >= 1 ha of burn pixels inside": m["px_in"] >= 1,
            f"{prefix} | >= 2 ha of burn pixels inside": m["px_in"] >= 2,
            f"{prefix} | >= 3 ha of burn pixels inside": m["px_in"] >= 3,
            f"{prefix} | a 3-ha patch overlaps the perimeter": m["touch_ha"] > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fill", default="results/paper_fill_fresh")
    ap.add_argument("--out", default="results/rev15/detect")
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds
    fill, out = Path(a.fill), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv(fill / "effis" / "fires.csv", dtype={"fire_id": str})
    F = F[true(F.observed) & (F.area_ha >= 5)].copy()
    E = gpd.read_file(fill / "scenes" / "effis.gpkg")
    E["fire_id"] = E.fire_id.astype(str)
    E = E.drop_duplicates("fire_id").set_index("fire_id")
    print(f"{len(F)} fires; roles: {F.role.value_counts().to_dict() if 'role' in F else 'no role column'}")
    recs = []
    for r in F.itertuples():
        fid = str(r.fire_id)
        rec = dict(fire_id=fid, key=r.key, role=getattr(r, "role", ""), area_ha=float(r.area_ha),
                   delay_days=getattr(r, "delay_days", np.nan), paper_detected=str(r.detected).lower() == "true")
        g = E.loc[fid].geometry
        # the product
        with rasterio.open(fill / "maps" / f"{r.key}.tif") as d:
            gg = gpd.GeoSeries([g], crs=E.crs).to_crs(d.crs).iloc[0]
            x0, y0, x1, y1 = gg.bounds
            w = from_bounds(x0 - 1000, y0 - 1000, x1 + 1000, y1 + 1000, transform=d.transform).round_offsets().round_lengths()
            m = d.read(1, window=w, boundless=True, fill_value=255)
            Tw = d.window_transform(w)
            P = rasterize([(gg, 1)], out_shape=m.shape, transform=Tw).astype(bool)
            px_ha = abs(Tw.a * Tw.e) / 1e4
        mp = burn_metrics(m == 1, P, px_ha)
        rec.update({f"product_{k}": v for k, v in mp.items()})
        rec.update(rules(mp, "product"))
        # the dNBR map at several thresholds
        fd = fill / "s2" / f"effis_{fid}_dnbr.tif"
        if fd.exists():
            with rasterio.open(fd) as d:
                dn = d.read(1).astype(np.float32)
                gg = gpd.GeoSeries([g], crs=E.crs).to_crs(d.crs).iloc[0]
                P = rasterize([(gg, 1)], out_shape=dn.shape, transform=d.transform).astype(bool)
                px_ha = abs(d.transform.a * d.transform.e) / 1e4
            rec["dnbr_seen"] = float(np.isfinite(dn[P]).mean()) if P.any() else np.nan
            rec["dnbr_median"] = float(np.nanmedian(dn[P])) if P.any() else np.nan
            for t in THRESHOLDS:
                md = burn_metrics(np.isfinite(dn) & (dn >= t), P, px_ha)
                rec.update({f"dnbr{t:.2f}_{k}": v for k, v in md.items()})
                rec.update(rules(md, f"dNBR >= {t:.2f}"))
            fb = fill / "s2" / f"effis_{fid}_burnt.tif"
            if fb.exists():
                with rasterio.open(fb) as d:
                    b = d.read(1)
                    P2 = rasterize([(gg, 1)], out_shape=b.shape, transform=d.transform).astype(bool)
                    ha = abs(d.transform.a * d.transform.e) / 1e4
                rec["dNBR | paper rule (burnt map, >= 3 ha pixels inside)"] = float(((b == 1) & P2).sum() * ha) >= 3
        recs.append(rec)
        print(f"{fid} ({r.key}, {rec['role']}, {r.area_ha:.0f} ha): product {mp['px_in']:.1f} ha px / "
              f"{mp['patch_in']:.1f} ha in patches, paper {'yes' if rec['paper_detected'] else 'no'}", flush=True)
    D = pd.DataFrame(recs)
    D.to_csv(out / "fires_rules.csv", index=False)
    rule_cols = [c for c in D.columns if " | " in c]
    ind = D.role.isin(INDEPENDENT)
    R = pd.DataFrame([dict(rule=c, all=f"{int(D[c].fillna(False).sum())} of {int(D[c].notna().sum())}",
                           independent=f"{int(D.loc[ind, c].fillna(False).sum())} of {int(D.loc[ind, c].notna().sum())}")
                      for c in rule_cols])
    R.to_csv(out / "rules.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    chk = (D["product | >= 3 ha of 3-ha patches inside (paper)"] == D.paper_detected).all()
    print(f"\ncheck: the paper rule recomputed here {'matches' if chk else 'DIFFERS FROM'} effis/fires.csv")
    print("\nfires detected by rule (all scenes; scenes independent of training and selection):\n" + R.to_string(index=False))
    # bootstrap over scenes (resample scenes, keep all their fires)
    rng = np.random.default_rng(2026)
    keys = D.key.unique()
    boot = []
    for c in ["product | >= 3 ha of 3-ha patches inside (paper)", "product | a 3-ha patch overlaps the perimeter",
              "dNBR >= 0.10 | >= 3 ha of 3-ha patches inside (paper)", "dNBR >= 0.10 | >= 3 ha of burn pixels inside"]:
        if c not in D:
            continue
        v = D[c].fillna(False).astype(float).to_numpy()
        byk = {k: v[(D.key == k).to_numpy()] for k in keys}
        rates = []
        for _ in range(a.boot):
            s = rng.choice(keys, len(keys), replace=True)
            x = np.concatenate([byk[k] for k in s])
            rates.append(x.mean())
        lo, hi = np.percentile(rates, [2.5, 97.5])
        boot.append(dict(rule=c, rate=v.mean(), lo95=lo, hi95=hi, scenes=len(keys), fires=len(v)))
    if "dNBR >= 0.10 | >= 3 ha of 3-ha patches inside (paper)" in D:
        p = D["product | >= 3 ha of 3-ha patches inside (paper)"].astype(float).to_numpy()
        q = D["dNBR >= 0.10 | >= 3 ha of 3-ha patches inside (paper)"].fillna(False).astype(float).to_numpy()
        diffs = []
        for _ in range(a.boot):
            s = rng.choice(keys, len(keys), replace=True)
            idx = np.concatenate([np.flatnonzero((D.key == k).to_numpy()) for k in s])
            diffs.append(p[idx].mean() - q[idx].mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot.append(dict(rule="product minus dNBR >= 0.10, same rule (paper)", rate=p.mean() - q.mean(), lo95=lo,
                         hi95=hi, scenes=len(keys), fires=len(p)))
    B = pd.DataFrame(boot)
    B.to_csv(out / "bootstrap.csv", index=False)
    print("\ndetection rate with 95% bootstrap intervals over scenes:\n" + B.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
