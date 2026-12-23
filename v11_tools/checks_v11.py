"""Three checks the first review asks for, on the outputs of paper_fill. Run from the repository root:

    python checks_v11.py --out results/paper_fill [--effis2025 data/effis/effis_IT_2025.json]

1. Scene roles of the detection fires: which of the 14 fires (>= 5 ha, observed) lie on test, L1B-test, validation or
   architecture-search scenes. Confirms the sentence "6 of 7 fires in scenes with no role in training or selection".
2. Fire-level overlap with training (HEO): every scene of role train, search or val that imaged one of these fires, or
   one of the three S4-08 fires, after the fire date (the burn scar may then be in the training or selection data).
   The simulated PhiSat-2 scenes are not in matches.csv: check them from the pool's own scene list (see the note below).
3. Burns mapped outside the 2026 perimeters against the EFFIS perimeters of 2025 (old burns are up to a year old),
   if --effis2025 is given.
"""
import argparse
from pathlib import Path

import pandas as pd

S408 = {"636254": "Monterosso Calabro", "562306": "Acri", "595860": "Ricadi"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/paper_fill")
ap.add_argument("--effis2025", help="EFFIS burnt areas of 2025 (GeoJSON, GeoPackage or shapefile)")
ap.add_argument("--near", type=float, default=300.0, help="m: an outside burn this close to a 2025 perimeter counts")
a = ap.parse_args()
out = Path(a.out)

M = pd.read_csv(out / "scenes" / "matches.csv", dtype={"fire_id": str})
F = pd.read_csv(out / "effis" / "fires.csv", dtype={"fire_id": str})
obs = F["observed"].astype(str).str.lower().isin(["true", "1"])
D = F[obs & (F.area_ha >= 5)].copy()
print(f"1. The {len(D)} detection fires (>= 5 ha) by the role of their scene")
cols = [c for c in ("fire_id", "province", "area_ha", "delay_days", "role", "detected") if c in D.columns]
print(D[cols].sort_values("role").to_string(index=False))
if "role" in D.columns:
    det = D["detected"].astype(str).str.lower().isin(["true", "1"])
    for roles, name in [({"test", "unused", "l1btest"}, "no role in training or selection"),
                        ({"val"}, "validation"), ({"search"}, "architecture search")]:
        k = D.role.isin(roles)
        print(f"   {name}: {int((k & det).sum())} of {int(k.sum())} detected")

ids = set(D.fire_id) | set(S408)
L = M[M.fire_id.isin(ids) & M.role.isin(["train", "search", "val"]) & (M.delay_days >= 0)]
print(f"\n2. HEO scenes of role train, search or val that imaged these fires after the fire: {len(L)}")
if len(L):
    L = L.assign(name=L.fire_id.map(S408).fillna(""))
    print(L[[c for c in ("fire_id", "name", "area_ha", "key", "role", "delay_days", "relation") if c in L.columns]]
          .sort_values(["fire_id", "delay_days"]).to_string(index=False))
    print("   For each one, check whether a window of that scene in the pool covers the perimeter.")
print("   Simulated scenes: list the Sentinel-2 products of the pool (train_windows.csv, column scene) acquired after\n"
      "   each fire date on a tile that covers it; the pool's labels came from the same EFFIS perimeters.")

if a.effis2025:
    import geopandas as gpd
    P = pd.read_csv(out / "effis" / "outside_patches.csv")
    lon = next((c for c in P.columns if c.lower() in ("lon", "longitude", "x")), None)
    lat = next((c for c in P.columns if c.lower() in ("lat", "latitude", "y")), None)
    if lon is None or lat is None:
        raise SystemExit(f"3. outside_patches.csv has no lon/lat columns: {list(P.columns)}")
    G = gpd.GeoDataFrame(P, geometry=gpd.points_from_xy(P[lon], P[lat]), crs=4326).to_crs(32633)
    E = gpd.read_file(a.effis2025).to_crs(32633)
    E["geometry"] = E.buffer(a.near)
    J = gpd.sjoin(G, E[["geometry"]], predicate="within", how="left")
    hit = J.index_right.notna().groupby(level=0).any()
    area = next((c for c in P.columns if "ha" in c.lower()), None)
    print(f"\n3. Burns outside the 2026 perimeters within {a.near:.0f} m of a 2025 perimeter: {int(hit.sum())} of {len(P)}"
          + (f" ({P.loc[hit[hit].index, area].sum():.0f} of {P[area].sum():.0f} ha)" if area else ""))
