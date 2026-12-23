"""Compare the two CPU runs of the L1B-onboard 1.2.2 app on the Loom v1 samples (with and without band registration)
with the offsets, sun elevation and U found by loom_v1_check (results/loom_v1/offsets.csv, images.csv)."""
import json, sys, zipfile
from pathlib import Path
import pandas as pd

def summary(d):
    z = next(Path(d).glob("*_burnscar.zip"))
    with zipfile.ZipFile(z) as f:
        return json.loads(f.read(next(n for n in f.namelist() if n.endswith("_summary.json"))))

reg, noreg = summary(sys.argv[1]), summary(sys.argv[2])
names = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
off = pd.read_csv("results/loom_v1/offsets.csv") if Path("results/loom_v1/offsets.csv").exists() else None
rows = []
nr = {r["image"]: r for r in noreg["images"]}
for r in reg["images"]:
    c = r.get("conversion", {})
    rec = dict(image=r["image"][:40], product_time=c.get("time_utc"), sun_elev=c.get("sun_elevation"), u=c.get("u"),
               register_s=r.get("registration_s"), classify_s=r.get("classify_s"), total_s=r.get("seconds"),
               fresh_ha=r.get("fresh_ha"), fresh_ha_no_register=nr.get(r["image"], {}).get("fresh_ha"))
    for k, v in r.get("registration", {}).items():
        rec[f"{names[int(k) - 1]}_shift"] = f"{v['applied'][0]:+d}/{v['applied'][1]:+d}" + (
            f"~{v['change_along_chip_px']:.0f}" if v.get("change_along_chip_px", 0) > 2 else "")
    rows.append(rec)
D = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(D.to_string(index=False))
print("\n~N: the offset changes by N px along the chip; the band is shifted row by row")
if off is not None:
    print("\nloom_v1_check, translation offsets (dy/dx) for the same images:")
    off["shift"] = off.dy.round().astype(int).map("{:+d}".format) + "/" + off.dx.round().astype(int).map("{:+d}".format)
    print(off.pivot(index="image", columns="band", values="shift")[["blue", "green", "re1", "re2", "re3", "nir"]].to_string())
