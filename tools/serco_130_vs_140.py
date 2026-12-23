#!/usr/bin/env python3
"""1.3.0 vs 1.4.0 on the Serco 2026 ground L1B fire scenes: does 1.4.0 (overlap + cloud halo guard) lose real burn?
Runs both apps (1.3.0 taken from the 20261212 delivery, 1.4.0 from argos_app/) on the same scenes, same model,
same settings, and compares the maps pixel by pixel. Writes everything under results/serco_130_vs_140/.
From the project folder, venv active:  python tools/serco_130_vs_140.py"""
import glob, json, os, shutil, subprocess, sys, zipfile
import numpy as np, rasterio

OUT = "results/serco_130_vs_140"
OLDZIP = glob.glob("deliveries/00_burnt-area-seg_20261212_L1B-onboard/*.zip")
NEWAPP = "argos_app/burnscar_l1b/app"
MODEL = "argos_sdk/models/burnscar_pynas_r2f4_scaleinv_v3.xml"
SCENES = sorted(glob.glob("data/new_test_serco/*1BST*.zip"))
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "tools"); import verify_scaleinv as V

# 1.3.0 app, exactly as delivered on 12 Dec
if len(OLDZIP) != 1: sys.exit(f"STOP: expected one app zip in the 20261212 delivery, found {OLDZIP}")
old = os.path.join(OUT, "app_130"); shutil.rmtree(old, ignore_errors=True); os.makedirs(old)
zf = zipfile.ZipFile(OLDZIP[0])
for want in ("app/burnscar_app.py", "app/model_input.json"):
    n = [x for x in zf.namelist() if x.endswith(want)]
    if not n: sys.exit(f"STOP: {want} not in {OLDZIP[0]}")
    open(os.path.join(old, os.path.basename(want)), "wb").write(zf.read(n[0]))
for d, v in ((old, "1.3.0"), (NEWAPP, "1.4.0")):
    if f'VERSION = "{v}"' not in open(os.path.join(d, "burnscar_app.py")).read(): sys.exit(f"STOP: {d} is not {v}")

# ground L1B scenes -> chip folders (red edge repeated 2 x 2 onto the full grid)
if not SCENES: sys.exit("STOP: no data/new_test_serco/*1BST*.zip")
raw = os.path.join(OUT, "l1b"); chips = os.path.join(OUT, "chips")
for z in SCENES:
    d = os.path.join(raw, os.path.basename(z)[:-4])
    if not os.path.isdir(d):
        zipfile.ZipFile(z).extractall(d)
if not os.path.isdir(chips):
    V.ground_to_chips(raw, chips)

def run(appdir, tag):
    o = os.path.join(OUT, f"run_{tag}"); shutil.rmtree(o, ignore_errors=True); os.makedirs(o)
    s = json.load(open(os.path.join(appdir, "model_input.json"))); s["layouts"] = ["chips"]
    sp = os.path.join(o, "settings.json"); json.dump(s, open(sp, "w"))
    r = subprocess.run([sys.executable, os.path.join(appdir, "burnscar_app.py"), "--run_id", tag, "--device", "0",
                        "--model", MODEL, "--img-dir", chips, "--output-dir", o, "--settings", sp,
                        "--min-burn-px", "0", "--max-output-mb", "100000", "--no-register"],
                       capture_output=True, text=True)
    open(os.path.join(o, "log.txt"), "w").write(r.stdout + r.stderr)
    if r.returncode: print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit(f"STOP: {tag} app failed")
    zf = zipfile.ZipFile(glob.glob(f"{o}/**/*.zip", recursive=True)[0])
    s = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
    maps = {}
    for rec in s["images"]:
        if rec.get("map"):
            n = next(x for x in zf.namelist() if x.endswith(rec["map"]))
            p = os.path.join(o, rec["map"]); open(p, "wb").write(zf.read(n)); maps[rec["product"]] = p
    return maps, s["classes"] if "classes" in s else json.load(open(os.path.join(appdir, "model_input.json")))["classes"]

print("running 1.3.0 ..."); m13, classes = run(old, "v130")
print("running 1.4.0 ..."); m14, _ = run(NEWAPP, "v140")
F, O, C = classes.index("fresh"), classes.index("old"), classes.index("cloud")
import cv2
rows = []
print(f"\n{'scene':34s} {'burn px 1.3.0':>13s} {'1.4.0':>9s} {'kept':>6s} {'burn IoU':>8s} {'fresh 1.3.0':>11s} {'1.4.0':>9s} {'lost near cloud':>15s}")
for prod in sorted(m13):
    if prod not in m14: continue
    a = rasterio.open(m13[prod]).read(1); b = rasterio.open(m14[prod]).read(1); v = (a != 255) & (b != 255)
    Ba, Bb = np.isin(a, [F, O]) & v, np.isin(b, [F, O]) & v
    lost = Ba & ~Bb
    near = cv2.dilate((b == C).astype(np.uint8), np.ones((33, 33), np.uint8)) > 0     # within 16 px of 1.4.0 cloud
    r = dict(scene=prod[:34], burn_130=int(Ba.sum()), burn_140=int(Bb.sum()),
             kept=round(float((Ba & Bb).sum() / max(Ba.sum(), 1)), 4),
             burn_iou=round(float((Ba & Bb).sum() / max((Ba | Bb).sum(), 1)), 4),
             fresh_130=int(((a == F) & v).sum()), fresh_140=int(((b == F) & v).sum()),
             lost_near_cloud=round(float((lost & near).sum() / max(lost.sum(), 1)), 3))
    rows.append(r)
    print(f"{r['scene']:34s} {r['burn_130']:13d} {r['burn_140']:9d} {r['kept']:6.3f} {r['burn_iou']:8.3f} "
          f"{r['fresh_130']:11d} {r['fresh_140']:9d} {r['lost_near_cloud']:15.2f}")
json.dump(rows, open(os.path.join(OUT, "compare.json"), "w"), indent=1)
bad = [r["scene"] for r in rows if r["burn_130"] > 5000 and r["kept"] < 0.95]
print("\nkept = share of 1.3.0 burn pixels that 1.4.0 still maps as burn; lost near cloud = share of the lost ones "
      "within 16 px of cloud (the halo guard)")
print("RESULT: " + ("1.4.0 keeps >= 95% of the 1.3.0 burn on every scene with burn" if not bad else
                    f"1.4.0 loses more than 5% of the burn on {bad}"))
