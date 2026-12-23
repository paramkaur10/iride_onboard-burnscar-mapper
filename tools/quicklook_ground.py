#!/usr/bin/env python3
"""Quick looks and reflectance numbers for the ground check: which model is right on each IMH05 frame?
From the project folder:  python tools/quicklook_ground.py   (writes results/scaleinv_checks/quicklook/)"""
import glob, json, math, os
import numpy as np, rasterio
from PIL import Image, ImageDraw

G = "results/scaleinv_checks/ground"; OUT = "results/scaleinv_checks/quicklook"; os.makedirs(OUT, exist_ok=True)
ESUN = [2081, 1815, 1555, 1424, 1286, 1181, 1027]; F = 8
PAL = np.array([[190, 190, 190], [230, 30, 30], [140, 70, 20], [255, 255, 255], [60, 60, 60], [40, 90, 230]] + [[0, 0, 0]] * 250, np.uint8)
NAMES = ["clear", "fresh", "old", "cloud", "shadow", "water"]

def small(path):
    with rasterio.open(path) as s:
        return s.read(1)[::F, ::F].astype(np.float64)

def mp(folder, prod):
    m = [f for f in glob.glob(f"{G}/{folder}/maps/*_classes.tif") if prod[:60] in f]
    return small(m[0]).astype(np.uint8) if m else None

def rgb(b):   # NIR, red, green
    out = []
    for x in b:
        v = x[x > 0]; lo, hi = np.percentile(v, [2, 98]) if v.size else (0, 1)
        out.append(np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1))
    return (np.stack(out, -1) * 255).astype(np.uint8)

def panel(imgs, titles, path):
    h = max(i.shape[0] for i in imgs); W = sum(i.shape[1] for i in imgs) + 10 * (len(imgs) - 1)
    canvas = Image.new("RGB", (W, h + 40), "white"); d = ImageDraw.Draw(canvas); x = 0
    for i, t in zip(imgs, titles):
        canvas.paste(Image.fromarray(i), (x, 20)); d.text((x + 4, 4), t, fill="black"); x += i.shape[1] + 10
    lx = 4
    for k, n in enumerate(NAMES):
        d.rectangle([lx, h + 25, lx + 12, h + 37], fill=tuple(int(c) for c in PAL[k]), outline="black"); d.text((lx + 16, h + 25), n, fill="black"); lx += 80
    canvas.save(path)

for d in sorted(glob.glob(f"{G}/chips/*")):
    prod = os.path.basename(d); cal = json.load(open(f"{d}/calibration.json"))
    X = np.stack([small(f"{d}/chip-0_band-{k}.tif") for k in range(1, 8)]); valid = (X > 0).all(0)
    t = prod[17:25]; doy = int(np.datetime64(f"{t[:4]}-{t[4:6]}-{t[6:]}").astype("datetime64[D]").item().timetuple().tm_yday)
    dd = 1 - 0.01672 * math.cos(math.radians(0.9856 * (doy - 4)))
    u = dd * dd / math.sin(math.radians(cal.get("sun_elevation", 60)))
    E = cal.get("esun", ESUN)
    R = np.stack([math.pi * u / E[b] * (cal["gain"][b] * (X[b] - 1) + cal["offset"][b]) for b in range(7)])
    nir = R[6][valid]; dark = valid & (R[6] < np.percentile(nir, 30)) if nir.size else valid
    print(f"\n{prod[:60]}  valid {valid.mean():.2f}  gain {np.round(cal['gain'], 4).tolist()}  offset {np.round(cal['offset'], 2).tolist()}")
    print("  TOA reflectance, median all    ", np.round([np.median(R[b][valid]) for b in range(7)], 3).tolist())
    print("  TOA reflectance, darkest 30% NIR", np.round([np.median(R[b][dark]) for b in range(7)], 3).tolist(), "(sea: NIR ~0.01-0.04)")
    print("  stored DN, median all          ", np.round([np.median(X[b][valid]) for b in range(7)], 0).tolist())
    n, v = mp("new", prod), mp("validated", prod)
    for name, m in (("new", n), ("validated", v)):
        if m is not None:
            print(f"  {name:9s} classes (1/8 px): " + ", ".join(f"{NAMES[k]} {(m == k).mean():.3f}" for k in range(6)))
    imgs = [rgb([X[6], X[2], X[1]])] + [PAL[m] for m in (n, v) if m is not None]
    panel(imgs, ["NIR-red-green (DN)", "new model (scaleinv, DN)", "validated model (reflectance)"][:len(imgs)], f"{OUT}/{prod[:48]}.png")

for f in glob.glob("results/loom_v1/unpacked/**/IMH05*/chip-6_band-7.tif", recursive=True):
    d = os.path.dirname(f); X = [small(f"{d}/chip-6_band-{k}.tif") for k in (7, 3, 2)]
    m = [x for x in glob.glob("results/scaleinv_checks/chips/maps/*IMH05*chip-6_classes.tif")]
    if m:
        panel([rgb(X), PAL[small(m[0]).astype(np.uint8)]], ["on-board chip-6 NIR-red-green", "new model on chip"], f"{OUT}/IMH05_onboard_chip-6.png")
print(f"\nquick looks in {OUT}/")