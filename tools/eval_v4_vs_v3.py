"""Head-to-head benchmark of scaleinv_v4_toa vs scaleinv_v3 (both inside exact v1.4.0 burnscar_app.py)
on: (1) all 6 Serco ground L1B scenes scored against Serco ground-truth reference masks, and
(2) all 5 Loom v1 chips (checking IMH06 diffuse-haze FPs and IMH05 coastal stability).
"""
import glob, json, math, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine

sys.path.insert(0, str(Path.cwd()))
import l1b_l1c_test as lt

APP = "argos_app/burnscar_l1b/app/burnscar_app.py"
SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
V3_XML = "argos_sdk/models/burnscar_pynas_r2f4_scaleinv_v3.xml"
V4_XML = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v4_toa/burnscar_pynas_r2f4_scaleinv_v4_toa.xml"
OUT = Path("results/v4_toa_eval")
OUT.mkdir(parents=True, exist_ok=True)


def run_app_and_extract(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool = False):
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, APP,
        "--run_id", run_id,
        "--device", "0",
        "--model", model_xml,
        "--img-dir", img_dir,
        "--output-dir", str(out_dir),
        "--settings", SETTINGS,
        "--min-burn-px", "0",
        "--max-output-mb", "100000",
    ]
    if no_register:
        cmd.append("--no-register")
    env = os.environ.copy(); env["PYTHONPATH"] = f"{Path.cwd()}/tools/ovshim:" + env.get("PYTHONPATH", ""); r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (out_dir / "log.txt").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-1200:], r.stderr[-1200:])
        raise RuntimeError(f"burnscar_app failed on {img_dir}")
    zpaths = glob.glob(str(out_dir / "**/*.zip"), recursive=True)
    if not zpaths:
        raise RuntimeError(f"No output zip in {out_dir}")
    maps = {}
    with zipfile.ZipFile(zpaths[0]) as zf:
        sum_name = next(n for n in zf.namelist() if n.endswith("summary.json"))
        summary = json.loads(zf.read(sum_name))
        for rec in summary.get("images", []):
            mname = rec.get("map")
            if mname:
                member = next(x for x in zf.namelist() if x.endswith(mname))
                dst = out_dir / mname
                dst.write_bytes(zf.read(member))
                maps[rec["product"]] = dst
    return maps, summary


print("=== 1. RUNNING v4_toa ON 6 SERCO GROUND L1B SCENES (--no-register parity with v3) ===")
v4_serco_dir = OUT / "serco_v4"
v4_maps, _ = run_app_and_extract(V4_XML, "results/serco_130_vs_140/chips", v4_serco_dir, "v4toa", no_register=True)

refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))
print(f"\n{'Scene':34s} {'Reference':22s} | {'v3 IoU':>7s} {'v4 IoU':>7s} {'Delta':>7s} | {'v3 px':>8s} {'v4 px':>8s}")
print("-" * 106)
for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls:
        continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc:
        continue
    f_v3 = f"results/serco_130_vs_140/run_v140/v140_{scene}_chip-0_classes.tif"
    f_v4 = v4_maps.get(scene)
    if f_v4 is None:
        matches = sorted(v4_serco_dir.glob(f"*{scene}*classes.tif"))
        if not matches:
            print(f"MISSING v4 map for {scene}")
            continue
        f_v4 = matches[0]
    with rasterio.open(f_v3) as d3, rasterio.open(f_v4) as d4:
        a3, a4 = d3.read(1), d4.read(1)
    lat0, lon0 = rpc["LatOffset"], rpc["LonOffset"]
    for ref_p in refs:
        with rasterio.open(ref_p) as rds:
            b = rds.bounds
            if not (b.left - 0.15 <= lon0 <= b.right + 0.15 and b.bottom - 0.15 <= lat0 <= b.top + 0.15):
                continue
            ref_mask = (rds.read(1) == 1.0)
            H, W, T, crs = rds.height, rds.width, rds.transform, rds.crs
            pad = int(math.ceil(0.0025 / abs(T.a)))
            T_pad = T * Affine.translation(-pad, -pad)
            Hp, Wp = H + 2 * pad, W + 2 * pad
            ref_pad = np.zeros((Hp, Wp), dtype=bool)
            ref_pad[pad:pad + H, pad:pad + W] = ref_mask
            best = None
            for axes in ("row=sample", "row=line"):
                rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
                if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5:
                    continue
                b3 = np.isin(lt.warp(a3, rows, cols, order=0, fill=255), (1, 2))
                b4 = np.isin(lt.warp(a4, rows, cols, order=0, fill=255), (1, 2))
                i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
                i4 = (b4 & ref_pad).sum() / max(1, (b4 | ref_pad).sum())
                if best is None or max(i3, i4) > max(best[0], best[1]):
                    best = (i3, i4, int(b3.sum()), int(b4.sum()))
            if best:
                i3, i4, n3, n4 = best
                rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
                print(f"{scene[:34]:34s} {rname:22s} | {i3:7.3f} {i4:7.3f} {i4-i3:+7.3f} | {n3:8d} {n4:8d}")

print("\n=== 2. RUNNING v3 vs v4_toa ON LOOM v1 CHIPS (full onboard registration) ===")
v3_loom_maps, s3 = run_app_and_extract(V3_XML, "data/loom_v1", OUT / "loom_v3", "v3", no_register=False)
v4_loom_maps, s4 = run_app_and_extract(V4_XML, "data/loom_v1", OUT / "loom_v4", "v4toa", no_register=False)

print(f"\n{'Loom Chip':38s} | {'v3 fresh%':>9s} {'v4 fresh%':>9s} | {'v3 old%':>7s} {'v4 old%':>7s} | {'v3 cld%':>7s} {'v4 cld%':>7s} | {'v3 wat%':>7s} {'v4 wat%':>7s}")
print("-" * 114)
for prod in sorted(v3_loom_maps):
    if prod not in v4_loom_maps:
        continue
    a3 = rasterio.open(v3_loom_maps[prod]).read(1)
    a4 = rasterio.open(v4_loom_maps[prod]).read(1)
    v3m, v4m = (a3 != 255), (a4 != 255)
    n3, n4 = max(1, int(v3m.sum())), max(1, int(v4m.sum()))
    def pct(arr, mask, denom, cls_id):
        return 100.0 * float(((arr == cls_id) & mask).sum()) / denom
    print(
        f"{prod[:38]:38s} | "
        f"{pct(a3,v3m,n3,1):8.3f}% {pct(a4,v4m,n4,1):8.3f}% | "
        f"{pct(a3,v3m,n3,2):6.3f}% {pct(a4,v4m,n4,2):6.3f}% | "
        f"{pct(a3,v3m,n3,3):6.2f}% {pct(a4,v4m,n4,3):6.2f}% | "
        f"{pct(a3,v3m,n3,5):6.2f}% {pct(a4,v4m,n4,5):6.2f}%"
    )
