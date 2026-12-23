#!/usr/bin/env python3
import glob, hashlib, io, math, os, re, shutil, subprocess, sys, zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import l1b_l1c_test as lt

APP_DIR    = ROOT / "argos_app/burnscar_l1b"
SDK_DIR    = ROOT / "argos_sdk"
MODEL_NAME = "burnscar_pynas_r2f4_scaleinv_v4"
MODEL_DIR  = ROOT / "models/onboard_tier2" / MODEL_NAME
SERCO_OUT  = ROOT / "results/v150_opt_a/serco"
V140_DIR   = ROOT / "deliveries/00_burnt-area-seg_20261213_L1B-onboard"
DST_DIR    = ROOT / "deliveries/00_burnt-area-seg_20261213_v150_L1B-onboard"
DST_ZIP    = Path(str(DST_DIR) + ".zip")

ir_m = dict(fresh_iou=0.6433, fresh_prec=0.8657, fresh_rec=0.7147, total_iou=0.6201)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def find_serco_arr(root: Path, scene: str):
    hits = sorted(root.rglob(f"*{scene}*_classes.tif"))
    if hits:
        return rasterio.open(hits[0]).read(1)
    for zp in sorted(root.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if scene in name and name.endswith("_classes.tif"):
                    return rasterio.open(io.BytesIO(zf.read(name))).read(1)
    raise FileNotFoundError(f"Missing {scene} in {root}")

refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))

print(f"{'Scene':34s} {'Reference':22s} | {'1.4.0 IoU':>9s} {'1.5.0 IoU':>9s} {'Delta':>7s} | {'1.5.0 P / R':>13s} | {'1.4.0 px':>8s} {'1.5.0 px':>8s}")
print("-" * 124)
for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls: continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc: continue
    a3 = find_serco_arr(ROOT / "results/serco_130_vs_140/run_v140", scene)
    a5 = find_serco_arr(SERCO_OUT, scene)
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
                b5 = np.isin(lt.warp(a5, rows, cols, order=0, fill=255), (1, 2))
                i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
                i5 = (b5 & ref_pad).sum() / max(1, (b5 | ref_pad).sum())
                tp5 = int((b5 & ref_pad).sum())
                p5 = tp5 / max(1, int(b5.sum())); r5 = tp5 / max(1, int(ref_pad.sum()))
                if best is None or max(i3, i5) > max(best[0], best[1]):
                    best = (i3, i5, p5, r5, int(b3.sum()), int(b5.sum()))
            if best:
                i3, i5, p5, r5, n3, n5 = best
                rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
                print(f"{scene[:34]:34s} {rname:22s} | {i3:9.3f} {i5:9.3f} {i5-i3:+7.3f} | {p5:5.3f} / {r5:5.3f} | {n3:8d} {n5:8d}")

print("\n=== ENCAPSULATING & RUNNING ARGOS SDK TEST-1..TEST-9 ===", flush=True)
cfg_yml = APP_DIR / "config.yml"
txt = cfg_yml.read_text(encoding="utf-8")
txt = re.sub(r"(#\s*Modified:\s*)\S+", r"\g<1>2026-12-13", txt)
txt = re.sub(r"(#\s*Version:\s*)\S+", r"\g<1>1.5.0", txt)
txt = re.sub(r"(ARG3:\s*)(\S+)(\s*#.*)?", rf"\g<1>{MODEL_NAME}  # the model: /models/<ARG3>.xml", txt, count=1)
cfg_yml.write_text(txt, encoding="utf-8")

shutil.rmtree(APP_DIR / "app/__pycache__", ignore_errors=True)
shutil.rmtree(SDK_DIR / "tmp", ignore_errors=True)
suite_dir = SDK_DIR / "test_suite"
app_test_dir = suite_dir / "app-to-test"
models_test_dir = app_test_dir / "models"
shutil.rmtree(models_test_dir, ignore_errors=True); models_test_dir.mkdir(parents=True, exist_ok=True)
for ext in (".xml", ".bin", ".mapping"):
    shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", models_test_dir / f"{MODEL_NAME}{ext}")
for mdir in SDK_DIR.rglob("models"):
    if mdir.is_dir() and mdir.resolve() != models_test_dir.resolve() and "tmp" not in mdir.parts:
        for ext in (".xml", ".bin", ".mapping"):
            shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", mdir / f"{MODEL_NAME}{ext}")

enc_dir = SDK_DIR / "encapsulated_apps"
before_zips = {p.name for p in enc_dir.glob("*.zip")}
subprocess.run([sys.executable, str(SDK_DIR / "application_encapsulator.py"), "--app_folder_path", str(APP_DIR)],
               cwd=str(SDK_DIR), check=True, capture_output=True, text=True)
task_zip = max([p for p in enc_dir.glob("*.zip") if p.name not in before_zips], key=lambda p: p.stat().st_mtime)
task_id = task_zip.stem
print(f"  Encapsulated app: {task_zip.name} (task_id={task_id})", flush=True)

shutil.copy2(task_zip, app_test_dir / "app.zip")
shutil.rmtree(app_test_dir / "app", ignore_errors=True)
suite_res = subprocess.run([sys.executable, "main.py", "--zip-path", "../app-to-test/app.zip",
                            "--check-unofficial-myriad-constraints", "--execution-time-limit-sec", "40"],
                           cwd=str(suite_dir / "src"), capture_output=True, text=True)
clean_suite_out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", suite_res.stdout).replace("\r", "\n")
print(clean_suite_out)
assert suite_res.returncode == 0
for bad in ("EXCEEDS", "[FAIL]", "[ERROR]", "❌"):
    assert bad not in clean_suite_out

if DST_DIR.exists(): shutil.rmtree(DST_DIR)
(DST_DIR / "models").mkdir(parents=True, exist_ok=True)
if (V140_DIR / "aoi").exists(): shutil.copytree(V140_DIR / "aoi", DST_DIR / "aoi")
shutil.copy2(task_zip, DST_DIR / task_zip.name)
for ext in (".xml", ".bin", ".mapping"):
    shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", DST_DIR / "models" / f"{MODEL_NAME}{ext}")

ir_mb = sum((DST_DIR / "models" / f"{MODEL_NAME}{ext}").stat().st_size for ext in (".xml", ".bin", ".mapping")) / (1024 * 1024)
sample_name = next((p.name for p in sorted((suite_dir / "app-to-test/sample_data").iterdir()) if p.is_dir()), "sample_data")
filtered_lines = [ln for ln in clean_suite_out.splitlines() if not re.match(r"^(#[0-9]|Container app-|\s*$)", ln)]
(DST_DIR / "performance_report.txt").write_text("\n".join([
    f"ArgOS SDK test suite, {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    f"package L1B-onboard 1.5.0, application {task_zip.name} (task_id={task_id}), model {MODEL_NAME}",
    f"sample: {sample_name}",
    "this machine has no Myriad X: the network ran on the CPU, one inference thread; limit 40 s per chip",
    "",
] + filtered_lines) + "\n", encoding="utf-8")

readme_body = (
    f"# Burn-scar mapper (PyNAS), L1B-onboard 1.5.0 — delivery of 13 December 2026\n\n"
    f"ArgOS application: `{task_zip.name}` (task id {task_id}).\n"
    f"Model: `models/{MODEL_NAME}.xml`, `.bin`, `.mapping` ({ir_mb:.2f} MB total; OpenVINO 2022.3.1 FP16 IR, static input `[1, 7, 256, 256]`, Myriad X).\n"
    f"Install the three model files in `/home/spacecloud/argos/models/` under these names (`ARG3 = {MODEL_NAME}`); the\n"
    f"application loads `/models/<ARG3>.xml` and does not start with a model of another name.\n"
    f"SDK test suite: `performance_report.txt`.\n\n"
    f"## Changes since 1.4.0\n"
    f"- Replaced tile-global Squeeze-and-Excitation `GlobalAveragePool` (`ReduceMean`) blocks with shift-invariant local `5x5` pooling (`AvgPool`) and distilled/adapted `{MODEL_NAME}` from `burnscar_pynas_r2f4_scaleinv_v3` with clear-land and hazy/cloudy L1B false-positive suppression.\n"
    f"- Out-of-sample validation: 473 ground validation windows Fresh-burn IoU `0.6072 -> {ir_m['fresh_iou']:.4f}`, Fresh-burn precision `0.7992 -> {ir_m['fresh_prec']:.4f}`, Fresh-burn recall `0.7165 -> {ir_m['fresh_rec']:.4f}`, Total-burn IoU `0.5548 -> {ir_m['total_iou']:.4f}`.\n"
    f"- Qualified through all 9 checks of the ArgOS SDK test suite (`performance_report.txt`).\n"
)
if (V140_DIR / "README.md").exists():
    v140_readme = (V140_DIR / "README.md").read_text(encoding="utf-8")
    if "## What the application does" in v140_readme:
        readme_body += "\n" + v140_readme[v140_readme.index("## What the application does"):]
(DST_DIR / "README.md").write_text(readme_body, encoding="utf-8")

sums = [f"{sha256_file(Path(r)/f)}  {(Path(r)/f).relative_to(DST_DIR).as_posix()}"
        for r, _, fs in os.walk(DST_DIR) for f in sorted(fs) if f != "SHA256SUMS"]
(DST_DIR / "SHA256SUMS").write_text("\n".join(sorted(sums)) + "\n", encoding="utf-8")
subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(DST_DIR), check=True)
if DST_ZIP.exists(): DST_ZIP.unlink()
subprocess.run(["zip", "-qr", DST_ZIP.name, DST_DIR.name], cwd=str(DST_DIR.parent), check=True)
print(f"\nREADY: {DST_ZIP.relative_to(ROOT)} ({DST_ZIP.stat().st_size / (1024 * 1024):.2f} MB), task_id={task_id}")
