#!/usr/bin/env bash
# Checks the 1.4.0 app (overlap + Hann blending, cloud/shadow halo guard) the same way 1.3.0 was checked, then
# re-encapsulates it (new task id), runs the SDK suite at 40 s and rebuilds the delivery. Stops at the first failure.
# From the project folder:
#   deactivate 2>/dev/null; source .venv/bin/activate
#   mkdir -p results/release_1_4_0 && bash tools/release_1_4_0.sh 2>&1 | tee results/release_1_4_0/release.log
set -euo pipefail
cd "$(dirname "$0")/.."
VER=1.4.0
NEW=burnscar_pynas_r2f4_scaleinv_v3
APP=argos_app/burnscar_l1b
M=argos_sdk/models
T=argos_sdk/test_suite/app-to-test
OUT=results/release_1_4_0
LOOM=results/loom_v1/unpacked
GCH=results/scaleinv_checks/ground/chips
REF=results/release_1_3_0/loom_run          # 1.3.0 run on the same chips, for comparison
D=deliveries/00_burnt-area-seg_20261213_L1B-onboard
mkdir -p "$OUT"
stop(){ echo; echo "STOP: $*"; exit 1; }
[ "${VIRTUAL_ENV:-}" = "$PWD/.venv" ] || stop "activate this project's venv (now: ${VIRTUAL_ENV:-none})"
[ -d "$D" ] || stop "no $D"
python -c "import openvino.runtime" 2>/dev/null || export PYTHONPATH="$PWD/tools/ovshim${PYTHONPATH:+:$PYTHONPATH}"
cp -a "$APP" "$OUT/app_before_patch_$(date +%H%M%S)"

echo "== 1. versions in all three files, model name, maps_valid"
if [ "${CHECK_ONLY:-0}" = 1 ]; then          # app already encapsulated: only read, change nothing
  grep -q "VERSION = \"$VER\"" "$APP/app/burnscar_app.py" || stop "burnscar_app.py is not $VER"
  grep -Eq "Version:\s*$VER" "$APP/config.yml" || stop "config.yml is not $VER"
  grep -Eq "ARG3:\s*$NEW" "$APP/config.yml" || stop "ARG3 is not $NEW"
  python -c "import json,sys; s=json.load(open('$APP/app/model_input.json')); sys.exit(0 if s.get('maps_valid') is True and s.get('otsu_eta_thresh')==0.7 else 'maps_valid/otsu_eta_thresh not as in 1.3.0')"
else
python tools/release_patch.py "$APP" "$VER" "$NEW"
fi
python -m py_compile "$APP/app/burnscar_app.py"
[ "${CHECK_ONLY:-0}" = 1 ] || { find "$APP" -name __pycache__ -prune -exec rm -rf {} +; rm -f "$APP/app/calibration.json"; }
grep -q 'os._exit(0)' "$APP/app/burnscar_app.py" || stop "no os._exit(0) at the end of the app"
grep -q 'from openvino.runtime import' "$APP/app/burnscar_app.py" || stop "openvino.runtime import missing"
[ -f "$M/$NEW.bin" ] && cmp -s "$M/$NEW.bin" "$D/models/$NEW.bin" || stop "model in $M differs from the one in $D/models"
[ "${CHECK_ONLY:-0}" = 1 ] || for e in xml bin mapping; do cp "$M/$NEW.$e" "$T/models/"; done
echo "  tiling and guard in the code:"; grep -nE "stride|hanning|halo|hann" "$APP/app/burnscar_app.py" | head -12

echo "== 2. the five Loom v1 chips: exit status, maps_valid, time per chip, change against 1.3.0"
rm -rf "$OUT/loom_run"; mkdir -p "$OUT/loom_run"
set +e
python "$APP/app/burnscar_app.py" --run_id rel140 --device 0 --model "$M/$NEW.xml" --img-dir "$LOOM" \
       --output-dir "$OUT/loom_run" > "$OUT/loom_run.log" 2>&1
RC=$?
set -e
[ $RC -eq 0 ] || { tail -20 "$OUT/loom_run.log"; stop "exit status $RC"; }
grep -Eq "double free|corruption|Traceback|Segmentation|Aborted" "$OUT/loom_run.log" && stop "crash text in $OUT/loom_run.log"
python - "$OUT/loom_run" "$REF" "$VER" <<'PY'
import glob, io, json, sys, zipfile
import numpy as np, rasterio
new, ref, ver = sys.argv[1:]
def load(folder):
    z = glob.glob(f"{folder}/**/*.zip", recursive=True)
    if not z: return None, {}
    zf = zipfile.ZipFile(z[0]); s = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
    maps = {n.split("_", 1)[1]: zf.read(n) for n in zf.namelist() if n.endswith("_classes.tif")}
    return s, maps
s, mn = load(new); s0, mo = load(ref)
if s is None: sys.exit("STOP: no output zip")
if s.get("version") != ver: sys.exit(f"STOP: summary version {s.get('version')}, not {ver}")
if len(s["images"]) != 5: sys.exit(f"STOP: expected 5 chips, got {len(s['images'])}")
old = {r["image"]: r for r in (s0 or {}).get("images", [])}
secs = []
for r in s["images"]:
    o = old.get(r["image"], {}); secs.append(r.get("seconds") or 0)
    line = (f"  {r['image'][:30]:30s} {r.get('chip', '')[:8]:8s} fresh {r.get('fresh_ha', 0):7.1f} ha (1.3.0 {o.get('fresh_ha', float('nan')):7.1f})"
            f"  old {r.get('old_ha', 0):6.1f}  maps_valid {r.get('maps_valid')}  {r.get('seconds')} s"
            f" (network+blend {r.get('classify_s')} s; 1.3.0 {o.get('seconds')} s / {o.get('classify_s')} s)")
    k = next((k for k in mn if r["image"] in k or k.startswith(r["image"])), None)
    if k and k in mo:
        a = rasterio.open(io.BytesIO(mn[k])).read(1); b = rasterio.open(io.BytesIO(mo[k])).read(1)
        v = (a != 255) & (b != 255); line += f"  same class as 1.3.0 {float((a[v] == b[v]).mean()):.4f}"
    print(line)
    if r.get("maps_valid") is not True: sys.exit(f"STOP: maps_valid not true for {r['image']}")
print(f"  time per chip {min(secs):.1f}-{max(secs):.1f} s on one CPU thread")
json.dump(s, open(f"{new}/summary.json", "w"), indent=1)
PY

echo "== 3. Myriad X time estimate (the SDK suite measures the CPU only)"
python - "$APP/app/burnscar_app.py" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"stride\s*[=:]\s*(?:int\()?\s*(\d+)", t) or re.search(r'"stride"\s*:\s*(\d+)', t)
stride = int(m.group(1)) if m else None
if stride is None:
    print("  could not find the stride in the code: count the network calls per chip in the log instead"); sys.exit()
n = ((4096 - 256 + stride - 1) // stride + 1) ** 2
per_tile = 11.9 / 256      # November flatsat, Myriad X: 11.9 s of network for a 4096 x 4096 chip of 256 tiles
est = n * per_tile + 3.5   # + registration, reading and writing (November: 15.1 s total vs 11.9 s network)
print(f"  stride {stride}: {n} network calls per 4096 x 4096 chip (256 without overlap)")
print(f"  estimated time on the Myriad X: {est:.0f} s per chip (budget 40 s)")
if est > 36: print("  WARNING: too close to or above the 40 s budget on the Myriad X")
PY

echo "== 4. coastal ground frame IMH05 20260520 12:30:37"
python - "$GCH" "$OUT/ground" "$M/$NEW.xml" <<'PY'
import os, sys
import numpy as np, rasterio
sys.path.insert(0, "tools"); import verify_scaleinv as V
src, out, model = sys.argv[1:]
if not os.path.isdir(src): print(f"  {src} missing: skipped"); sys.exit()
_, recs = V.run_app(src, out, ["chips"], 0, model=model, register=False)
names = ["clear", "fresh", "old", "cloud", "shadow", "water"]
for r in sorted(recs, key=lambda r: r["product"]):
    if not r.get("map"): continue
    m = rasterio.open(os.path.join(out, "maps", r["map"])).read(1); v = m != 255
    print(f"  {r['product'][17:32]}  " + "  ".join(f"{n} {float((m[v] == k).mean()):.3f}" for k, n in enumerate(names)))
PY

echo "== 5. input robustness (8 cases)"
[ -f tools/input_robustness.sh ] && bash tools/input_robustness.sh 2>&1 | grep -E "^[A-H]:" || echo "  tools/input_robustness.sh missing: skipped"

if [ "${CHECK_ONLY:-0}" = 1 ]; then echo; echo "CHECKS DONE (no re-encapsulation, delivery untouched)"; exit 0; fi
echo "== 6. encapsulate (new task id) and run Argotec's SDK suite, 40 s per chip"
touch "$OUT/.stamp"
(cd argos_sdk && python application_encapsulator.py --app_folder_path ../argos_app/burnscar_l1b) > "$OUT/encapsulate.log" 2>&1 \
  || { tail -20 "$OUT/encapsulate.log"; stop "encapsulation failed"; }
Z=$(find argos_sdk/encapsulated_apps -name '*.zip' -newer "$OUT/.stamp" | head -1)
[ -n "$Z" ] || stop "no new encapsulated app (see $OUT/encapsulate.log)"
TASK=$(basename "$Z" .zip); echo "$TASK" > "$OUT/task_id.txt"
echo "  task id $TASK, $(du -k "$Z" | cut -f1) KB"
unzip -l "$Z" | grep -q __pycache__ && stop "__pycache__ inside $Z"
cp "$Z" "$T/app.zip"
(cd argos_sdk/test_suite/src && python3 main.py --zip-path ../app-to-test/app.zip --execution-time-limit-sec 40) \
  > "$OUT/performance_report.txt" 2>&1 || true
sed -r 's/\x1b\[[0-9;]*m//g' "$OUT/performance_report.txt" | grep -E "TEST|PASS|FAIL|EXCEED|RAM|KB|MB|time" | head -40
sed -r 's/\x1b\[[0-9;]*m//g' "$OUT/performance_report.txt" | grep -Eq "EXCEEDS|FAIL" && stop "a test of the SDK suite failed"

echo "== 7. delivery: new app zip, report, README, checksums"
find "$D" -maxdepth 1 -name '*.zip' -delete
cp "$Z" "$D/"
{
echo "ArgOS SDK test suite, $(date '+%Y-%m-%d %H:%M'), package L1B-onboard $VER, application $TASK.zip, model $NEW"
echo "sample: $(ls "$T"/sample_data/*/ 2>/dev/null | tr '\n' ' ')"
echo "this machine has no Myriad X: the network ran on the CPU, one inference thread; limit 40 s per chip"
echo
sed -r 's/\x1b\[[0-9;]*m//g' "$OUT/performance_report.txt" | grep -v "^#[0-9]\|Container app-\|^ *$"
} > "$D/performance_report.txt"
python - "$D/README.md" "$TASK" "$VER" "$OUT/loom_run/summary.json" <<'PY'
import json, re, sys
p, task, ver, summ = sys.argv[1:]; t = open(p).read()
t = re.sub(r"\b[0-9a-f]{26}\b", task, t)
t = re.sub(r"L1B-onboard 1\.[0-9]\.[0-9]", f"L1B-onboard {ver}", t)
secs = [r["seconds"] for r in json.load(open(summ))["images"] if r.get("seconds")]
t = re.sub(r"processed, exit status 0, [0-9.]+-[0-9.]+ s per chip", f"processed, exit status 0, {min(secs):.1f}-{max(secs):.1f} s per chip", t)
add = ("- Overlapping tiles (50%) blended with a Hann window: no seams at the tile borders.\n"
       "- Burn pixels in a halo around cloud and cloud shadow are suppressed (fewer false burns at cloud edges).\n")
if "Hann window" not in t:
    t, n = re.subn(r"(## Changes since the package of October[^\n]*\n)", r"\1" + add, t, count=1)
    if n != 1: sys.exit("STOP: 'Changes since' section not found in README")
open(p, "w").write(t); print("  README updated: task id, version, time per chip, changes")
PY
grep -n "$TASK\|$VER\|Hann" "$D/README.md" | head
(cd "$D" && sha256sum $(ls *.zip) models/* aoi/* > SHA256SUMS && sha256sum -c SHA256SUMS)
rm -f "$D.zip"; (cd deliveries && zip -qr "$(basename "$D").zip" "$(basename "$D")")
ls -lh "$D.zip"
echo; echo "READY: $D.zip (task id $TASK). Check the Myriad estimate (step 3) and the 1.3.0 comparison (step 2) before sending."
