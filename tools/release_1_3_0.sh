#!/usr/bin/env bash
# Final release of the L1B-onboard app for Argotec: 1.3.0 = scale-invariant model v3 under its own name, maps_valid
# fixed, checked, encapsulated, SDK suite at 40 s, delivery folder. Stops at the first failed check.
# From the project folder:
#   deactivate 2>/dev/null; source .venv/bin/activate
#   mkdir -p results/release_1_3_0 && bash tools/release_1_3_0.sh 2>&1 | tee results/release_1_3_0/release.log
set -euo pipefail
cd "$(dirname "$0")/.."
VER=1.3.0
OLD=burnscar_pynas_r2f4_scaleinv                     # name under which v3 was promoted (and v1 before it)
NEW=burnscar_pynas_r2f4_scaleinv_v3                  # the name it ships under (ARG3)
V3=models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3
APP=argos_app/burnscar_l1b
M=argos_sdk/models
T=argos_sdk/test_suite/app-to-test
OUT=results/release_1_3_0
LOOM=results/loom_v1/unpacked
GCH=results/scaleinv_checks/ground/chips             # IMH05 20260520 ground frames, converted by verify_scaleinv.py
PREV=deliveries/00_burnt-area-seg_20261210_L1B-onboard
D=deliveries/00_burnt-area-seg_$(date +%Y%m%d)_L1B-onboard
mkdir -p "$OUT"
stop(){ echo; echo "STOP: $*"; exit 1; }
sha(){ sha256sum "$1" | cut -d' ' -f1; }
[ "${VIRTUAL_ENV:-}" = "$PWD/.venv" ] || stop "activate this project's venv (now: ${VIRTUAL_ENV:-none})"
python -c "import openvino.runtime" 2>/dev/null || export PYTHONPATH="$PWD/tools/ovshim${PYTHONPATH:+:$PYTHONPATH}"
cp -a "$APP" "$OUT/app_before_patch"                  # to compare or roll back

echo "== 1. model: the v3 export, under the name $NEW"
VX=$(ls "$V3"/*.xml 2>/dev/null | head -1); [ -n "$VX" ] || stop "no .xml in $V3"
[ "$(sha "$M/$OLD.bin")" = "$(sha "${VX%.xml}.bin")" ] || stop "$M/$OLD.bin is not the v3 export in $V3"
[ "$(sha "$M/$OLD.xml")" = "$(sha "$VX")" ] || stop "$M/$OLD.xml is not the v3 export in $V3"
[ -f "$M/backup_v1/$OLD.bin" ] && [ "$(sha "$M/backup_v1/$OLD.bin")" = "$(sha "$M/$OLD.bin")" ] && stop "v1 and v3 weights are identical"
mkdir -p "$T/models"
for e in xml bin mapping; do
  [ -f "$M/$OLD.$e" ] || stop "missing $M/$OLD.$e"
  cp "$M/$OLD.$e" "$M/$NEW.$e"; cp "$M/$OLD.$e" "$T/models/$NEW.$e"
done
echo "  v3 .bin sha256 $(sha "$M/$NEW.bin")"

echo "== 2. app: version $VER, ARG3 $NEW, maps_valid"
python tools/release_patch.py "$APP" "$VER" "$NEW"
python -m py_compile "$APP/app/burnscar_app.py"
find "$APP" -name __pycache__ -prune -exec rm -rf {} +
rm -f "$APP/app/calibration.json"
grep -q 'os._exit(0)' "$APP/app/burnscar_app.py" || stop "no os._exit(0) at the end of the app (the October double-free abort)"

echo "== 3. the five Loom v1 chips, delivered settings, as on board (exit status, maps_valid, time)"
rm -rf "$OUT/loom_run"; mkdir -p "$OUT/loom_run"
set +e
python "$APP/app/burnscar_app.py" --run_id rel130 --device 0 --model "$M/$NEW.xml" --img-dir "$LOOM" \
       --output-dir "$OUT/loom_run" > "$OUT/loom_run.log" 2>&1
RC=$?
set -e
tail -3 "$OUT/loom_run.log"
[ $RC -eq 0 ] || stop "exit status $RC (see $OUT/loom_run.log)"
grep -Eq "double free|corruption|Traceback|Segmentation|Aborted" "$OUT/loom_run.log" && stop "crash text in $OUT/loom_run.log"
python - "$OUT/loom_run" "$VER" <<'PY'
import glob, json, sys, zipfile
z = glob.glob(f"{sys.argv[1]}/**/*.zip", recursive=True)
if not z: sys.exit("STOP: no output zip")
zf = zipfile.ZipFile(z[0]); s = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
print(f"  summary: version {s.get('version')}, {len(s['images'])} images, run {s.get('seconds')} s")
bad = []
for r in s["images"]:
    print(f"  {r['image'][:45]:45s} {r.get('chip', ''):8s} fresh {r.get('fresh_ha', 0):8.1f} ha  old {r.get('old_ha', 0):7.1f} ha"
          f"  maps_valid {r.get('maps_valid')}  {r.get('seconds')} s")
    if r.get("maps_valid") is not True: bad.append(r["image"])
if s.get("version") != sys.argv[2]: sys.exit("STOP: summary version is not " + sys.argv[2])
if len(s["images"]) != 5: sys.exit(f"STOP: expected 5 chips, got {len(s['images'])}")
if bad: sys.exit(f"STOP: maps_valid not true for {bad}")
json.dump(s, open(f"{sys.argv[1]}/summary.json", "w"), indent=1)
PY

echo "== 4. coastal ground frame IMH05 20260520 12:30:37 (v1 turned open sea into land tiles there)"
python - "$GCH" "$OUT/ground_v3" "$M/$NEW.xml" <<'PY'
import glob, os, sys
import numpy as np, rasterio
from PIL import Image
sys.path.insert(0, "tools"); import verify_scaleinv as V
src, out, model = sys.argv[1:]
if not os.path.isdir(src): sys.exit(f"STOP: {src} missing: rerun  python tools/verify_scaleinv.py ground ...")
_, recs = V.run_app(src, out, ["chips"], 0, model=model, register=False)
names = ["clear", "fresh", "old", "cloud", "shadow", "water"]
PAL = np.array([[190,190,190],[230,30,30],[140,70,20],[255,255,255],[60,60,60],[40,90,230]] + [[0,0,0]]*250, np.uint8)
ok, seen = True, False
for r in sorted(recs, key=lambda r: r["product"]):
    if not r.get("map"): continue
    prod = r["product"]; tag = prod[17:32]
    m = rasterio.open(os.path.join(out, "maps", r["map"])).read(1)[::4, ::4]; v = m != 255
    sh = {n: float((m[v] == k).mean()) for k, n in enumerate(names)}
    print(f"  {tag}  " + "  ".join(f"{n} {sh[n]:.3f}" for n in names))
    d = os.path.join(src, prod)
    x = [rasterio.open(f"{d}/chip-0_band-{k}.tif").read(1)[::4, ::4].astype(float) for k in (7, 3, 2)]
    rgb = np.stack([np.clip((b - np.percentile(b[b > 0], 2)) / max(np.ptp(np.percentile(b[b > 0], [2, 98])), 1e-9), 0, 1) for b in x], -1)
    Image.fromarray(np.hstack([(rgb * 255).astype(np.uint8), PAL[m]])).save(f"{out}/{tag}.png")
    if "T123037" in prod:
        seen = True
        if sh["water"] < 0.60 or sh["clear"] > 0.40: ok = False
if not seen: sys.exit("STOP: frame 20260520T123037 not among the ground chips in " + src)
if not ok: sys.exit("STOP: frame 12:30:37 still maps open sea as land (water < 0.60): see the PNG in " + out)
print(f"  pictures: {out}/*.png")
PY

echo "== 5. encapsulate and run Argotec's SDK suite, 40 s per chip"
touch "$OUT/.stamp"
(cd argos_sdk && python application_encapsulator.py --app_folder_path ../argos_app/burnscar_l1b) > "$OUT/encapsulate.log" 2>&1 \
  || { tail -20 "$OUT/encapsulate.log"; stop "encapsulation failed"; }
Z=$(find argos_sdk/encapsulated_apps -name '*.zip' -newer "$OUT/.stamp" | head -1)
[ -n "$Z" ] || stop "no new encapsulated app (see $OUT/encapsulate.log)"
TASK=$(basename "$Z" .zip); echo "$TASK" > "$OUT/task_id.txt"
echo "  task id $TASK, $(du -k "$Z" | cut -f1) KB"
unzip -l "$Z" | grep -q __pycache__ && stop "__pycache__ inside $Z"
unzip -p "$Z" '*burnscar_app.py' 2>/dev/null | grep -q "VERSION = \"$VER\"" || echo "  note: could not read the app inside $Z to confirm the version"
cp "$Z" "$T/app.zip"
(cd argos_sdk/test_suite/src && python3 main.py --zip-path ../app-to-test/app.zip --execution-time-limit-sec 40) \
  > "$OUT/performance_report.txt" 2>&1 || true
sed -r 's/\x1b\[[0-9;]*m//g' "$OUT/performance_report.txt" | grep -E "TEST|PASS|FAIL|EXCEED|RAM|KB|MB|time" | head -40
sed -r 's/\x1b\[[0-9;]*m//g' "$OUT/performance_report.txt" | grep -Eq "EXCEEDS|FAIL" && stop "a test of the SDK suite failed: $OUT/performance_report.txt"

echo "== 6. delivery folder"
rm -rf "$D" "$D.zip"; mkdir -p "$D/models" "$D/aoi"
cp "$Z" "$D/"
for e in xml bin mapping; do cp "$M/$NEW.$e" "$D/models/"; done
cp "$PREV"/aoi/*.geojson "$D/aoi/" 2>/dev/null || echo "  note: no AOIs copied from $PREV/aoi"
{
echo "ArgOS SDK test suite, $(date '+%Y-%m-%d %H:%M'), package L1B-onboard $VER, application $TASK.zip, model $NEW"
echo "sample: $(ls "$T"/sample_data/*/ 2>/dev/null | tr '\n' ' ')"
echo "this machine has no Myriad X: the network ran on the CPU, one inference thread; limit 40 s per chip"
echo
sed -r 's/\x1b\[[0-9;]*m//g' "$OUT/performance_report.txt" | grep -v "^#[0-9]\|Container app-\|^ *$"
} > "$D/performance_report.txt"
python - "$D" "$TASK" "$VER" "$NEW" "$OUT/loom_run/summary.json" <<'PY'
import datetime, json, sys
d, task, ver, model, summ = sys.argv[1:]
s = json.load(open(summ)); secs = [r["seconds"] for r in s["images"] if r.get("seconds")]
day = datetime.date.today().strftime("%-d %B %Y")
open(f"{d}/README.md", "w").write(f"""# Burn-scar mapper (PyNAS), L1B-onboard {ver} — delivery of {day}

ArgOS application: `{task}.zip` (task id {task}).
Model: `models/{model}.xml`, `.bin`, `.mapping` (OpenVINO 2022.3.1 FP16 IR, static input [1, 7, 256, 256], Myriad X).
Install the three model files in `/home/spacecloud/argos/models/` under these names (ARG3 = `{model}`); the
application loads `/models/<ARG3>.xml` and does not start with a model of another name.
SDK test suite: `performance_report.txt`.

## What the application does
- **Input:** L1B chips of the on-board preprocessor as deployed (Loom v1): one folder per acquisition, named like the
  product, files `chip-<n>_band-<k>.tif` (4096 x 4096, uint16). Bands 1-7 (blue ... NIR) are read; band 0 (PAN) is not.
- **Band registration:** the bands of the on-board chips can be several pixels apart; the application registers them
  before inference.
- **Normalisation independent of the radiometric scale:** each chip is normalised per band from its own statistics
  (10th and 90th percentiles; clearly dark sea is left out of the statistics in coastal chips). The maps therefore do
  not depend on the gain and offset with which the preprocessor stores each acquisition. No calibration file is needed
  and nothing is passed at run time.
- **Output:** `<run_id>_burnscar.zip` with a class map per chip that contains burn scars (clear land, fresh burn, old
  burn, cloud, cloud shadow, water) and `summary.json` (per chip: areas per class, time, band statistics).
  `maps_valid` is true for every processed chip; the spectral check in `summary.json` is for information only.
- **Exit:** the process exits with status 0 once the output zip is written.

## Changes since the package of October (1.1.2, L1C-flatsat)
- Reads the on-board L1B chips instead of L1C tiles, with band registration.
- Network retrained for the scale-independent normalisation (same architecture and size, 1.87 MB).
- Fixed: the October flatsat run ended with a `double free or corruption` abort after the output was written; the
  application now exits cleanly.

## Checked on the ground
- Argotec SDK suite with a 40 s limit per chip: all tests passed (`performance_report.txt`; CPU, no Myriad X here).
- The five Loom v1 sample chips: processed, exit status 0, {min(secs):.1f}-{max(secs):.1f} s per chip on one CPU thread.
- Changing the gain and offset of the input bands (by factors 0.5-3) leaves the maps unchanged (at least 98% of
  pixels in the same class) as long as values are not clipped.

## Flatsat run requested
- **Input:** chips from the on-board preprocessor as deployed, e.g. the Loom v1 sample chips; if possible also chips
  of IMH03 on 13 Aug 2026 12:26:58 UTC (Acri fire) and IMH03 on 24 Aug 2026 12:25:43 UTC (Monterosso Calabro fire),
  whose AOIs are in `aoi/`.
- **Device:** ARG2 = 1 (Myriad X).
- **What we need back:** the output zip, the log of the run, the exit status, the time per chip, and if possible the
  board power while idle and while the application runs.

## Known limitation
- Edges of thin cloud and haze can be mapped as fresh burn scar.
""")
print("  README.md written")
PY
(cd "$D" && sha256sum "$TASK.zip" models/* aoi/* > SHA256SUMS)
(cd deliveries && zip -qr "$(basename "$D").zip" "$(basename "$D")")
ls -la "$D" "$D/models"; ls -lh "$D.zip"
echo
echo "READY: $D.zip  (task id $TASK). Do not send $PREV: it is the untested build of 12 Dec 00:09."
