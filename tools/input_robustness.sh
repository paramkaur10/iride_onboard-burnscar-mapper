#!/usr/bin/env bash
# How the delivered app (1.3.0) behaves with the ways the on-board folder could be laid out or go wrong.
# Uses one real Loom v1 chip folder (IMH05 chip-6) through symlinks, the delivered settings and the v3 model.
# From the project folder, project venv active:  bash tools/input_robustness.sh 2>&1 | tee results/input_robustness/run.log
set -uo pipefail
cd "$(dirname "$0")/.."
APP=argos_app/burnscar_l1b/app/burnscar_app.py
MODEL=argos_sdk/models/burnscar_pynas_r2f4_scaleinv_v3.xml
OUT=results/input_robustness
python -c "import openvino.runtime" 2>/dev/null || export PYTHONPATH="$PWD/tools/ovshim${PYTHONPATH:+:$PYTHONPATH}"
SRC=$(find results/loom_v1/unpacked -type d -name 'IMH05_R_ST_DOPT8_*' | head -1)
[ -n "$SRC" ] || { echo "no IMH05 Loom folder under results/loom_v1/unpacked"; exit 1; }
P=$(basename "$SRC"); rm -rf "$OUT"; mkdir -p "$OUT/in"
link(){ mkdir -p "$1"; for f in "$SRC"/*; do ln -s "$PWD/$f" "$1/"; done; }

link "$OUT/in/parent/$P"                                    # A: data folder holding the product folder (as tested)
link "$OUT/in/product"; mv "$OUT/in/product" "$OUT/in/$P"   # B: the product folder itself is the data folder
mkdir -p "$OUT/in/B"; mv "$OUT/in/$P" "$OUT/in/B/"
link "$OUT/in/noname/data_sample"                           # C: folder name without product name or time
link "$OUT/in/extra/$P"; echo '{}' > "$OUT/in/extra/$P/meta.json"; touch "$OUT/in/extra/$P/chip-6_band-1.tif.aux.xml" \
  "$OUT/in/extra/$P/.hidden" "$OUT/in/extra/$P/readme.txt"  # D: other files next to the chips
link "$OUT/in/missing/$P"; rm "$OUT/in/missing/$P/chip-6_band-5.tif"            # E: one band missing
link "$OUT/in/broken/$P"; rm "$OUT/in/broken/$P/chip-6_band-7.tif"; head -c 5000 "$SRC/chip-6_band-7.tif" \
  > "$OUT/in/broken/$P/chip-6_band-7.tif"                   # F: one band truncated (partial write)
mkdir -p "$OUT/in/empty"                                    # G: no chips at all
link "$OUT/in/two/$P"; link "$OUT/in/two/${P/T123028/T123029}"                     # H: two products in one run

declare -A DIR=([A]=parent [B]=B/$P [C]=noname [D]=extra [E]=missing [F]=broken [G]=empty [H]=two)
for k in A B C D E F G H; do
  o="$OUT/out_$k"; mkdir -p "$o"
  python "$APP" --run_id rob$k --device 0 --model "$MODEL" --img-dir "$OUT/in/${DIR[$k]}" --output-dir "$o" > "$o.log" 2>&1
  rc=$?; crash=$(grep -Ec "Traceback|double free|corruption|Segmentation|Aborted" "$o.log")
  python - "$k" "$o" "$rc" "$crash" <<'PY'
import glob, hashlib, json, sys, zipfile
k, o, rc, crash = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
z = glob.glob(f"{o}/**/*.zip", recursive=True)
if not z:
    print(f"{k}: exit {rc}, crash lines {crash}, NO OUTPUT ZIP"); sys.exit()
zf = zipfile.ZipFile(z[0]); s = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("summary.json"))))
maps = {n: hashlib.sha1(zf.read(n)).hexdigest()[:10] for n in zf.namelist() if n.endswith("_classes.tif")}
imgs = [f"{r.get('fresh_px')}fresh/{r.get('maps_valid')}" for r in s.get("images", [])]
skipped = s.get("skipped") or s.get("images_skipped") or ""
print(f"{k}: exit {rc}, crash lines {crash}, images {len(imgs)} {imgs}, maps {list(maps.values())}, skipped {str(skipped)[:150]}")
PY
done
echo
echo "Expected: every case exit 0 and crash lines 0; A, B, C, D the same fresh px as A; E and F skip the chip with a"
echo "message (or map it without that band) without stopping the run; G an output zip with 0 images; H two images."
echo "Logs: $OUT/out_<case>.log"
