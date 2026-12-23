#!/usr/bin/env bash
# Checks for the scale-invariant app before the Argotec delivery. From the project folder, venv active:
#   bash tools/run_scaleinv_checks.sh 2>&1 | tee results/scaleinv_checks/checks2.log
# Everything is written under results/scaleinv_checks/. The delivered model_input.json is not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
LOOM=results/loom_v1/unpacked                          # real on-board chips
GROUND=data/enrico_l1b_2026                            # ground L1B products (IMG_DATA/*.B0k.tif + XML)
REF_MODEL=argos_sdk/models/burnscar_pynas_r2f4.xml     # the validated (paper) model, with its .bin next to it
STRETCH=${STRETCH:-0}                                  # STRETCH=1 to rerun the stretch test (50 runs, ~10 min)
OUT=results/scaleinv_checks
mkdir -p "$OUT"
python -c "import openvino.runtime" 2>/dev/null || export PYTHONPATH="$PWD/tools/ovshim${PYTHONPATH:+:$PYTHONPATH}"
python -c "import cv2" 2>/dev/null || pip install -q opencv-python-headless
[ -f "${REF_MODEL%.xml}.bin" ] || { echo "validated model not found: $REF_MODEL (+ .bin); set REF_MODEL"; exit 1; }

if [ "$STRETCH" = 1 ]; then
  echo "== 2+5: on-board gain/offset stretches on every real chip"
  python tools/verify_scaleinv.py stretch --chips "$LOOM" --out "$OUT/stretch"
fi

echo "== 4: land mask (Otsu) on every real chip"
python tools/verify_scaleinv.py eta --chips "$LOOM"

[ -d "$OUT/chips/maps" ] || python tools/verify_scaleinv.py run --img-dir "$LOOM" --out "$OUT/chips" --layouts chips

echo "== 1: ground L1B frames: new model on stored DN vs validated model on correct TOA reflectance (same pixels)"
python tools/verify_scaleinv.py ground --ground "$GROUND" --out "$OUT/ground" --ref-model "$REF_MODEL"

echo "== 3: on-board chip vs the same place in its ground frame (found by correlation)"
python tools/verify_scaleinv.py match --loom "$LOOM" --chips-maps "$OUT/chips/maps" --ground "$OUT/ground" --out "$OUT/match"
echo "== done"
