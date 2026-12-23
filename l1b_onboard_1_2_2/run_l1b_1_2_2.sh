#!/usr/bin/env bash
# L1B-onboard 1.2.2 on the Loom v1 samples, on the CPU, before encapsulation. Run from the repository root, in the
# environment that ran loom_v1_check (it needs numpy, rasterio or tifffile, openvino), after loom_v1_check has unpacked
# the samples into results/loom_v1/unpacked/. Writes results/l1b_1_2_2/.
set -eu
R=l1b_onboard_1_2_2
MODEL=deliveries/00_burnt-area-seg_20261019_L1B-onboard/models/burnscar_pynas_r2f4.xml
IMG=$(dirname "$(find results/loom_v1/unpacked -name 'chip-*_band-1.tif' | head -1)")/..
[ -e "$MODEL" ] && [ -e "${MODEL%.xml}.bin" ] || { echo "no $MODEL (+ .bin)"; exit 1; }
[ -d "$IMG" ] || { echo "no unpacked Loom samples: run loom_v1_check first"; exit 1; }
rm -rf argos_app/burnscar_l1b && cp -r "$R/burnscar" argos_app/burnscar_l1b
echo "app copied to argos_app/burnscar_l1b (argos_app/burnscar, used by L1C-flatsat, is left as it is)"
mkdir -p results/l1b_1_2_2/shim && cp "$R/ov_shim_sitecustomize.py" results/l1b_1_2_2/shim/sitecustomize.py
export PYTHONPATH="$PWD/results/l1b_1_2_2/shim${PYTHONPATH:+:$PYTHONPATH}"   # openvino.runtime on newer OpenVINO too
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
for mode in reg noreg; do
    extra=""; [ "$mode" = noreg ] && extra="--no-register"
    rm -rf "results/l1b_1_2_2/$mode"
    echo "== $mode"
    $TIME python3 argos_app/burnscar_l1b/app/burnscar_app.py --run_id l1b122 --device 0 --model "$MODEL" \
        --img-dir "$IMG" --output-dir "results/l1b_1_2_2/$mode" $extra 2> "results/l1b_1_2_2/$mode.time" \
        | tee "results/l1b_1_2_2/$mode.log"
    grep -E "Maximum resident|Elapsed" "results/l1b_1_2_2/$mode.time" || tail -3 "results/l1b_1_2_2/$mode.time"
done
python3 "$R/compare_runs.py" results/l1b_1_2_2/reg results/l1b_1_2_2/noreg | tee results/l1b_1_2_2/compare.txt
(cd argos_app/burnscar_l1b && zip -qr /tmp/l1b_app_size.zip . && ls -l /tmp/l1b_app_size.zip | awk '{printf "app folder zipped: %.1f KB (limit 100 KB)\n", $5/1024}')
