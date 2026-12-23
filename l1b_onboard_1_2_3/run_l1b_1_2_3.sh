#!/usr/bin/env bash
# L1B-onboard 1.2.3 on the Loom v1 samples, on the CPU, before encapsulation. Run from the repository root, in the
# environment that ran loom_v1_check (it needs numpy, rasterio or tifffile, openvino), after loom_v1_check has unpacked
# the samples into results/loom_v1/unpacked/. Writes results/l1b_1_2_3/.
set -eu
R=l1b_onboard_1_2_3
MODEL=argos_sdk/models/burnscar_pynas_r2f4_scaleinv.xml
IMG=$(dirname "$(find results/loom_v1/unpacked -name 'chip-*_band-1.tif' | head -1)")/..
[ -e "$MODEL" ] && [ -e "${MODEL%.xml}.bin" ] || { echo "no $MODEL (+ .bin)"; exit 1; }
[ -d "$IMG" ] || { echo "no unpacked Loom samples: run loom_v1_check first"; exit 1; }
rm -rf argos_app/burnscar_l1b && cp -r "$R/burnscar" argos_app/burnscar_l1b
echo "app copied to argos_app/burnscar_l1b (argos_app/burnscar, used by L1C-flatsat, is left as it is)"
mkdir -p results/l1b_1_2_3/shim && cp "$R/ov_shim_sitecustomize.py" results/l1b_1_2_3/shim/sitecustomize.py
export PYTHONPATH="$PWD/results/l1b_1_2_3/shim${PYTHONPATH:+:$PYTHONPATH}"   # openvino.runtime on newer OpenVINO too
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
for mode in reg noreg; do
    extra=""; [ "$mode" = noreg ] && extra="--no-register"
    rm -rf "results/l1b_1_2_3/$mode"
    echo "== $mode"
    $TIME python3 argos_app/burnscar_l1b/app/burnscar_app.py --run_id l1b123 --device 0 --model "$MODEL" \
        --img-dir "$IMG" --output-dir "results/l1b_1_2_3/$mode" $extra 2> "results/l1b_1_2_3/$mode.time" \
        | tee "results/l1b_1_2_3/$mode.log"
    grep -E "Maximum resident|Elapsed" "results/l1b_1_2_3/$mode.time" || tail -3 "results/l1b_1_2_3/$mode.time"
done
python3 "$R/compare_runs.py" results/l1b_1_2_3/reg results/l1b_1_2_3/noreg | tee results/l1b_1_2_3/compare.txt
(cd argos_app/burnscar_l1b && zip -qr /tmp/l1b_app_size.zip . && ls -l /tmp/l1b_app_size.zip | awk '{printf "app folder zipped: %.1f KB (limit 100 KB)\n", $5/1024}')
python3 - <<'PY'
import glob, json, zipfile
for z in sorted(glob.glob("results/l1b_1_2_3/reg/*_burnscar.zip")):
    s = json.loads(next(zipfile.ZipFile(z).read(n) for n in zipfile.ZipFile(z).namelist() if n.endswith("_summary.json")))
    print(f"version {s['version']}")
    for i in s["images"]:
        c = i.get("spectral_check", {})
        print(f"  {i['product'][:40]:40s} {i['image']:10s} spectral check {c.get('result')} {c.get('ratios', '')} "
              f"veg px {c.get('vegetation_px')} maps_valid {i.get('maps_valid')}")
PY
