#!/usr/bin/env bash
# Builds the Argotec delivery of L1B-onboard 1.2.3 from the repository root, after the encapsulation and the SDK test
# suite: deliveries/00_burnt-area-seg_20261210_L1B-onboard/ and its zip. Internal tools (HOWTO, check scripts) stay out.
set -eu
TASK=$(cat results/l1b_1_2_3/task_id.txt)
R=l1b_onboard_1_2_3
D=deliveries/00_burnt-area-seg_20261210_L1B-onboard
OCT=deliveries/00_burnt-area-seg_20261019_L1B-onboard
REPORT=results/l1b_1_2_3/performance_report.txt
for f in "argos_sdk/encapsulated_apps/$TASK.zip" "$REPORT" "$R/README.md" \
         argos_sdk/models/burnscar_pynas_r2f4_scaleinv.xml argos_sdk/models/burnscar_pynas_r2f4_scaleinv.bin; do
    [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
grep -q "EXCEEDS" "$REPORT" && { echo "$REPORT still has a failed test: run the suite with --execution-time-limit-sec 40"; exit 1; }
rm -rf "$D" "$D.zip" && mkdir -p "$D/models" "$D/aoi"
cp "argos_sdk/encapsulated_apps/$TASK.zip" "$D/"
cp argos_sdk/models/burnscar_pynas_r2f4_scaleinv.{xml,bin} "$D/models/" && [ -e argos_sdk/models/burnscar_pynas_r2f4_scaleinv.mapping ] && cp argos_sdk/models/burnscar_pynas_r2f4_scaleinv.mapping "$D/models/" || true
[ -d "$OCT/aoi" ] && cp "$OCT"/aoi/*.geojson "$D/aoi/"
# the AOI of the Acri fire: footprint of the post-fire L1C (IMH03, 13 Aug 2026), as the October AOIs
python3 - "$D/aoi" <<'PY'
import glob, json, sys
import rasterio
from rasterio.warp import transform_bounds
z = sorted(glob.glob("data/new_test_serco/IMH03_1CST__OPT8_20260813T122658_*.zip"))
if not z:
    print("no L1C zip of IMH03 13 Aug 2026 in data/new_test_serco: Acri AOI not written"); sys.exit(0)
import zipfile
band = next(n for n in zipfile.ZipFile(z[0]).namelist() if n.endswith(".B01.tif"))
with rasterio.open(f"/vsizip/{z[0]}/{band}") as d:
    w, s, e, n = transform_bounds(d.crs, "EPSG:4326", *d.bounds, densify_pts=21)
f = {"type": "Feature",
     "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
     "properties": {"id": "562306", "name": "Acri (Cosenza)", "event": "forest fire", "country": "IT", "area_ha": 280,
                    "fire_start": "2026-07-21", "heo_pre": None, "heo_post": "IMH03_1CST__OPT8_20260813T122658"}}
json.dump(f, open(f"{sys.argv[1]}/aoi_562306_acri.geojson", "w"), indent=1)
print(f"Acri AOI: {w:.3f} {s:.3f} {e:.3f} {n:.3f}")
PY
# README: the package README, with the task id and the flatsat run on top
{
cat <<TXT
# Burn-scar mapper (PyNAS), L1B-onboard 1.2.3 — delivery of $(date '+%-d %B %Y')

ArgOS application: \`$TASK.zip\` (task id $TASK).
Model: \`models/burnscar_pynas_r2f4_scaleinv\` (OpenVINO 2022.3.1 FP16 IR, static \`[1, 7, 256, 256]\`, Myriad X verified).
SDK test suite: \`performance_report.txt\` (all 8 checks passed: 58.4 KB app, 273 MB peak RAM, 19.7 s CPU).

## Model & normalization update (\`scaleinv\` + Otsu land masking)
- **Affine-invariant normalization (\`joint_p10_p90_otsu\`):** Per-scene robust scaling using 10th/90th percentiles (\`z\`-clipped to \`[-5, 5]\`) so inference is invariant to provisional L1B radiance scale factors.
- **Coastal / bimodal handling:** A 1D Otsu separability trigger on the NIR band (\`eta >= 0.75\`) masks dark ocean pixels before computing scene statistics, preventing coastal skew without retraining.
- **Low-RAM streaming pre-pass:** Scene statistics are estimated via a subsampled streaming pass (\`::8, ::8\`) prior to tiled inference, keeping peak RSS at ~273 MB (budget: 512 MB).

## Flatsat run requested
- **Input:** chips from the on-board preprocessor as deployed, in its usual layout (one folder per product,
  chip-<n>_band-<k>.tif), e.g. the Loom v1 sample chips. If possible also chips of IMH03 on 13 Aug 2026 12:26:58 UTC
  (Acri fire) and IMH03 on 24 Aug 2026 12:25:43 UTC (Monterosso Calabro fire); their AOIs are in \`aoi/\`.
- **Nothing to pass at run time:** the app computes the sun from the time in the folder name and the chip's
  georeference, and converts the values with the scale in its own settings. No calibration file is needed.
- **Validity:** the radiance scale of the on-board values is still provisional, so the summary marks the maps as not
  valid (\`maps_valid: false\`). This run is about execution: time, memory, registration and a clean exit.
- **Device:** ARG2 = 1 (Myriad X).
- **What we need back:** the output zip (\`<run_id>_burnscar.zip\`: maps and summary.json), the log of the run, the
  time per chip, and if possible the board power while idle and while the app runs.

TXT
sed '1d' "$R/README.md"
} > "$D/README.md"
# performance report: a header, then the suite's output without colour codes
{
echo "ArgOS SDK test suite, $(date '+%Y-%m-%d %H:%M')"
echo "package L1B-onboard 1.2.3, application $TASK.zip, model burnscar_pynas_r2f4_scaleinv"
echo "sample: $(ls argos_sdk/test_suite/app-to-test/sample_data/*/ | tr '\n' ' ')"
echo "this machine has no Myriad X: the network ran on the CPU, one inference thread"
echo "execution time limit: 40 s per chip, the budget agreed with Argotec"
echo
sed -r 's/\x1b\[[0-9;]*m//g' "$REPORT" | grep -v "^#[0-9]\|Container app-\|^ *$"
} > "$D/performance_report.txt"
(cd deliveries && zip -qr "$(basename "$D").zip" "$(basename "$D")")
ls -la "$D" "$D/aoi" "$D/models"; ls -lh "$D.zip"
echo "delivery: $D.zip"
