#!/usr/bin/env bash
# Builds the Argotec delivery of L1B-onboard 1.2.2 from the repository root, after the encapsulation and the SDK test
# suite: deliveries/00_burnt-area-seg_20261210_L1B-onboard/ and its zip. Internal tools (HOWTO, check scripts) stay out.
set -eu
TASK=144167cd745ffd304c63cd70d2
R=l1b_onboard_1_2_2
D=deliveries/00_burnt-area-seg_20261210_L1B-onboard
OCT=deliveries/00_burnt-area-seg_20261019_L1B-onboard
REPORT=results/l1b_1_2_2/performance_report.txt
for f in "argos_sdk/encapsulated_apps/$TASK.zip" "$REPORT" "$R/README.md" "$R/calibration_ground_l1b.json" \
         argos_sdk/models/burnscar_pynas_r2f4.xml argos_sdk/models/burnscar_pynas_r2f4.bin \
         argos_sdk/models/burnscar_pynas_r2f4.mapping; do
    [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
grep -q "EXCEEDS" "$REPORT" && { echo "$REPORT still has a failed test: run the suite with --execution-time-limit-sec 40"; exit 1; }
rm -rf "$D" "$D.zip" && mkdir -p "$D/models" "$D/aoi"
cp "argos_sdk/encapsulated_apps/$TASK.zip" "$D/"
cp argos_sdk/models/burnscar_pynas_r2f4.{xml,bin,mapping} "$D/models/"
cp "$R/calibration_ground_l1b.json" "$D/"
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
# Burn-scar mapper (PyNAS), L1B-onboard 1.2.2 — delivery of 10 December 2026

ArgOS application: \`$TASK.zip\` (task id $TASK). Model: \`models/burnscar_pynas_r2f4\` (unchanged since October).
SDK test suite: \`performance_report.txt\`.

## Flatsat run requested
- **Input:** the Loom v1 sample chips, as delivered (one folder per product, chip-<n>_band-<k>.tif). If possible also
  on-board-like L1B chips produced from IMH03 on 13 Aug 2026 12:26:58 UTC (Acri fire) and IMH03 on 24 Aug 2026
  12:25:43 UTC (Monterosso Calabro fire); their AOIs are in \`aoi/\`.
- **Calibration:** \`calibration_ground_l1b.json\` holds the radiometric coefficients of these two acquisitions (from
  their ground L1B). Put it next to the chips (in the product folder, or in the folder above the product folders);
  the app picks the entry by satellite and start time. Without it, or for other acquisitions, the app runs with
  provisional coefficients and marks its maps as not valid (\`maps_valid: false\` in the summary).
- **Device:** ARG2 = 1 (Myriad X).
- **What we need back:** the output zip (\`<run_id>_burnscar.zip\`: maps and summary.json), the log of the run, the time
  per chip, and if possible the board power while idle and while the app runs.

TXT
sed '1d' "$R/README.md"
} > "$D/README.md"
# performance report: a header, then the suite's output without colour codes
{
echo "ArgOS SDK test suite, $(date '+%Y-%m-%d %H:%M')"
echo "package L1B-onboard 1.2.2, application $TASK.zip, model burnscar_pynas_r2f4"
echo "sample: $(ls argos_sdk/test_suite/app-to-test/sample_data/*/ | tr '\n' ' ')"
echo "this machine has no Myriad X: the network ran on the CPU, one inference thread"
echo "execution time limit: 40 s per chip, the budget agreed with Argotec"
echo
sed -r 's/\x1b\[[0-9;]*m//g' "$REPORT" | grep -v "^#[0-9]\|Container app-\|^ *$"
} > "$D/performance_report.txt"
(cd deliveries && zip -qr "$(basename "$D").zip" "$(basename "$D")")
ls -la "$D" "$D/aoi" "$D/models"; ls -lh "$D.zip"
echo "delivery: $D.zip"
