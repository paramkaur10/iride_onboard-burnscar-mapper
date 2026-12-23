#!/usr/bin/env bash
# Encapsulates L1B-onboard 1.2.3 with Argotec's SDK and runs its test suite with the 40 s budget. From the repository
# root, after run_l1b_1_2_3.sh (which copies the app to argos_app/burnscar_l1b). The test-suite folder
# argos_sdk/test_suite/app-to-test/ keeps its models/ and sample_data/ from 1.2.2; only app.zip is replaced.
set -eu
OUT=results/l1b_1_2_3
mkdir -p "$OUT"
[ -d argos_app/burnscar_l1b ] || { echo "run l1b_onboard_1_2_3/run_l1b_1_2_3.sh first"; exit 1; }
grep -q 'VERSION = "1.2.3"' argos_app/burnscar_l1b/app/burnscar_app.py || { echo "argos_app/burnscar_l1b is not 1.2.3"; exit 1; }
find argos_app/burnscar_l1b -name __pycache__ -prune -exec rm -rf {} +
rm -f argos_app/burnscar_l1b/app/calibration.json            # no ground calibration inside the app
T=argos_sdk/test_suite/app-to-test
ls "$T/models/" "$T/sample_data/" >/dev/null || { echo "$T needs models/ and sample_data/ (as for 1.2.2)"; exit 1; }
touch "$OUT/.stamp"
(cd argos_sdk && python application_encapsulator.py --app_folder_path ../argos_app/burnscar_l1b) 2>&1 | tee "$OUT/encapsulate.log"
NEW=$(find argos_sdk/encapsulated_apps -name '*.zip' -newer "$OUT/.stamp" | head -1)
[ -n "$NEW" ] || { echo "no new encapsulated app: see $OUT/encapsulate.log"; exit 1; }
TASK=$(basename "$NEW" .zip); echo "$TASK" > "$OUT/task_id.txt"
echo "task id $TASK ($(du -k "$NEW" | cut -f1) KB)"
cp "$NEW" "$T/app.zip"
(cd argos_sdk/test_suite/src && python3 main.py --zip-path ../app-to-test/app.zip --execution-time-limit-sec 40) 2>&1 \
    | tee "$OUT/performance_report.txt"
grep -q "EXCEEDS" "$OUT/performance_report.txt" && echo "A TEST FAILED: see $OUT/performance_report.txt" || echo "suite done: $OUT/performance_report.txt"
