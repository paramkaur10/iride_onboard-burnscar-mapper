#!/usr/bin/env bash
# Revision batch for v15, unattended. From the repository root, in the paper_fill environment, inside tmux, with
# rev15_tools.zip unzipped there (it adds files to e14_tools/):
#     tmux new -s rev15
#     source .venv/bin/activate
#     bash e14_tools/run_rev15.sh
# Waits for the combined stress test if it is still running, then:
#   1. detection by rule, dNBR thresholds, bootstrap over scenes (minutes)
#   2. NIR/red tolerance at 1-4 % and placement by chip matching against Sentinel-2 (~40-60 min, internet)
#   3. packs rev15_results.zip in the repository root (with the combined stress test): download it from Jupyter.
set -u
T=e14_tools
LOG=results/run_rev15.log
mkdir -p results/rev15
exec > >(tee -a "$LOG") 2>&1
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "start in $(pwd)"
for f in "$T/rev15_detect.py" "$T/rev15_l1b.py" "$T/e1_fresh_l1b.py" l1b_l1c_test.py paper_fill/s2.py \
         results/paper_fill_fresh/effis/fires.csv; do
    [ -e "$f" ] || { echo "missing $f: run from the repository root, with rev15_tools.zip unzipped there"; exit 1; }
done

while pgrep -f combined_stress.py > /dev/null; do
    stamp "the combined stress test is still running: waiting 5 min"
    sleep 300
done

stamp "1/3 detection by rule, dNBR thresholds, bootstrap"
python "$T/rev15_detect.py" || echo "rev15_detect failed (the rest goes on)"

stamp "2/3 NIR/red tolerance and placement by chip matching"
python "$T/rev15_l1b.py" > results/rev15/l1b.log 2>&1
echo "exit $?"; grep -E "placement:|done in" results/rev15/l1b.log; sed -n '/NIR\/red tolerance/,$p' results/rev15/l1b.log

stamp "3/3 packing rev15_results.zip"
[ -e results/l1b_combined/combined_summary.csv ] || python "$T/combined_stress.py" --summary-only > /dev/null 2>&1
rm -f rev15_results.zip
zip -qr rev15_results.zip "$LOG" results/rev15/l1b.log results/rev15/detect/*.csv \
    results/rev15/l1b/stress.csv results/rev15/l1b/chip_placement.csv results/rev15/l1b/nir_red_summary.csv \
    results/l1b_combined.log results/l1b_combined/stress.csv results/l1b_combined/combined_summary.csv \
    results/l1b_combined/combined_variants.csv 2>/dev/null
ls -lh rev15_results.zip
stamp "done: download rev15_results.zip from the repository root in Jupyter and send it"
