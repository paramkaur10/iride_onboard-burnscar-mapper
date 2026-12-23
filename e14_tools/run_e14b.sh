#!/usr/bin/env bash
# E3b (dark-matched null test), the stress curves and the band-offset diagnostic of the Loom chips, unattended.
# From the repository root, in the paper_fill environment, inside tmux, after unzipping e14b_tools.zip there
# (it updates e14_tools/):
#     tmux new -s e14b
#     source .venv/bin/activate
#     bash e14_tools/run_e14b.sh
# About 1.5-2 h: the stress curves (CPU) and E3b (Sentinel-2 over the internet) run side by side.
# At the end e14b_results.zip is in the repository root: download it from Jupyter.
set -u
T=e14_tools
OUT=results/paper_fill_fresh
LOG=results/run_e14b.log
mkdir -p results
exec > >(tee -a "$LOG") 2>&1
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "start in $(pwd), python $(command -v python)"
for f in "$T/extra.py" "$T/patch_extra.py" "$T/curves_stress.py" "$T/e1_fresh_l1b.py" "$T/diag_offsets.py" \
         paper_fill/run.py l1b_l1c_test.py "$OUT/effis/outside_screened.csv"; do
    [ -e "$f" ] || { echo "missing $f: run from the repository root, with e14b_tools.zip unzipped there"; exit 1; }
done

stamp "0/3 patch: extra.py with the stage nullrate_dark"
python "$T/patch_extra.py" || { echo "the patch failed: nothing else was run"; exit 1; }

stamp "1/3 band offsets of the Loom chips, window by window (minutes)"
if [ -e argos_app/burnscar_l1b/app/burnscar_app.py ] && [ -d results/loom_v1/unpacked ]; then
    python "$T/diag_offsets.py" || echo "diag_offsets failed (the rest goes on)"
else
    echo "no argos_app/burnscar_l1b or results/loom_v1/unpacked: skipped"
fi

stamp "2/3 stress curves (CPU, ~1-1.5 h) and E3b (internet, ~1-2 h), side by side"
python "$T/curves_stress.py" --out results/l1b_curves > results/l1b_curves.log 2>&1 &
P1=$!
PAPER_FILL_BURN=1 python paper_fill/run.py --out "$OUT" --stages nullrate_dark > results/nullrate_dark.log 2>&1 &
P2=$!
wait $P1; echo "stress curves finished (exit $?)"; tail -5 results/l1b_curves.log
wait $P2; echo "E3b finished (exit $?)"; tail -60 results/nullrate_dark.log

stamp "3/3 packing e14b_results.zip"
rm -f e14b_results.zip
zip -qr e14b_results.zip "$LOG" results/l1b_curves.log results/nullrate_dark.log \
    results/l1b_curves/stress.csv results/l1b_curves/summary.csv \
    "$OUT"/nullrate_dark/*.csv "$OUT/numbers.json" \
    results/l1b_1_2_0/diag_offsets.csv results/l1b_1_2_0/diag_offsets_windows.csv 2>/dev/null
ls -lh e14b_results.zip 2>/dev/null
stamp "done: download e14b_results.zip from the repository root in Jupyter and send it"
