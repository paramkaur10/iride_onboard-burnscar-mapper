#!/usr/bin/env bash
# E1-E4 and E6 for the JAG revision, unattended, CPU only. Run from the repository root, in the paper_fill
# environment, inside tmux, with e14_tools.zip unzipped into e14_tools/:
#     tmux new -s e14
#     source .venv/bin/activate
#     bash e14_tools/run_e14.sh
# Order: the short stages first (E2 geoloc, E4 upsample, E6 sheets, E3 null rate; about 1-2 h, E3 needs the
# network), then E1 (the L1B test again, several hours), then the l1b, figures and tables stages on the E1 results.
# A step that fails is logged and the next one runs. Everything goes to results/run_e14.log; at the end
# ~/e14_results.zip holds what to send back.
set -u
T=e14_tools
OUT=results/paper_fill_fresh
DRAFT=~/jag_e14
LOG=results/run_e14.log
mkdir -p results
exec > >(tee -a "$LOG") 2>&1
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "start in $(pwd), python $(command -v python)"
for f in "$T/extra.py" "$T/patch_extra.py" "$T/e1_fresh_l1b.py" paper_fill/run.py paper_fill/l1b.py l1b_l1c_test.py; do
    [ -e "$f" ] || { echo "missing $f: run from the repository root, with e14_tools.zip unzipped into $T/"; exit 1; }
done
grep -q PAPER_FILL_BURN paper_fill/common.py || { echo "paper_fill/common.py has no PAPER_FILL_BURN: run v11_tools/fresh_burn_patch.py first"; exit 1; }
[ -e "$OUT/effis/outside_screened.csv" ] || echo "note: $OUT/effis/outside_screened.csv missing: nullrate will skip"

stamp "0/4 patch (once)"
python "$T/patch_extra.py" || { echo "the patch failed: nothing else was run"; exit 1; }

stamp "1/4 E2 geoloc, E4 upsample, E6 sheets, E3 null rate (about 1-2 h)"
PAPER_FILL_BURN=1 python paper_fill/run.py --out "$OUT" --stages geoloc,upsample,e6sheet,nullrate --draft "$DRAFT"

stamp "2/4 E1: the L1B test with fresh burn and the RPC placement (several hours)"
python "$T/e1_fresh_l1b.py" --out results/l1b_fresh

stamp "3/4 l1b, figures, tables on the E1 results"
if [ -e results/l1b_fresh/summary.csv ]; then
    rm -f "$OUT/l1b/roundtrip.csv" "$OUT/l1b/shifts.csv"       # redone with fresh burn in l1b_l1c_test too
    STRESS=results/l1b_fresh/stress.csv
    [ -e "$STRESS" ] || STRESS=results/paper_prep2/l1b_flown/stress.csv
    PAPER_FILL_BURN=1 python paper_fill/run.py --out "$OUT" --l1b-maps results/l1b_fresh --stress "$STRESS" \
        --stages l1b,figures,tables --draft "$DRAFT"
else
    echo "no results/l1b_fresh/summary.csv: E1 did not finish; tables written with the E2-E6 numbers only"
    PAPER_FILL_BURN=1 python paper_fill/run.py --out "$OUT" --stages figures,tables --draft "$DRAFT"
fi

stamp "4/4 packing ~/e14_results.zip"
rm -f ~/e14_results.zip
zip -qr ~/e14_results.zip "$DRAFT" "$LOG" "$OUT/numbers.json" \
    "$OUT"/geoloc/*.csv "$OUT"/geoloc/*.pdf \
    "$OUT"/upsample/*.csv "$OUT"/upsample/*.txt "$OUT"/upsample/*.pdf \
    "$OUT"/nullrate/*.csv "$OUT"/e6/*.pdf "$OUT"/e6/*.csv \
    "$OUT"/l1b/*.csv \
    results/l1b_fresh/summary.csv results/l1b_fresh/stress.csv results/l1b_fresh/placement_rpc.csv \
    results/l1b_fresh/coefficients.json results/l1b_fresh/*.png 2>/dev/null
ls -lh ~/e14_results.zip 2>/dev/null
stamp "done: copy ~/e14_results.zip to the laptop and send it"
