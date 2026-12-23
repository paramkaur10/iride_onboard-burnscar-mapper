"""Once, from the repository root: copies extra.py into paper_fill/ and registers its stages (geoloc, upsample,
nullrate, nullrate_dark, e6sheet) in paper_fill/run.py; makes the l1b stage score with the burn class of PAPER_FILL_BURN (its round
trips used fresh + old burn through l1b_l1c_test). Running it twice changes nothing."""
import re
import shutil
from pathlib import Path

here = Path(__file__).resolve().parent
pf = Path("paper_fill")
assert (pf / "run.py").exists(), "run from the repository root (the folder with paper_fill/)"
shutil.copy2(here / "extra.py", pf / "extra.py")
print("paper_fill/extra.py copied")

run = pf / "run.py"
s = run.read_text()
if "extra" not in s:
    s, n1 = re.subn(r"(\n\s+import heldout,[^\n#]*?texout)(\s*#[^\n]*)?\n", r"\1, extra\2\n", s, count=1)
    s, n2 = re.subn(r"(for m in \(heldout,[^\n]*?texout)\):", r"\1, extra):", s, count=1)
    s, n3 = re.subn(r'"figures", "tables"\]', '"geoloc", "upsample", "nullrate", "e6sheet", "figures", "tables"]', s,
                    count=1)
    assert (n1, n2, n3) == (1, 1, 1), f"run.py is not as expected ({n1}, {n2}, {n3}): add extra to stages() by hand"
    run.write_text(s)
    print("paper_fill/run.py: stages geoloc, upsample, nullrate, e6sheet added")
else:
    print("paper_fill/run.py already has them")
s = run.read_text()
if '"nullrate_dark"' not in s:
    s, n = re.subn(r'"nullrate", ', '"nullrate", "nullrate_dark", ', s, count=1)
    assert n == 1, "run.py: add \"nullrate_dark\" after \"nullrate\" in ORDER by hand"
    run.write_text(s)
    print("paper_fill/run.py: stage nullrate_dark added")

l1b = pf / "l1b.py"
s = l1b.read_text()
if "T.BURN = tuple(BURN)" not in s:
    assert re.search(r"^from common import .*\bBURN\b", s, re.M), \
        "l1b.py does not import BURN: run v11_tools/fresh_burn_patch.py first"
    s, n = re.subn(r"(\n    import l1b_l1c_test as T\n)(    out = ctx\.d\(\"l1b\"\))",
                   r"\1    T.BURN = tuple(BURN)                      # the comparisons of l1b_l1c_test with this burn class\n\2",
                   s, count=1)
    assert n == 1, "l1b.py run() is not as expected: add  T.BURN = tuple(BURN)  after its import of l1b_l1c_test"
    l1b.write_text(s)
    print("paper_fill/l1b.py: round trips and shifts scored with PAPER_FILL_BURN")
else:
    print("paper_fill/l1b.py already patched")
