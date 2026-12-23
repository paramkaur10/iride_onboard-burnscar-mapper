"""Make the burn class of paper_fill selectable, to rerun the scene-level results with fresh-burn calls only.

Run once from the repository root:  python fresh_burn_patch.py
Then:  PAPER_FILL_BURN=1 python paper_fill/run.py --out results/paper_fill_fresh --stages ...
Without PAPER_FILL_BURN, paper_fill behaves exactly as before (fresh and old burn, classes 1 and 2).
"""
import re
from pathlib import Path

root = Path("paper_fill")
common, l1b = root / "common.py", root / "l1b.py"

s = common.read_text()
old = 'BURN = (1, 2)              # fresh and old burn: the burn class of the paper'
new = ('import os as _os\n'
       'BURN = tuple(int(c) for c in _os.environ.get("PAPER_FILL_BURN", "1,2").split(","))  '
       '# burn class: fresh and old (default), or PAPER_FILL_BURN=1 for fresh-burn calls only\n'
       'if BURN != (1, 2):\n'
       '    print(f"paper_fill: burn class = {BURN} (PAPER_FILL_BURN)", flush=True)')
if 'PAPER_FILL_BURN' not in s:
    assert s.count(old) == 1, "common.py: the BURN line is not as expected; edit it by hand"
    common.write_text(s.replace(old, new))
    print("common.py patched")
else:
    print("common.py already patched")

s = l1b.read_text()
if "np.isin(base, BURN)" not in s:
    assert s.count("np.isin(base, (1, 2))") == 1 and s.count("np.isin(m, (1, 2))") == 1, \
        "l1b.py: the burn tests are not as expected; edit them by hand"
    s = s.replace("np.isin(base, (1, 2))", "np.isin(base, BURN)").replace("np.isin(m, (1, 2))", "np.isin(m, BURN)")
    s, n = re.subn(r"^from common import (.*)$", lambda m: f"from common import BURN, {m.group(1)}", s, count=1, flags=re.M)
    assert n == 1, "l1b.py: no 'from common import' line found"
    l1b.write_text(s)
    print("l1b.py patched")
else:
    print("l1b.py already patched")
