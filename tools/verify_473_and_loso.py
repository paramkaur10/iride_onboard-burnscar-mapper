import glob, json
from pathlib import Path

print("=" * 78)
print("1. CHECKING SAVED METRICS IN models/onboard_tier2/grsl_comm_hn_v3 & results/")
print("=" * 78)
for p in sorted(Path("models/onboard_tier2/grsl_comm_hn_v3").rglob("*")):
    if p.is_file() and p.suffix in {".json", ".txt", ".csv"}:
        print(f"  {p}: {p.read_text(errors='replace').strip()[:400]}")

for p in sorted(Path("results").rglob("*")):
    if p.is_file() and p.suffix in {".json", ".csv", ".txt", ".log"} and any(
        k in str(p).lower() for k in ["comm_hn", "grsl", "473", "loso", "v3_vs"]
    ):
        print(f"\n--- {p} ({p.stat().st_size:,} B) ---")
        txt = p.read_text(errors="replace")
        print(txt[:3000] + ("\n... [truncated]" if len(txt) > 3000 else ""))

print("\n" + "=" * 78)
print("2. TAIL OF tools/train_eval_grsl_comm_hn_v3.py (LINES 290-490)")
print("=" * 78)
lines = Path("tools/train_eval_grsl_comm_hn_v3.py").read_text().splitlines()
for idx in range(289, len(lines)):
    print(f"L{idx+1:03d}: {lines[idx]}")

print("\n" + "=" * 78)
print("3. LOCATE export_myriad_ir & ANY GRSL MANUSCRIPT FILES")
print("=" * 78)
for py in sorted(glob.glob("tools/*.py")):
    t = Path(py).read_text(errors="replace")
    if "def export_myriad_ir" in t:
        print(f"Found export_myriad_ir in {py}")
for ext in ("*.tex", "*.pdf", "*.zip", "*.md"):
    for f in sorted(glob.glob(ext)):
        if any(k in f.lower() for k in ["grsl", "paper", "overleaf", "manuscript", "coldstart"]):
            print(f"  top-level: {f} ({Path(f).stat().st_size:,} B)")
