"""Read-only check of:
  1. Existing 473-window validation & LOSO result JSONs/CSVs for v3 vs comm_hn_v3_*
  2. How burnscar_pynas_r2f4_scaleinv_v3 was exported to OpenVINO IR (.xml/.bin/.mapping)
  3. Current GRSL manuscript wording around commissioning hard negatives / LOSO / IMH
"""
import glob, json
from pathlib import Path

print("=" * 78)
print("1. EXISTING EVALUATION ARTIFACTS (473-WINDOW VAL & LOSO)")
print("=" * 78)
for pat in ["*comm_hn*", "*473*", "*loso*", "*scaleinv_v3*", "*grsl*"]:
    for m in sorted(set(glob.glob(f"results/**/{pat}", recursive=True) + glob.glob(f"models/**/{pat}", recursive=True))):
        p = Path(m)
        if p.is_file() and p.suffix in {".json", ".csv", ".txt", ".md"}:
            print(f"  {p}  ({p.stat().st_size:,} B)")

for jf in sorted(glob.glob("results/**/*comm_hn*.json", recursive=True))[:10]:
    print(f"\n--- {jf} ---")
    txt = Path(jf).read_text(errors="replace")
    print(txt[:3500] + ("\n... [truncated]" if len(txt) > 3500 else ""))

print("\n" + "=" * 78)
print("2. MODEL EXPORT / OPENVINO IR SCRIPTS")
print("=" * 78)
for s in sorted(set(glob.glob("tools/*.py") + glob.glob("scripts/*.py"))):
    txt = Path(s).read_text(errors="replace")
    if "mo" in txt or "read_model" in txt or "serialize" in txt or "scaleinv_v3" in txt:
        print(f"  {s}  ({Path(s).stat().st_size:,} B)")

print("\n" + "=" * 78)
print("3. GRSL MANUSCRIPT FILES & HARD-NEGATIVE / LOSO WORDING")
print("=" * 78)
tex_files = sorted(glob.glob("**/*.tex", recursive=True))
print("TeX files:", tex_files)
for tf in tex_files:
    lines = Path(tf).read_text(errors="replace").splitlines()
    hits = [f"L{i+1}: {ln}" for i, ln in enumerate(lines) if any(k in ln.lower() for k in ["comm", "hard", "loso", "leave-one", "473", "76", "81", "87", "imh", "unseen"])]
    if hits:
        print(f"\n--- {tf} ({len(hits)} matching lines) ---")
        print("\n".join(hits[:60]))
