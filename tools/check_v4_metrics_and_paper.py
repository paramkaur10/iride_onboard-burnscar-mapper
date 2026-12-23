import glob, json, zipfile
from pathlib import Path

print("=" * 78)
print("1. RESULTS FILES FOR grsl_comm_hn_v3 / 473-WINDOW VAL")
print("=" * 78)
for p in sorted(glob.glob("results/**/*", recursive=True)):
    pp = Path(p)
    if pp.is_file() and any(k in p.lower() for k in ["comm_hn", "473", "val", "loso", "v3"]):
        if pp.suffix in {".json", ".csv", ".txt", ".md"}:
            print(f"  {pp}  ({pp.stat().st_size:,} B)")

for jf in sorted(glob.glob("results/**/*comm_hn*/*.json", recursive=True) + glob.glob("results/*comm_hn*.json")):
    print(f"\n--- {jf} ---")
    txt = Path(jf).read_text(errors="replace")
    print(txt[:4000] + ("\n... [truncated]" if len(txt) > 4000 else ""))

print("\n" + "=" * 78)
print("2. EXPORT & VALIDATION LOGIC IN tools/train_eval_grsl_comm_hn_v3.py")
print("=" * 78)
src = Path("tools/train_eval_grsl_comm_hn_v3.py").read_text()
for i, ln in enumerate(src.splitlines(), 1):
    if any(k in ln.lower() for k in ["def ", "473", "val_", "fresh", "export", "mo ", "ovc", "read_model", "serialize", "drop_", "all_"]):
        print(f"L{i:03d}: {ln}")

print("\n" + "=" * 78)
print("3. OVERLEAF ZIP MANUSCRIPT CHECK (grsl_coldstart_onboard_ai_v2_overleaf.zip)")
print("=" * 78)
zps = sorted(glob.glob("*overleaf*.zip"))
print("Overleaf zips:", zps)
if zps:
    with zipfile.ZipFile(zps[-1]) as zf:
        print("Files in zip:", zf.namelist())
        for name in zf.namelist():
            if name.endswith(".tex"):
                lines = zf.read(name).decode(errors="replace").splitlines()
                print(f"\n--- {name} (lines mentioning hard-neg / LOSO / 76 / 81 / 87 / 473) ---")
                for idx, ln in enumerate(lines, 1):
                    if any(k in ln.lower() for k in ["hard-neg", "hard neg", "loso", "leave-one", "473", "76", "81", "87", "comm", "unseen"]):
                        print(f"  L{idx:03d}: {ln}")
