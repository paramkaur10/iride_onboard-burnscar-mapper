"""Step 1 + Step 3 Preflight Audit for Argotec Delivery Upgrade:
  1. Inspect argos_app/ packaging, Dockerfiles, compile_tool / .blob scripts,
     model_input.json, and installed Docker images (read-only).
  2. Run burnscar_app.py with PRODUCTION defaults (no --min-burn-px 0 or
     --max-output-mb override) for v3 vs comm_hn_v3_drop_IMH01 on Serco + Loom v1.
"""
import glob, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path.cwd()
APP = "argos_app/burnscar_l1b/app/burnscar_app.py"
SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
OUT_ROOT = Path("results/argotec_preflight_check")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

def sh(cmd: str) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + ("\n" + r.stderr if r.stderr.strip() else "")).strip()

print("=" * 78)
print("1. ARGOTEC REPO & PACKAGING AUDIT")
print("=" * 78)
print("\n--- Files under argos_app/ ---")
for p in sorted(Path("argos_app").rglob("*")):
    if p.is_file() and "__pycache__" not in str(p):
        print(f"  {p}  ({p.stat().st_size:,} B)")

print("\n--- Top-level & tools/ build/docker/blob/argotec scripts ---")
for pat in ["*docker*", "*Docker*", "*blob*", "*argotec*", "*argos*", "*deliver*", "*package*", "Makefile"]:
    for m in sorted(set(glob.glob(pat) + glob.glob(f"tools/{pat}") + glob.glob(f"scripts/{pat}"))):
        if Path(m).is_file():
            print(f"  {m}  ({Path(m).stat().st_size:,} B)")

print("\n--- model_input.json ---")
print(Path(SETTINGS).read_text())

for p in sorted(Path("argos_app").rglob("*")):
    if p.is_file() and (
        p.name.lower().startswith("dockerfile")
        or p.suffix in {".sh", ".yml", ".yaml", ".toml"}
        or "manifest" in p.name.lower()
        or "readme" in p.name.lower()
    ):
        print(f"\n--- {p} ---")
        txt = p.read_text(errors="replace")
        print(txt[:4000] + ("\n... [truncated]" if len(txt) > 4000 else ""))

print("\n--- burnscar_app.py --help ---")
print(sh(f"PYTHONPATH={ROOT}/tools/ovshim:$PYTHONPATH {sys.executable} {APP} --help"))

print("\n--- OpenVINO / compile_tool / Docker images on host ---")
print("compile_tool:", sh("which compile_tool || find /opt /usr -maxdepth 5 -name compile_tool 2>/dev/null | head -n 10"))
print("docker images:\n" + sh("docker images --format 'table {{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.Size}}' 2>&1 | head -n 30"))

print("\n--- Model artifact check (v3 vs comm_hn_v3_drop_IMH01) ---")
v3_candidates = sorted(glob.glob("models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/*.xml")) + \
                sorted(glob.glob("argos_app/**/*.xml", recursive=True))
hn_xml = "models/onboard_tier2/grsl_comm_hn_v3/comm_hn_v3_drop_IMH01/comm_hn_v3_drop_IMH01.xml"
print("v3 XML candidates:", v3_candidates)
print("v3 .blob candidates:", sorted(glob.glob("models/**/*.blob", recursive=True) + glob.glob("argos_app/**/*.blob", recursive=True)))
print("comm_hn_v3_drop_IMH01 files:", [f"{p.name} ({p.stat().st_size:,} B)" for p in sorted(Path(hn_xml).parent.glob("*"))])

v3_xml = v3_candidates[0]
for tag, xp in [("v3", v3_xml), ("comm_hn_v3_drop_IMH01", hn_xml)]:
    head = "\n".join(Path(xp).read_text().splitlines()[:12])
    print(f"\n[{tag}] XML header ({xp}):\n{head}")

print("\n" + "=" * 78)
print("2. PRODUCTION-THRESHOLD CHECK (DEFAULT --min-burn-px & --max-output-mb)")
print("=" * 78)

def run_prod(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool):
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, APP,
        "--run_id", run_id,
        "--device", "0",
        "--cpu-threads", "8",
        "--model", model_xml,
        "--img-dir", img_dir,
        "--output-dir", str(out_dir),
        "--settings", SETTINGS,
    ]
    if no_register:
        cmd.append("--no-register")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"FAILED {run_id}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        return None
    zpaths = sorted(glob.glob(str(out_dir / "**/*.zip"), recursive=True))
    zip_mb = Path(zpaths[0]).stat().st_size / (1024 * 1024) if zpaths else 0.0
    summary = {}
    if zpaths:
        with zipfile.ZipFile(zpaths[0]) as zf:
            sfile = next((n for n in zf.namelist() if n.endswith("summary.json")), None)
            if sfile:
                summary = json.loads(zf.read(sfile))
    return dict(dt=dt, zip_mb=zip_mb, n_zips=len(zpaths), summary=summary)

for suite, img_dir, no_reg in [
    ("SERCO_L1B", "results/serco_130_vs_140/chips", True),
    ("LOOM_V1",   "data/loom_v1", False),
]:
    print(f"\n>>> Suite: {suite} ({img_dir}, no_register={no_reg})", flush=True)
    r_v3 = run_prod(v3_xml, img_dir, OUT_ROOT / f"{suite}_v3", f"p3{suite[:2]}", no_reg)
    r_hn = run_prod(hn_xml, img_dir, OUT_ROOT / f"{suite}_hn", f"ph{suite[:2]}", no_reg)
    if not r_v3 or not r_hn:
        continue
    print(f"  Total time: v3={r_v3['dt']:.1f}s | comm_hn={r_hn['dt']:.1f}s")
    print(f"  Output ZIP: v3={r_v3['zip_mb']:.2f} MB ({r_v3['n_zips']} zip) | comm_hn={r_hn['zip_mb']:.2f} MB ({r_hn['n_zips']} zip)")
    m3 = {rec.get("id", rec.get("image", str(i))): rec for i, rec in enumerate(r_v3["summary"].get("images", []))}
    mh = {rec.get("id", rec.get("image", str(i))): rec for i, rec in enumerate(r_hn["summary"].get("images", []))}
    print(f"  {'Image/Chip':44s} | {'v3 summary':34s} | {'comm_hn summary':34s}")
    print("  " + "-" * 118)
    for k in sorted(set(m3) | set(mh)):
        def fmt(rec):
            if not rec:
                return "MISSING"
            bpx = rec.get("burn_px", rec.get("burn_pixels", rec.get("burned_px", "?")))
            bpct = rec.get("burn_pct", rec.get("burn_percent", ""))
            has_map = "MAP" if rec.get("map") else "SKIP"
            extra = f" ({bpct}%)" if bpct != "" else ""
            return f"{has_map} burn={bpx}{extra}"
        print(f"  {str(k)[:44]:44s} | {fmt(m3.get(k)):34s} | {fmt(mh.get(k)):34s}")
    # Also print one raw record schema so we see every summary key
    sample_rec = next(iter(mh.values()), {})
    print("  [sample summary record keys]:", list(sample_rec.keys()))
