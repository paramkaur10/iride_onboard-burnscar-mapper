"""Read-only Argotec SDK Docker + MyriadX parity & v1.4.0 requirement check."""
import glob, json, subprocess, zipfile
from pathlib import Path

ROOT = Path.cwd()
V3_DIR = ROOT / "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3"
HN_DIR = ROOT / "models/onboard_tier2/grsl_comm_hn_v3/comm_hn_v3_drop_IMH01"

print("=" * 78)
print("1. MYRIAD CHECK & ARTIFACT PARITY (v3 vs comm_hn_v3_drop_IMH01)")
print("=" * 78)
for name, d in [("v3", V3_DIR), ("comm_hn_v3_drop_IMH01", HN_DIR)]:
    mc = d / "myriad_check.json"
    blobs = sorted(d.glob("*.blob"))
    print(f"\n[{name}] blob={[f'{b.name} ({b.stat().st_size:,} B)' for b in blobs]}")
    print(mc.read_text().strip() if mc.exists() else "  (no myriad_check.json)")

print("\n" + "=" * 78)
print("2. PRODUCTION SUMMARY COMPARISON (FROM results/argotec_preflight_check/)")
print("=" * 78)
for suite in ["SERCO_L1B", "LOOM_V1"]:
    z3 = sorted(glob.glob(f"results/argotec_preflight_check/{suite}_v3/**/*.zip", recursive=True))
    zh = sorted(glob.glob(f"results/argotec_preflight_check/{suite}_hn/**/*.zip", recursive=True))
    if not (z3 and zh):
        continue
    def load_sum(zp):
        with zipfile.ZipFile(zp) as zf:
            sf = next(n for n in zf.namelist() if n.endswith("summary.json"))
            return json.loads(zf.read(sf))
    s3, sh_ = load_sum(z3[0]), load_sum(zh[0])
    print(f"\n>>> {suite}")
    print(f"  {'Image':42s} | {'v3 (fresh/old/cld/valid)':30s} | {'comm_hn (fresh/old/cld/valid)':30s}")
    print("  " + "-" * 108)
    for r3, rh in zip(s3["images"], sh_["images"]):
        def fmt(r):
            tot = r["pixels_with_data"] or 1
            f_ = 100.0 * r["fresh_px"] / tot
            o_ = 100.0 * r["old_px"] / tot
            c_ = 100.0 * r["cloud_px"] / tot
            mv = "OK" if r.get("maps_valid") else "INV"
            return f"{f_:5.2f}/{o_:4.2f}/{c_:5.2f}% [{mv}]"
        print(f"  {r3['image'][:42]:42s} | {fmt(r3):30s} | {fmt(rh):30s}")

print("\n" + "=" * 78)
print("3. EXISTING v1.4.0 DELIVERY BUILDER (scripts/build_delivery_v140.py)")
print("=" * 78)
print(Path("scripts/build_delivery_v140.py").read_text())

print("\n" + "=" * 78)
print("4. ARGOTEC FLIGHT DOCKER SMOKE TEST (base_img_large:test_3, --network none)")
print("=" * 78)
usb = subprocess.run("lsusb 2>/dev/null | grep -iE '03e7|movidius|myriad|intel' || echo 'No MyriadX USB VPU attached'", shell=True, capture_output=True, text=True)
print("Host USB VPU:", usb.stdout.strip())

out_dock = ROOT / "results/argotec_preflight_check/docker_smoke_hn"
subprocess.run(["rm", "-rf", str(out_dock)], check=False)
out_dock.mkdir(parents=True, exist_ok=True)

# Pick one single Loom chip folder or copy IMH06 chip-0 into a clean temp dir for fast container test
tmp_chip = ROOT / "results/argotec_preflight_check/single_chip_imh06"
subprocess.run(["rm", "-rf", str(tmp_chip)], check=False)
tmp_chip.mkdir(parents=True, exist_ok=True)
for src in sorted(glob.glob("data/loom_v1/*IMH06*")):
    dst = tmp_chip / Path(src).name
    if Path(src).is_dir():
        subprocess.run(["cp", "-r", src, str(dst)], check=True)
    else:
        subprocess.run(["cp", src, str(dst)], check=True)

# Run inside base_img_large:test_3 using exact docker-compose layout (/app, /models, /data, /output)
inner_cmd = (
    "set -e; "
    "echo '[Docker] Python:' $(python3 --version); "
    "echo '[Docker] OpenVINO compile_tool:' $(which compile_tool 2>/dev/null || find /opt -name compile_tool 2>/dev/null | head -n 1); "
    "python3 -c \"from openvino.inference_engine import IECore; ie=IECore(); print('[Docker] IE devices:', ie.available_devices); net=ie.read_network('/models/comm_hn_v3_drop_IMH01.xml'); print('[Docker] Loaded IR inputs:', {k:v.shape for k,v in net.input_info.items()}, 'outputs:', {k:v.shape for k,v in net.outputs.items()})\"; "
    "python3 /app/burnscar_app.py --run_id sdktest1 --device 0 --model /models/comm_hn_v3_drop_IMH01.xml --img-dir /data --output-dir /output; "
    "ls -lh /output"
)
docker_cmd = [
    "docker", "run", "--rm", "--network", "none",
    "-v", f"{ROOT}/argos_app/burnscar_l1b/app:/app:ro",
    "-v", f"{HN_DIR}:/models:ro",
    "-v", f"{tmp_chip}:/data:ro",
    "-v", f"{out_dock}:/output:rw",
    "-w", "/app",
    "base_img_large:test_3",
    "bash", "-lc", inner_cmd,
]
r = subprocess.run(docker_cmd, capture_output=True, text=True)
print("Docker exit code:", r.returncode)
print(r.stdout)
if r.stderr.strip():
    print("STDERR:\n" + r.stderr[-1500:])
