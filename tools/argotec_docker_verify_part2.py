"""Finish Argotec flight-container verification & inspect v1.4.0 delivery structure."""
import glob, json, subprocess, zipfile
from pathlib import Path

ROOT = Path.cwd()
HN_DIR = ROOT / "models/onboard_tier2/grsl_comm_hn_v3/comm_hn_v3_drop_IMH01"
V140_DIR = ROOT / "deliveries/00_burnt-area-seg_20261213_L1B-onboard"

print("=" * 78)
print("1. EXISTING v1.4.0 DELIVERY CONTENTS & INNER ZIP AUDIT")
print("=" * 78)
if V140_DIR.exists():
    for p in sorted(V140_DIR.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(V140_DIR)}  ({p.stat().st_size:,} B)")
    for zp in sorted(V140_DIR.glob("*.zip")):
        print(f"\n--- Contents of inner zip {zp.name} ---")
        with zipfile.ZipFile(zp) as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                print(f"  {info.filename:45s} ({info.file_size:,} B)")
            for cfg in ["config.yml", "docker-compose.yml", "Dockerfile"]:
                if cfg in zf.namelist():
                    print(f"\n  [{zp.name} :: {cfg}]")
                    print(zf.read(cfg).decode(errors="replace").strip())
    for doc in sorted(V140_DIR.glob("*")):
        if doc.is_file() and doc.suffix.lower() in {".md", ".txt", ".json", ".yml", ".yaml"} or doc.name == "SHA256SUMS":
            print(f"\n--- {doc.name} ---")
            txt = doc.read_text(errors="replace")
            print(txt[:3000] + ("\n... [truncated]" if len(txt) > 3000 else ""))
else:
    print("V140_DIR not found! Deliveries present:", sorted(glob.glob("deliveries/*")))

print("\n" + "=" * 78)
print("2. FLIGHT DOCKER TEST: base_img_large:test_3 (--network none)")
print("   (OpenVINO 2022.3 burnscar_app.py + compile_tool -d MYRIAD + RAM/time)")
print("=" * 78)
tmp_chip = ROOT / "results/argotec_preflight_check/single_chip_imh06"
out_dock = ROOT / "results/argotec_preflight_check/docker_smoke_hn"
subprocess.run(["rm", "-rf", str(out_dock)], check=False)
out_dock.mkdir(parents=True, exist_ok=True)

inner_cmd = r"""
set -e
if [ -f /opt/intel/openvino_2022.3.1.9227/setupvars.sh ]; then
    source /opt/intel/openvino_2022.3.1.9227/setupvars.sh >/dev/null
fi
echo "[Docker] Running compile_tool -d MYRIAD inside flight image..."
/opt/intel/openvino_2022.3.1.9227/tools/compile_tool \
    -m /models/comm_hn_v3_drop_IMH01.xml \
    -d MYRIAD \
    -ip FP16 \
    -o /tmp/flight_check.blob
ls -lh /tmp/flight_check.blob
sha256sum /tmp/flight_check.blob /models/comm_hn_v3_drop_IMH01.blob

echo "[Docker] Running burnscar_app.py end-to-end (device=0, Python 3.8, offline)..."
/usr/bin/time -f "[Docker] Elapsed=%es MaxRSS=%MKB" \
    python3 /app/burnscar_app.py \
    --run_id sdktest1 \
    --device 0 \
    --model /models/comm_hn_v3_drop_IMH01.xml \
    --img-dir /data \
    --output-dir /output
ls -lh /output
"""
r = subprocess.run([
    "docker", "run", "--rm", "--network", "none",
    "-v", f"{ROOT}/argos_app/burnscar_l1b/app:/app:ro",
    "-v", f"{HN_DIR}:/models:ro",
    "-v", f"{tmp_chip}:/data:ro",
    "-v", f"{out_dock}:/output:rw",
    "-w", "/app",
    "base_img_large:test_3",
    "bash", "-lc", inner_cmd,
], capture_output=True, text=True)
print("Docker exit code:", r.returncode)
print(r.stdout)
if r.stderr.strip():
    print("STDERR:\n" + r.stderr[-1500:])

zips = sorted(out_dock.rglob("*.zip"))
if zips:
    with zipfile.ZipFile(zips[0]) as zf:
        print(f"\n[Docker output ZIP: {zips[0].name} ({zips[0].stat().st_size:,} B)]")
        print("  entries:", zf.namelist())
        sf = next((n for n in zf.namelist() if n.endswith("summary.json")), None)
        if sf:
            s = json.loads(zf.read(sf))
            im = s["images"][0]
            tot = im["pixels_with_data"] or 1
            print(f"  version={s.get('version')} | model={s.get('model')} | maps_valid={im.get('maps_valid')}")
            print(f"  fresh={100*im['fresh_px']/tot:.3f}% old={100*im['old_px']/tot:.3f}% cloud={100*im['cloud_px']/tot:.2f}% water={100*im['water_px']/tot:.2f}% | classify_s={im.get('classify_s')} total_s={im.get('seconds')}")

print("\n" + "=" * 78)
print("3. CHECK base_img_large:test_sdk & build_delivery_1_2_2.sh")
print("=" * 78)
r_sdk = subprocess.run([
    "docker", "run", "--rm", "--network", "none",
    "base_img_large:test_sdk",
    "bash", "-lc", "ls -la / /app /opt 2>/dev/null; head -n 40 /app/burnscar_app.py 2>/dev/null | head -n 20"
], capture_output=True, text=True)
print("[base_img_large:test_sdk] exit:", r_sdk.returncode)
print(r_sdk.stdout[:2000])
if Path("build_delivery_1_2_2.sh").exists():
    print("\n--- build_delivery_1_2_2.sh (first 80 lines) ---")
    print("\n".join(Path("build_delivery_1_2_2.sh").read_text().splitlines()[:80]))
