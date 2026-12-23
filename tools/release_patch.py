#!/usr/bin/env python3
"""Edits the app folder for release: version, model name (ARG3), maps_valid for the scale-invariant normalization,
and the provisional-scale note in model_input.json. Stops if a pattern is not where it is expected.
Usage: python tools/release_patch.py APP_DIR VERSION MODEL_NAME"""
import datetime, json, re, sys
from pathlib import Path

app, ver, model = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
today = datetime.date.today().isoformat()

def sub(path, pat, rep, what, count=1, optional=False):
    t = path.read_text()
    n = len(re.findall(pat, t, flags=re.M))
    if n != count:
        if optional:
            print(f"  note: {what} not found in {path.name}, left as is"); return
        sys.exit(f"STOP: {what}: expected {count} match in {path}, found {n}")
    path.write_text(re.sub(pat, rep, t, flags=re.M)); print(f"  {path.name}: {what}")

py = app / "app/burnscar_app.py"
sub(py, r'^VERSION = "[0-9.]+"', f'VERSION = "{ver}"', f"VERSION {ver}")
old = (r'rec\["maps_valid"\] = \(not rec_extra\["conversion"\]\.get\("provisional", True\)\n'
       r'(\s*)and rec_extra\["spectral_check"\]\.get\("result"\) != "implausible"\)')
t = py.read_text()
if "maps independent of the radiance scale" not in t:
    new = ('rec["maps_valid"] = (st.get("norm") == "joint_p10_p90_otsu"   # maps independent of the radiance scale\n'
           r'\1or (not rec_extra["conversion"].get("provisional", True)' + "\n"
           r'\1    and rec_extra["spectral_check"].get("result") != "implausible"))')
    sub(py, old, new, "maps_valid: true with the scale-invariant normalization")

cfg = app / "config.yml"
sub(cfg, r'^(#\s*Version:\s*)[0-9.]+', rf'\g<1>{ver}', f"Version {ver}")
sub(cfg, r'^(#\s*Modified:\s*)\S+', rf'\g<1>{today}', "Modified date", optional=True)
sub(cfg, r'^(\s*ARG3:\s*)burnscar_pynas_r2f4_scaleinv\w*', rf'\g<1>{model}', f"ARG3 {model}")
dc = app / "docker-compose.yml"
if dc.exists():
    sub(dc, r'^(#\s*Version:\s*)[0-9.]+', rf'\g<1>{ver}', f"Version {ver}", optional=True)

mi = app / "app/model_input.json"
s = json.loads(mi.read_text())
if s.get("norm") != "joint_p10_p90_otsu":
    sys.exit(f"STOP: model_input.json norm is {s.get('norm')!r}, not joint_p10_p90_otsu")
s["maps_valid"] = True
r = s.get("radiance", {})
r["note"] = ("Not used for the maps: the network input is normalised per chip and band (joint_p10_p90_otsu), which "
             "cancels any per-band gain and offset of the on-board values. The radiance scale below is kept only for "
             "the reflectance statistics reported in summary.json.")
mi.write_text(json.dumps(s, indent=1) + "\n"); print("  model_input.json: maps_valid true, radiance note updated")
