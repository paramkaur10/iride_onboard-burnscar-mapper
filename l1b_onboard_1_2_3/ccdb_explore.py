"""What is in the HEO CCDB files, and does their absolute radiometric gain (ARG) explain the on-board values?

Unpacks data/HEO_CCDB.zip (a zip of per-satellite CCDB zips) into results/ccdb/unpacked, then for every file:
its type and size; for XML/JSON, the tree of element paths (with counts) and every element whose name or attributes
mention gain / ARG / absolute / radiometric / dark / flat / saturation / TDI / band, with its value (long arrays shown
as length, first values and mean); other text files, the first lines. Then it tries to pull one ARG value per band for
each satellite and compares 1/ARG with the on-board scale we measured (on-board value per unit radiance):
  IMH08 (ground frame, bands with sane gains): blue 7.13, green 16.64, red 21.18, re2 22.50, nir 27.50
  IMH01 (Sentinel-2, red edge and NIR):        re1 20.2, re2 15.1, re3 16.4, nir 18.7
If the on-board values are corrected counts before the absolute gain, 1/ARG should follow these band by band.
From the repository root:

    python l1b_onboard_1_2_3/ccdb_explore.py data/HEO_CCDB.zip    # -> results/ccdb/report.txt (also printed)
"""
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("results/ccdb")
KEY = re.compile(r"gain|arg\b|^arg|absolute|radiom|calib|dark|flat|ff\b|satur|tdi|band|coef|bias|offset|scal", re.I)
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
MEAS = {"IMH08": {"blue": 7.13, "green": 16.64, "red": 21.18, "re2": 22.50, "nir": 27.50},
        "IMH01": {"re1": 20.2, "re2": 15.1, "re3": 16.4, "nir": 18.7}}
NAMES = ["pan", "blue", "green", "red", "re1", "re2", "re3", "nir"]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def short(text, n=6):
    nums = NUM.findall(text or "")
    if len(nums) > n:
        vals = [float(x) for x in nums]
        return f"[{len(nums)} numbers: {', '.join(nums[:3])} ... mean {sum(vals) / len(vals):.6g}]"
    t = (text or "").strip().replace("\n", " ")
    return t[:120] + ("..." if len(t) > 120 else "")


def unpack(src):
    dst = OUT / "unpacked"
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        z.extractall(dst)
    for _ in range(3):                              # zips inside zips
        for inner in list(dst.rglob("*.zip")):
            d = inner.with_suffix("")
            if not d.exists():
                d.mkdir(parents=True)
                with zipfile.ZipFile(inner) as z:
                    z.extractall(d)
    return dst


def xml_report(path, sat, args):
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        say(f"    not parsed as XML: {e}")
        return
    paths = Counter()
    hits = []

    def walk(el, p):
        tag = el.tag.split("}")[-1]
        q = f"{p}/{tag}"
        paths[q] += 1
        attrs = " ".join(f"{k}={v}" for k, v in el.attrib.items())
        if KEY.search(tag) or KEY.search(attrs):
            if (el.text or "").strip() or el.attrib:
                hits.append((q, attrs, short(el.text)))
        # ARG candidates: an element named like ARG / AbsoluteGain / Absolute_Radiometric_Gain with a band
        if re.search(r"(^|_)arg($|_)|absolute.*gain|abs.*rad|radiometric.?gain", tag, re.I):
            nums = NUM.findall(el.text or "")
            band = el.attrib.get("band") or el.attrib.get("Band") or el.attrib.get("Band_ID") or el.attrib.get("id")
            if nums:
                args[sat].append((q, band, [float(x) for x in nums]))
        for c in el:
            walk(c, q)
    walk(root, "")
    say(f"    element paths ({len(paths)} distinct):")
    for q, n in list(paths.items())[:80]:
        say(f"      {n:5d}  {q}")
    if len(paths) > 80:
        say(f"      ... {len(paths) - 80} more")
    say(f"    elements about gain / dark / flat / saturation / TDI / band ({len(hits)}):")
    for q, attrs, val in hits[:120]:
        say(f"      {q} {attrs} = {val}")
    if len(hits) > 120:
        say(f"      ... {len(hits) - 120} more")


def json_report(path, sat, args):
    try:
        d = json.load(open(path))
    except Exception as e:
        say(f"    not parsed as JSON: {e}")
        return

    def walk(x, p):
        if isinstance(x, dict):
            for k, v in x.items():
                q = f"{p}/{k}"
                if KEY.search(k):
                    say(f"      {q} = {short(json.dumps(v))}")
                if re.search(r"(^|_)arg($|_)|absolute.*gain|radiometric.?gain", k, re.I):
                    nums = NUM.findall(json.dumps(v))
                    if nums:
                        args[sat].append((q, None, [float(n) for n in nums]))
                walk(v, q)
        elif isinstance(x, list) and x and isinstance(x[0], (dict, list)):
            for i, v in enumerate(x[:20]):
                walk(v, f"{p}[{i}]")
    walk(d, "")


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/HEO_CCDB.zip")
    root = unpack(src)
    args = defaultdict(list)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() != ".zip")
    say(f"{len(files)} files in {src}")
    for p in files:
        m = re.search(r"(IMH\d\d)", str(p))
        sat = m.group(1) if m else "?"
        say(f"\n== {p.relative_to(root)}  ({p.stat().st_size / 1024:.1f} KB)")
        suf = p.suffix.lower()
        if suf == ".xml":
            xml_report(p, sat, args)
        elif suf == ".json":
            json_report(p, sat, args)
        else:
            head = p.read_bytes()[:600]
            if b"\x00" in head:
                say(f"    binary ({suf or 'no extension'}); first bytes: {head[:40]!r}")
            else:
                for ln in head.decode("utf-8", "replace").splitlines()[:8]:
                    say(f"    | {ln[:160]}")
    say("\n== ARG candidates per satellite (element, band attribute, values)")
    for sat in sorted(args):
        for q, band, vals in args[sat][:20]:
            say(f"  {sat} {q} band={band} {vals[:8]}{' ...' if len(vals) > 8 else ''}")
    say("\n== 1/ARG against the measured on-board scale (only where one value per band could be read)")
    for sat in sorted(args):
        per_band = {}
        for q, band, vals in args[sat]:
            if band is not None and len(vals) == 1:
                try:
                    per_band[int(band)] = vals[0]
                except ValueError:
                    pass
            elif len(vals) in (7, 8):
                off = 1 if len(vals) == 7 else 0
                for i, v in enumerate(vals):
                    per_band.setdefault(i + off, v)
        if not per_band:
            say(f"  {sat}: no per-band ARG read automatically; see the elements above")
            continue
        row = []
        for b in sorted(per_band):
            name = NAMES[b] if b < len(NAMES) else str(b)
            inv = 1 / per_band[b] if per_band[b] else float("nan")
            meas = MEAS.get(sat, {}).get(name)
            row.append(f"{name}: ARG {per_band[b]:.6g}, 1/ARG {inv:.4g}" + (f" (measured {meas})" if meas else ""))
        say(f"  {sat}: " + "; ".join(row))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text("\n".join(lines))
    say(f"\n{OUT}/report.txt")


if __name__ == "__main__":
    main()
