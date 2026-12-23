"""calibration.json for the burn-scar app (L1B-onboard 1.2.1+), from the metadata of ground L1B products.

The radiometric gain and offset of HEO L1B change from one acquisition to the next (in the six ground products we
have, the red-edge gain of IMH03 differs by a factor of 2.3 between 13 and 24 August 2026), so the app needs them per
acquisition. This script takes them from the XML of the ground L1B of the same acquisition and writes one entry per
acquisition, keyed by satellite and start time (e.g. "IMH03_20260813T122658"). The app matches an entry to a chip
folder whose name holds the same satellite and start time, whatever the rest of the name.

    python make_calibration.py data/new_test_serco/IMH03_1BST__OPT8_20260813T122658_*.zip ... -o calibration.json

Inputs: ground L1B product zips, unpacked product folders or their XML files. Put the output next to the chips
(calibration.json in the input folder of the app, or in each product folder), or pass it with --calibration.
"""
import argparse
import glob
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ESUN = [2081.0, 1815.0, 1555.0, 1424.0, 1286.0, 1181.0, 1027.0]   # HEO solar irradiance, blue..NIR (same in every
                                                                 # ground L1B we have); used if the XML has none
ACQ = re.compile(r"(IMH\d\d)_1BST_+\w+?_(\d{8}T\d{6})_")


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _xml_of(p):
    p = Path(p)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".xml") and ACQ.search(Path(n).name)]
            names.sort(key=lambda n: n.count("/"))
            if not names:
                raise ValueError("no product XML in the zip")
            return ET.fromstring(z.read(names[0])), Path(names[0]).name
    if p.is_dir():
        xs = sorted(p.rglob("*.xml"), key=lambda q: len(q.parts))
        xs = [q for q in xs if ACQ.search(q.name)]
        if not xs:
            raise ValueError("no product XML in the folder")
        p = xs[0]
    return ET.parse(p).getroot(), p.name


def entry(root):
    gain, offset, esun, start = {}, {}, {}, None
    for e in root.iter():
        t = _local(e.tag)
        if t == "Calibration_Gains":
            b = int(e.get("Band_ID"))
            for c in e:
                if _local(c.tag) == "GAIN":
                    gain[b] = float(c.text)
                elif _local(c.tag) == "OFFSET":
                    offset[b] = float(c.text)
        elif t == "SOLAR_IRRADIANCE" and e.get("Band_ID") is not None:
            esun[int(e.get("Band_ID"))] = float(e.text)
        elif t == "PRODUCT_SENSING_START_TIME" and start is None:
            start = e.text.strip()
    bands = range(1, 8)                                  # blue, green, red, red edge 1-3, NIR (B00 = PAN not used)
    missing = [b for b in bands if b not in gain]
    if missing:
        raise ValueError(f"no gain for bands {missing}")
    return dict(gain=[gain[b] for b in bands], offset=[offset.get(b, 0.0) for b in bands],
                esun=[esun.get(b, ESUN[b - 1]) for b in bands], dn_offset=1.0, sensing_start=start)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="ground L1B zips, product folders or XML files (wildcards allowed)")
    ap.add_argument("-o", "--out", default="calibration.json")
    a = ap.parse_args()
    paths = [p for x in a.inputs for p in (sorted(glob.glob(x)) or [x])]
    cal, bad = {}, 0
    for p in paths:
        try:
            root, name = _xml_of(p)
            m = ACQ.search(name) or ACQ.search(Path(p).name)
            if not m:
                raise ValueError("not an L1B product name (IMHxx_1BST_..._<start>_...)")
            key = f"{m.group(1)}_{m.group(2)}"
            cal[key] = dict(entry(root), product=name.rsplit(".", 1)[0])
            g = cal[key]["gain"]
            print(f"{key}: gain blue..NIR " + " ".join(f"{v:.4g}" for v in g))
        except Exception as e:
            bad += 1
            print(f"{p}: skipped ({e})", file=sys.stderr)
    if not cal:
        sys.exit("nothing written")
    cal["_note"] = ("Per-acquisition radiometric calibration from the ground L1B metadata (gain, offset, solar irradiance "
                    "per band, blue..NIR). Valid for the on-board values only if they are the same DN as the ground L1B.")
    Path(a.out).write_text(json.dumps(cal, indent=1))
    print(f"{len(cal) - 1} acquisitions -> {a.out}" + (f" ({bad} inputs skipped)" if bad else ""))


if __name__ == "__main__":
    main()
