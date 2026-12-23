"""E4b: does the flatsat compute the network's resize layers (all five) another way? Each variant changes every
Interpolate layer of the IR, runs it on the CPU (FP32) on the flatsat chips, and compares with the flatsat maps and the
ground run. About 10-15 min on the CPU. Run from the repository root:
    python e14_tools/e4b_resize.py      -> results/paper_fill_fresh/upsample/resize_all.csv
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "paper_fill")
sys.path.insert(0, ".")
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402

import burnscar.flatsat_report as FR  # noqa: E402
import l1b_l1c_test as T  # noqa: E402
from common import band_indexes, scores  # noqa: E402
from extra import _cm, _iou, _ov_core  # noqa: E402

VARIANTS = {"as delivered (half_pixel)": {},
            "asymmetric, all resize layers": {"coordinate_transformation_mode": "asymmetric"},
            "align_corners, all resize layers": {"coordinate_transformation_mode": "align_corners"},
            "nearest, all resize layers": {"mode": "nearest", "coordinate_transformation_mode": "asymmetric",
                                           "nearest_mode": "floor"}}


def main():
    root = Path(".")
    out = Path("results/paper_fill_fresh/upsample")
    out.mkdir(parents=True, exist_ok=True)
    xml = Path(T.delivered_model(root))
    _, st = T.delivered_settings(root)
    mean = np.asarray(st["mean"], np.float32)[:, None, None]
    std = np.asarray(st["std"], np.float32)[:, None, None]
    clip = float(st.get("clip", 1.0))
    core = _ov_core()
    nets = {}
    for name, attrs in VARIANTS.items():
        tree = ET.parse(str(xml))
        n = 0
        for layer in tree.getroot().iter("layer"):
            if layer.get("type") == "Interpolate":
                layer.find("data").attrib.update(attrs)
                n += 1
        tmp = out / f"_ir_{len(nets)}.xml"
        tree.write(str(tmp))
        model = core.read_model(str(tmp), str(xml.with_suffix(".bin")))
        try:
            cm_ = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        except Exception:
            cm_ = core.compile_model(model, "CPU")
        nets[name] = (cm_.create_infer_request(), cm_.output(0))
        tmp.unlink()
        print(f"{name}: {n} resize layers changed", flush=True)
    T_ = int(cm_.input(0).get_shape()[-1])
    run_dir = Path("results/flatsat_20261123")
    fl = FR.load_run(sorted(run_dir.glob("service_argos_*.zip"))[0], run_dir)
    gdir = next(p for p in (Path("deliveries/flatsat_dryrun/output/L1C-flatsat"), Path("results/argos_record")) if p.exists())
    gmaps, _ = FR.ground_maps(gdir, fl["summary"].get("version"))
    try:
        from effis import scenes_table

        class _C:
            out = Path("results/paper_fill_fresh")
        scale_of = scenes_table(_C).drop_duplicates("key").set_index("key").scale.to_dict()
    except Exception:
        scale_of = {}
    chips = fl["chips"][fl["chips"]["map"].notna() & fl["chips"].chip.isin(list(gmaps))]
    cmf = {k: np.zeros((6, 6), np.int64) for k in VARIANTS}
    cmg = {k: np.zeros((6, 6), np.int64) for k in VARIANTS}
    for tag, G in chips.groupby("tag", sort=False):
        stack, _ = FR.find_scene(tag, "data")
        with rasterio.open(stack) as src:
            off = FR._offset(G, src.transform, src.crs)
            idx = band_indexes(src.descriptions, src.count)
            scale = float(scale_of.get(tag, 4094.0) or 4094.0)
            for c in G.to_dict("records"):
                with rasterio.open(c["map"]) as f:
                    fmap = f.read(1)
                with rasterio.open(gmaps[c["chip"]]) as f:
                    gmap = f.read(1)
                h, w = min(fmap.shape[0], gmap.shape[0]), min(fmap.shape[1], gmap.shape[1])
                fmap, gmap = fmap[:h, :w], gmap[:h, :w]
                r0, c0 = int(c["row"]) * FR.CHIP + off[0], int(c["col"]) * FR.CHIP + off[1]
                refl = src.read(idx, window=Window(c0, r0, w, h), boundless=True, fill_value=0).astype(np.float32) / scale
                maps = {k: np.full((h, w), 255, np.uint8) for k in VARIANTS}
                for tr in range(0, h, T_):
                    for tc in range(0, w, T_):
                        hh, ww = min(T_, h - tr), min(T_, w - tc)
                        blk = np.zeros((refl.shape[0], T_, T_), np.float32)
                        blk[:, :hh, :ww] = refl[:, tr:tr + hh, tc:tc + ww]
                        empty = (blk == 0).all(0)
                        if empty.all():
                            continue
                        x = (np.clip(blk, 0, clip) - mean) / std
                        x[:, empty] = 0.0
                        for k, (req, o) in nets.items():
                            y = np.asarray(req.infer({0: x[None]})[o])[0].argmax(0).astype(np.uint8)
                            y[empty] = 255
                            maps[k][tr:tr + hh, tc:tc + ww] = y[:hh, :ww]
                for k in VARIANTS:
                    cmf[k] += _cm(fmap, maps[k])
                    cmg[k] += _cm(gmap, maps[k])
                print(f"  {c['chip']} done", flush=True)
    rows = []
    for k in VARIANTS:
        for ref, cm in (("flatsat", cmf[k]), ("ground run", cmg[k])):
            s = scores(cm)
            rows.append(dict(variant=k, against=ref, same=s["same"], fresh_iou=s["fresh_iou"],
                             any_burn_iou=_iou(cm, (1, 2)), differing_px=int(cm.sum() - np.trace(cm))))
    D = pd.DataFrame(rows)
    D.to_csv(out / "resize_all.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + D.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
