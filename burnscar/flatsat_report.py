"""Results of a flatsat run: the maps the Myriad X made on Argotec's flatsat, next to the HEO image, the EFFIS-based
labels and the maps of the same application run on the ground. Used by notebooks/14_flatsat_results.ipynb.

    run = load_run(zip_of_the_run, out_dir)             # the log, the summary and the maps of the run
    ground = ground_maps(folder_of_the_ground_run)      # the same chips run on the ground (CPU)
    sc = assemble(run, tag, "data", ground, labels)     # one image: its chips put back together, image, labels
    table, cm, stats = class_table(sc["ref"], sc["pred"], sc["px"])     # per class against the labels
    agree, cm_ground = agreement(sc)                    # Myriad X against the ground, chip by chip
    geojson, scar_table, small = scars(sc, run)         # burn scars as polygons (WGS 84)
    figure(sc, table, png, agree=agree, smalls=small, stats=stats)     # the panels of one image
    html_report(...)                                    # everything in one self-contained HTML file
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage

CLASSES = ["clear", "fresh", "old", "cloud", "shadow", "water"]
NAMES = dict(clear="clear land", fresh="fresh burn", old="old burn", cloud="cloud", shadow="cloud shadow", water="water")
NOMAP, NODATA = 254, 255               # in an assembled map: chip without a map (no burn found there), outside the image
CHIP = 4096
BURN = (1, 2)

# display codes: the six classes, then 6 left out of the labels (edge band), 7 chip without a map, 8 outside the image
PALETTE = ["#e6e6e6", "#d7191c", "#7b3f00", "#c6d6e8", "#555555", "#2166ac", "#ffffff", "#c8c8c8", "#ffffff"]
PRIORITY = [1, 2, 5, 3, 4, 6, 0, 7, 8]  # what a downsampled pixel shows when its block holds several
FRESH_LINE, OLD_LINE, REF_LINE = "#ff2020", "#ff9a00", "#ffe100"
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]     # Arial, or the fonts with its metrics

FIRES = {   # notebook 11 [4]: the EFFIS fires of the four images
    "IMH08_20260906T122519": dict(fire="Scandale", province="Crotone", effis_id=658600, effis_ha=114, dates="27\u201330 Aug 2026"),
    "IMH06_20260821T123102": dict(fire="Niscemi", province="Caltanissetta", effis_id=612991, effis_ha=87, dates="7 Aug 2026"),
    "IMH03_20260818T130822": dict(fire="Varallo", province="Vercelli", effis_id=613646, effis_ha=86, dates="10\u201316 Aug 2026"),
    "IMH03_20260824T122543": dict(fire="Monterosso Calabro", province="Vibo Valentia", effis_id=636254, effis_ha=59,
                                  dates="14\u201316 Aug 2026")}


# ---- GeoTIFF access (rasterio) ---------------------------------------------------------------------------------------
def meta(path):
    import rasterio
    with rasterio.open(path) as src:
        return dict(height=src.height, width=src.width, count=src.count, transform=src.transform, crs=src.crs,
                    descriptions=tuple(src.descriptions or ()), nodata=src.nodata)


def read(path, bands=None, window=None):
    """bands: 1-based list (all when None); window: (row0, col0, height, width)."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(path) as src:
        w = None if window is None else Window(window[1], window[0], window[3], window[2])
        return src.read(bands, window=w)


def write_map(path, arr, transform, crs):
    import rasterio
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                       crs=crs, transform=transform, nodata=NODATA, compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256) as dst:
        dst.write(arr, 1)


def polygons(values, mask, transform):
    """Polygons of the areas of equal value, 4-connected so that every ring is simple (a scar joined only through a
    corner gives two polygons with the same scar number)."""
    from rasterio import features
    return features.shapes(values, mask=mask, transform=transform, connectivity=4)


def to_wgs84(geom, crs):
    from rasterio.warp import transform_geom
    return transform_geom(crs, "EPSG:4326", geom)


def affine(a, c, e, f):
    from rasterio.transform import Affine
    return Affine(a, 0.0, c, 0.0, e, f)


# ---- the run -----------------------------------------------------------------------------------------------------------
def load_run(zip_path, out_dir):
    """The zip Argotec sends back (the service folder with the run's log and <run_id>_burnscar.zip): unpacked into
    out_dir/received, with the log, the summary and a table of the chips."""
    out_dir = Path(out_dir)
    rec = out_dir / "received"
    rec.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(rec)
    inner = sorted(rec.rglob("*_burnscar.zip"))
    if not inner:
        raise FileNotFoundError(f"no <run_id>_burnscar.zip in {zip_path}")
    maps = rec / "maps"
    with zipfile.ZipFile(inner[0]) as z:
        z.extractall(maps)
    summary = json.load(open(next(maps.glob("*_summary.json"))))
    logs = sorted(rec.rglob("*log*.txt"))
    log = logs[0].read_text(errors="replace").splitlines() if logs else []
    rows = []
    for r in summary["images"]:
        m = re.match(r"chip-(.+)_r(\d+)c(\d+)$", r["image"])
        if not m:
            continue
        rows.append(dict(chip=r["image"][5:], tag=m.group(1), row=int(m.group(2)), col=int(m.group(3)),
                         seconds=r.get("seconds"), pixels_with_data=r.get("pixels_with_data"),
                         **{f"{c}_px": r.get(f"{c}_px", 0) for c in CLASSES},
                         fresh_ha=r.get("fresh_ha"), old_ha=r.get("old_ha"),
                         map=(maps / r["map"]) if r.get("map") else None))
    chips = pd.DataFrame(rows)
    chips["burn_px"] = chips.fresh_px + chips.old_px
    chips["share_with_data"] = chips.pixels_with_data / CHIP ** 2
    done = next((i for i, l in enumerate(log) if " done in " in l), None)
    after = log[done + 1:] if done is not None else []
    crash = next((l.split("Z ", 1)[-1] for l in after if re.search(r"double free|Aborted|core dumped|Traceback|Error", l)), None)
    m = re.search(r"service_argos_([0-9a-f]+)", " ".join([Path(zip_path).name] + [str(p) for p in rec.rglob("*")]))
    name = logs[0].name.split("_stdout_log")[0] if logs else None
    return dict(zip=Path(zip_path), dir=out_dir, summary=summary, log=log, chips=chips, crash=crash,
                started=_log_time(log[0]) if log else None, task=m.group(1) if m else None, name=name)


def _log_time(line):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", line)
    return dt.datetime.fromisoformat(m.group(1)) if m else None


def ground_maps(folder, version=None):
    """Maps and summaries of the same application run on the ground (the dry run of notebook 11), zipped or not:
    {chip: path of its map}, {chip: its summary record}. Only runs of the L1C-flatsat package count; when there are
    several, the one of the same application version, else the last one."""
    folder = Path(folder) if folder else None
    if folder is None or not folder.exists():
        return {}, {}
    for z in folder.rglob("*_burnscar.zip"):
        dst = z.with_suffix("")
        if not dst.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(dst)
    runs = []
    for s in sorted(folder.rglob("*_summary.json")):
        try:
            js = json.load(open(s))
        except Exception:
            continue
        if js.get("package") == "L1C-flatsat" and any(str(r.get("image", "")).startswith("chip-")
                                                       for r in js.get("images", [])):
            runs.append((s, js))
    if not runs:
        print(f"no run of the L1C-flatsat package under {folder}")
        return {}, {}
    same = [r for r in runs if version and r[1].get("version") == version]
    s, js = (same or runs)[-1]
    maps, recs = {}, {}
    for r in js["images"]:
        if not str(r.get("image", "")).startswith("chip-"):
            continue
        chip = r["image"][5:]
        recs[chip] = r
        if r.get("map") and (s.parent / r["map"]).exists():
            maps[chip] = s.parent / r["map"]
    print(f"ground run: {s} (application {js.get('version')}, {js.get('device')}, {len(maps)} maps)")
    return maps, recs


# ---- one image -----------------------------------------------------------------------------------------------------------
def find_scene(tag, data_dir="data"):
    """Our 7-band stack and its labels v3 of the image of a chip tag such as IMH08_20260906T122519."""
    sat, t = tag.split("_", 1)
    data_dir = Path(data_dir)
    img = sorted(data_dir.glob(f"heo/images/{sat}_*_{t}_*_img.tif"))
    img = [p for p in img if "_1C" in p.name] or img
    msk = sorted(data_dir.glob(f"heo/masks_v3/{sat}_*_{t}_*_mask.tif"))
    msk = [p for p in msk if "_1C" in p.name] or msk
    return (img[0] if img else None), (msk[0] if msk else None)


def _place(chips, shape, read_map, fill_missing, offset=(0, 0)):
    """The chips put back on the grid of the image: chip (row, col) starts at pixel (row, col) x 4096 + offset."""
    out = np.full(shape, NODATA, np.uint8)
    for c in chips.to_dict("records"):
        r0, c0 = int(c["row"]) * CHIP + offset[0], int(c["col"]) * CHIP + offset[1]
        a = read_map(c)
        if a is None:
            a = np.full((CHIP, CHIP), fill_missing, np.uint8)
        rs, cs = max(0, -r0), max(0, -c0)
        h, w = min(a.shape[0] - rs, shape[0] - r0 - rs), min(a.shape[1] - cs, shape[1] - c0 - cs)
        if h > 0 and w > 0:
            out[r0 + rs:r0 + rs + h, c0 + cs:c0 + cs + w] = a[rs:rs + h, cs:cs + w]
    return out


def _offset(chips, transform, crs):
    """Where the grid of the chips starts on the grid of the image, in pixels ((0, 0) when the chips were cut from the
    image from its corner, as notebook 11 did)."""
    c = chips[chips["map"].notna()]
    if not len(c):
        return (0, 0)
    c = c.iloc[0]
    m = meta(c["map"])
    if str(m["crs"]) != str(crs):
        print(f"warning: {c['chip']} is in {m['crs']}, the image in {crs}")
    t = m["transform"]
    dr = (t.f - transform.f) / transform.e - c["row"] * CHIP
    dc = (t.c - transform.c) / transform.a - c["col"] * CHIP
    off = (int(round(dr)), int(round(dc)))
    if abs(dr - off[0]) > 0.01 or abs(dc - off[1]) > 0.01:
        print(f"warning: the chips of {c['tag']} are not on the pixel grid of the image ({dr:.2f}, {dc:.2f} px)")
    if off != (0, 0):
        print(f"note: the chips of {c['tag']} start at pixel {off} of the image")
    return off


def assemble(run, tag, data_dir="data", ground=None, labels=None):
    """Everything about one image. ground: the result of ground_maps(); labels: burnscar.labels, for the stored values
    of the labels (without it, 0-5 are the classes and every other value is left out)."""
    chips = run["chips"][run["chips"].tag == tag].sort_values(["row", "col"])
    stack, mask = find_scene(tag, data_dir)
    sc = dict(tag=tag, chips=chips, stack=stack, mask=mask, **FIRES.get(tag, dict(fire=tag)))
    grid = stack if stack is not None else mask             # the labels are on the grid of the image
    if grid is not None:
        m = meta(grid)
        shape, transform, crs = (m["height"], m["width"]), m["transform"], m["crs"]
        if stack is not None:
            sc["descriptions"] = m["descriptions"]
    else:                                                   # the grid of the chips, from one of their maps
        have = chips[chips["map"].notna()]
        if not len(have):
            print(f"{tag}: no map, no image and no labels: left out")
            return None
        c = have.iloc[0]
        m = meta(c["map"])
        t = m["transform"]
        transform = affine(t.a, t.c - c.col * CHIP * t.a, t.e, t.f - c.row * CHIP * t.e)
        shape, crs = (int(chips.row.max() + 1) * CHIP, int(chips.col.max() + 1) * CHIP), m["crs"]
    sc.update(shape=shape, transform=transform, crs=crs, px=abs(transform.a))

    def received(c):
        return read(c["map"], [1])[0] if c["map"] is not None and pd.notna(c["map"]) else None
    off = _offset(chips, transform, crs) if grid is not None else (0, 0)
    sc["offset"] = off
    pred = _place(chips, shape, received, NOMAP, off)
    if stack is not None:
        rgb = read(stack, list(_rgb_bands(sc.get("descriptions", ()), meta(stack)["count"])))
        valid = (rgb != 0).any(0)
        pred[(pred == NOMAP) & ~valid] = NODATA
        sc["rgb"], sc["valid"] = rgb, valid
    else:
        sc["rgb"], sc["valid"] = None, pred != NODATA
    sc["pred"] = pred
    if grid is None:                                        # without image and labels: trim the padding of the chips
        nd = pred == NODATA
        rows, cols = np.where(~nd.all(1))[0], np.where(~nd.all(0))[0]
        if len(rows) and len(cols):
            sc["shape"] = (int(rows[-1] + 1), int(cols[-1] + 1))
            sc["pred"], sc["valid"] = pred[:rows[-1] + 1, :cols[-1] + 1], sc["valid"][:rows[-1] + 1, :cols[-1] + 1]
    sc["ref"], sc["ref_values"] = None, None
    if mask is not None:
        raw = read(mask, [1])[0]
        vals, counts = np.unique(raw, return_counts=True)
        sc["ref_values"] = dict(zip(vals.tolist(), counts.tolist()))
        t = np.asarray(labels.to_train_ids(raw)) if labels is not None and hasattr(labels, "to_train_ids") else raw
        sc["ref"] = np.where((t >= 0) & (t < 6), t, -1).astype(np.int8)     # 0-5 the classes, -1 left out
    sc["ground"] = None
    if ground:
        gmaps, grecs = ground
        if any(c in gmaps for c in chips.chip):
            g = _place(chips, sc["shape"], lambda c: read(gmaps[c["chip"]], [1])[0] if c["chip"] in gmaps else None, NOMAP,
                       off)
            g[(g == NOMAP) & ~sc["valid"]] = NODATA
            sc["ground"] = g
            sc["ground_recs"] = {c: grecs.get(c) for c in chips.chip}
    return sc


def _rgb_bands(descriptions, count):
    names = [str(d or "").upper() for d in descriptions]
    if all(n in names for n in ("R", "G", "B")):
        return names.index("R") + 1, names.index("G") + 1, names.index("B") + 1
    if count == 8:                                          # PAN first, then blue, green, red
        return 4, 3, 2
    return 3, 2, 1


# ---- numbers -------------------------------------------------------------------------------------------------------------
def _scores(tp, fp, fn):
    iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec and not np.isnan(prec + rec) else np.nan
    return iou, prec, rec, f1


def confusion(ref, pred, box=None):
    """Labels (rows) against the map (columns), over the pixels both know; box: (r0, c0, r1, c1)."""
    if box is not None:
        ref, pred = ref[box[0]:box[2], box[1]:box[3]], pred[box[0]:box[2], box[1]:box[3]]
    v = (ref >= 0) & (pred < 6)
    return np.bincount(ref[v].astype(np.int64) * 6 + pred[v], minlength=36).reshape(6, 6)


def class_table(ref, pred, px_m, box=None):
    """Per class: IoU, precision (user's accuracy), recall (producer's accuracy) and F1 against the labels. The burn
    classes also count the chips without a map (no burn found there); the other classes leave them out."""
    if box is not None:
        ref, pred = ref[box[0]:box[2], box[1]:box[3]], pred[box[0]:box[2], box[1]:box[3]]
    cm = confusion(ref, pred)
    v2 = (ref >= 0) & (pred != NODATA)
    rows = []
    for k, c in enumerate(CLASSES):
        if k in BURN:
            r, p = (ref == k) & v2, (pred == k) & v2
            tp, fp, fn = int((r & p).sum()), int((~r & p).sum()), int((r & ~p).sum())
        else:
            tp, fp, fn = int(cm[k, k]), int(cm[:, k].sum() - cm[k, k]), int(cm[k, :].sum() - cm[k, k])
        rows.append(dict(cls=NAMES[c], ref_ha=(tp + fn) * px_m ** 2 / 1e4, map_ha=(tp + fp) * px_m ** 2 / 1e4,
                         **dict(zip(("IoU", "precision", "recall", "F1"), _scores(tp, fp, fn))), tp=tp, fp=fp, fn=fn))
    r, p = np.isin(ref, BURN) & v2, np.isin(pred, BURN) & v2
    tp, fp, fn = int((r & p).sum()), int((~r & p).sum()), int((r & ~p).sum())
    rows.append(dict(cls="burn (fresh + old)", ref_ha=(tp + fn) * px_m ** 2 / 1e4, map_ha=(tp + fp) * px_m ** 2 / 1e4,
                     **dict(zip(("IoU", "precision", "recall", "F1"), _scores(tp, fp, fn))), tp=tp, fp=fp, fn=fn))
    t = pd.DataFrame(rows).set_index("cls")
    total = cm.sum()
    oa = np.trace(cm) / total if total else np.nan
    pe = (cm.sum(0) * cm.sum(1)).sum() / total ** 2 if total else np.nan
    return t, cm, dict(overall_accuracy=oa, kappa=(oa - pe) / (1 - pe) if total and pe < 1 else np.nan,
                       pixels=int(total))


def overall_table(tables, cms, px_m=2.5):
    """The class tables of several images together: their pixel counts added up."""
    t = sum(tb[["tp", "fp", "fn"]] for tb in tables)
    out = t.copy()
    for c in t.index:
        out.loc[c, ["IoU", "precision", "recall", "F1"]] = _scores(*t.loc[c, ["tp", "fp", "fn"]].astype(int))
    out["ref_ha"], out["map_ha"] = (t.tp + t.fn) * px_m ** 2 / 1e4, (t.tp + t.fp) * px_m ** 2 / 1e4
    cm = sum(cms)
    total = cm.sum()
    oa = np.trace(cm) / total if total else np.nan
    pe = (cm.sum(0) * cm.sum(1)).sum() / total ** 2 if total else np.nan
    return out[["ref_ha", "map_ha", "IoU", "precision", "recall", "F1", "tp", "fp", "fn"]], cm, dict(
        overall_accuracy=oa, kappa=(oa - pe) / (1 - pe) if total and pe < 1 else np.nan, pixels=int(total))


def agreement(sc):
    """The map of the Myriad X against the map of the same application on the CPU on the ground, chip by chip."""
    if sc.get("ground") is None:
        return None, None
    pred, gnd = sc["pred"], sc["ground"]
    rows = []
    for c in sc["chips"].itertuples():
        off = sc.get("offset", (0, 0))
        r0, c0 = c.row * CHIP + off[0], c.col * CHIP + off[1]
        sl = (slice(max(r0, 0), max(r0 + CHIP, 0)), slice(max(c0, 0), max(c0 + CHIP, 0)))
        a, b = pred[sl], gnd[sl]
        both = (a < 6) & (b < 6)
        g = (sc.get("ground_recs") or {}).get(c.chip) or {}
        rows.append(dict(chip=c.chip, ground_map=("yes" if g.get("map") else "no (under 2,000 burn px)") if g else "not run",
                         myriad_burn_px=int(c.burn_px),
                         ground_burn_px=(g.get("fresh_px", 0) + g.get("old_px", 0)) if g else np.nan,
                         compared_px=int(both.sum()),
                         same_class=float((a[both] == b[both]).mean()) if both.any() else np.nan,
                         same_burn=float((np.isin(a[both], BURN) == np.isin(b[both], BURN)).mean()) if both.any() else np.nan,
                         myriad_seconds=c.seconds, ground_seconds=g.get("seconds", np.nan) if g else np.nan))
    both = (pred < 6) & (gnd < 6)
    cm = np.bincount(gnd[both].astype(np.int64) * 6 + pred[both], minlength=36).reshape(6, 6)
    return pd.DataFrame(rows).set_index("chip"), cm


def roles(data_dir="data"):
    """The split each HEO image was in (notebook 04), from the windows of the pool."""
    out = {}
    pool = Path(data_dir) / "pool_v2"
    for name, r in [("heo_test", "test"), ("heo_val", "validation"), ("heo_search", "search"), ("train", "training")]:
        f = pool / f"{name}_windows.csv"
        if f.exists():
            for s in pd.read_csv(f, usecols=["scene"]).scene.astype(str).unique():
                out.setdefault(s[:31], r)
    return out


# ---- burn scars as polygons ----------------------------------------------------------------------------------------------
def _ring_area_len(ring):
    x, y = np.asarray(ring, float).T
    return 0.5 * (np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])), float(np.hypot(np.diff(x), np.diff(y)).sum())


def scars(sc, run, mmu_ha=3.0):
    """The burn scars of the map as polygons: a scar is a connected group of burn pixels (fresh or old, 8 neighbours)
    of at least mmu_ha; its fresh and its old part become polygons carrying the scar's number. Returns the GeoJSON
    (WGS 84), the scar table and the count and area of the smaller groups left out."""
    pred, px = sc["pred"], sc["px"]
    burn = np.isin(pred, BURN)
    lab, n = ndimage.label(burn, structure=np.ones((3, 3), int))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    min_px = int(math.ceil(mmu_ha * 1e4 / px ** 2))
    keep = size >= min_px
    keep[0] = False
    kept = keep[lab]
    ref = sc.get("ref")
    ids = np.flatnonzero(keep)
    rows = []
    if len(ids):
        objs = ndimage.find_objects(lab)
        for i in ids:
            sl = objs[i - 1]
            m = lab[sl] == i
            cls = pred[sl][m]
            rr, cc = np.nonzero(m)
            yc, xc = rr.mean() + sl[0].start + 0.5, cc.mean() + sl[1].start + 0.5
            t = sc["transform"]
            cx, cy = t.c + xc * t.a, t.f + yc * t.e
            lon, lat = to_wgs84(dict(type="Point", coordinates=(cx, cy)), sc["crs"])["coordinates"]
            row = dict(scar=int(i), area_ha=m.sum() * px ** 2 / 1e4, fresh_ha=(cls == 1).sum() * px ** 2 / 1e4,
                       old_ha=(cls == 2).sum() * px ** 2 / 1e4, lon=round(lon, 6), lat=round(lat, 6))
            if ref is not None:
                rv = ref[sl][m]
                row["in_reference_burn"] = float(np.isin(rv, BURN).mean())
            rows.append(row)
    table = pd.DataFrame(rows)
    feats = []
    if len(ids):
        code = np.where(kept, lab.astype(np.int64) * 4 + pred, 0).astype(np.int32)
        info = table.set_index("scar") if len(table) else None
        for geom, val in polygons(code, kept, sc["transform"]):
            scar, k = int(val) // 4, int(val) % 4
            area = per = 0.0
            for j, ring in enumerate(geom["coordinates"]):
                a, l = _ring_area_len(ring)
                area += abs(a) if j == 0 else -abs(a)
                per += l
            g = to_wgs84(geom, sc["crs"])
            rings = []
            for j, ring in enumerate(g["coordinates"]):     # RFC 7946: the outer ring anticlockwise, holes clockwise
                ring = [[round(x, 7), round(y, 7)] for x, y in ring]
                if (_ring_area_len(ring)[0] > 0) != (j == 0):
                    ring = ring[::-1]
                rings.append(ring)
            g["coordinates"] = rings
            p = dict(image=sc["tag"], fire=sc.get("fire"), effis_id=sc.get("effis_id"), scar=scar,
                     cls=NAMES[CLASSES[k]], area_ha=round(area / 1e4, 3), perimeter_m=round(per, 1),
                     scar_area_ha=round(float(info.loc[scar, "area_ha"]), 2))
            if info is not None and "in_reference_burn" in info.columns:
                p["scar_in_reference_burn"] = round(float(info.loc[scar, "in_reference_burn"]), 3)
            p.update(source="Argotec flatsat, Intel Myriad X", task=run.get("task"), run=run["summary"].get("run_id"),
                     model=run["summary"].get("model"), processed=run["started"].isoformat() if run["started"] else None)
            feats.append(dict(type="Feature", geometry=g, properties=p))
    sc["scar_mask"] = kept
    small = burn & ~kept
    smalls = dict(n_scars=int(len(ids)), scars_below_mmu=int((size[1:] < min_px).sum()),
                  area_below_mmu_ha=float(small.sum() * px ** 2 / 1e4))
    gj = dict(type="FeatureCollection", name=f"burn_scars_{sc['tag']}", mmu_ha=mmu_ha, features=feats)
    return gj, table, smalls


# ---- panels --------------------------------------------------------------------------------------------------------------
def _display_codes(cls, valid, is_ref=False):
    d = np.full(cls.shape, 8, np.uint8)
    if is_ref:
        d[valid & (cls < 0)] = 6
        ok = cls >= 0
        d[ok] = cls[ok]
    else:
        ok = cls < 6
        d[ok] = cls[ok]
        d[cls == NOMAP] = 7
    return d


def _down_codes(d, f):
    if f == 1:
        return d
    h, w = math.ceil(d.shape[0] / f) * f, math.ceil(d.shape[1] / f) * f
    p = np.full((h, w), 8, np.uint8)
    p[:d.shape[0], :d.shape[1]] = d
    b = p.reshape(h // f, f, w // f, f)
    out = np.full((h // f, w // f), 8, np.uint8)
    done = np.zeros(out.shape, bool)
    for k in PRIORITY:
        has = (b == k).any(axis=(1, 3)) & ~done
        out[has] = k
        done |= has
    return out


def _down_any(m, f):
    if f == 1:
        return m
    h, w = math.ceil(m.shape[0] / f) * f, math.ceil(m.shape[1] / f) * f
    p = np.zeros((h, w), bool)
    p[:m.shape[0], :m.shape[1]] = m
    return p.reshape(h // f, f, w // f, f).any(axis=(1, 3))


def _down_rgb(rgb, valid, f):
    """Block means of the bands over the pixels with data, band by band (no float copy of the whole image)."""
    if f == 1:
        return rgb.astype(np.float32), valid
    c, h0, w0 = rgb.shape
    h, w = math.ceil(h0 / f) * f, math.ceil(w0 / f) * f
    q = np.zeros((h, w), np.uint8)
    q[:h0, :w0] = valid
    n = q.reshape(h // f, f, w // f, f).sum(axis=(1, 3), dtype=np.float64)
    out = np.empty((c, h // f, w // f), np.float32)
    for i in range(c):
        p = np.zeros((h, w), rgb.dtype)
        p[:h0, :w0] = rgb[i]
        out[i] = p.reshape(h // f, f, w // f, f).sum(axis=(1, 3), dtype=np.float64) / np.maximum(n, 1)
    return out, n > 0


def _stretch(x, valid, lo=None, hi=None):
    if lo is None:
        v = x[:, valid]
        lo, hi = np.percentile(v, 2, axis=1), np.percentile(v, 98, axis=1)
    y = np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1) ** 0.9
    img = np.moveaxis(y, 0, -1)
    a = np.dstack([img, valid.astype(np.float32)])
    return a, lo, hi


def _codes_rgba(d):
    lut = np.array([to_rgba(c) for c in PALETTE])
    a = lut[d]
    a[d == 8, 3] = 0.0
    return a


def zoom_box(sc, min_km=1.6, margin=0.3):
    """The part of the image around the EFFIS fire (the largest fresh burn of the labels), or around the largest scar."""
    px = sc["px"]
    src = None
    if sc.get("ref") is not None and (sc["ref"] == 1).any():
        src = sc["ref"] == 1
    elif np.isin(sc["pred"], BURN).any():
        src = np.isin(sc["pred"], BURN)
    H, W = sc["pred"].shape
    if src is None:
        return (0, 0, H, W)
    lab, n = ndimage.label(src, structure=np.ones((3, 3), int))
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    sl = ndimage.find_objects((lab == big).astype(int))[0]
    r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
    side = max(r1 - r0, c1 - c0) * (1 + 2 * margin)
    side = int(max(side, min_km * 1000 / px))
    rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
    r0, c0 = max(0, min(H - side, rc - side // 2)), max(0, min(W - side, cc - side // 2))
    return (int(r0), int(c0), int(min(H, r0 + side)), int(min(W, c0 + side)))


def _scalebar(ax, px_m, f, width_px, km=None, fs=7.5):
    span = width_px * px_m * f
    if km is None:
        km = [x for x in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10) if x * 1000 <= span / 4][-1]
    L = km * 1000 / (px_m * f)
    x0, y0 = width_px * 0.05, ax.get_ylim()[0] * 0.95
    ax.plot([x0, x0 + L], [y0, y0], color="white", lw=4, solid_capstyle="butt")
    ax.plot([x0, x0 + L], [y0, y0], color="black", lw=1.5, solid_capstyle="butt")
    ax.text(x0 + L / 2, y0 - ax.get_ylim()[0] * 0.02, f"{km:g} km", ha="center", va="bottom", fontsize=fs, color="white",
            fontweight="bold", path_effects=_halo())


def _halo():
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=2, foreground="black")]


def _outline(ax, mask, color, lw=0.9, extent=None):
    if mask.any():
        ax.contour(mask.astype(np.float32), levels=[0.5], colors=[color], linewidths=lw, antialiased=True)


def _views(sc, box, f_full):
    """Display arrays of the whole image (downsampled by f_full) and of the zoom box (full resolution, or halved
    when the box is large)."""
    out = {}
    r0, c0, r1, c1 = box
    fz = max(1, math.ceil(max(r1 - r0, c1 - c0) / 1400))
    for key, sl, f in (("full", (slice(None), slice(None)), f_full), ("zoom", (slice(r0, r1), slice(c0, c1)), fz)):
        v = {"f": f}
        valid = sc["valid"][sl]
        if sc.get("rgb") is not None:
            x, vv = _down_rgb(sc["rgb"][(slice(None),) + sl], valid, f)
            v["rgb_raw"], v["rgb_valid"] = x, vv
        pred = _display_codes(sc["pred"][sl], valid)
        v["pred"] = _down_codes(pred, f)
        if sc.get("ref") is not None:
            v["ref"] = _down_codes(_display_codes(sc["ref"][sl], valid, is_ref=True), f)
        if sc.get("scar_mask") is not None:
            v["keep"] = _down_any(sc["scar_mask"][sl], f)
        out[key] = v
    if sc.get("rgb") is not None:
        out["full"]["rgb"], lo, hi = _stretch(out["full"]["rgb_raw"], out["full"]["rgb_valid"])
        out["zoom"]["rgb"], _, _ = _stretch(out["zoom"]["rgb_raw"], out["zoom"]["rgb_valid"], lo, hi)
    return out


def _mpl_fonts():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONTS, "axes.unicode_minus": False})


def figure(sc, table, path, mmu_ha=3.0, agree=None, smalls=None, stats=None, dpi=130, header=True, numbers=True,
           jpeg=False):
    """The panels of one image: (a) the image, (b) the EFFIS-based reference, (c) the map of the flatsat, (d) the
    map's burns on the image, (e) the outlines of the burn scars of the GeoJSON; the whole image above, the fire below.
    header/numbers: the title lines above and the scores below (for the HTML report); without them, for the PDF."""
    _mpl_fonts()
    k = 1.0 if header else 1.3                              # type size: the PDF figure is printed smaller
    box = sc.get("zoom") or zoom_box(sc)
    H, W = sc["pred"].shape
    f_full = max(1, math.ceil(max(H, W) / 900))
    V = _views(sc, box, f_full)
    has_ref = sc.get("ref") is not None
    titles = ["(a) True colour, HEO L1C", "(b) EFFIS-based reference", "(c) Flatsat map, Myriad X",
              "(d) Flatsat burn on the image", f"(e) Burn scars ≥ {mmu_ha:g} ha (GeoJSON)"]
    if header:
        fig = plt.figure(figsize=(22, 12.6), facecolor="white")
        gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.44], hspace=0.10, wspace=0.04, left=0.03, right=0.985,
                              top=0.875, bottom=0.015)
        fire = sc.get("fire", sc["tag"])
        head = f"{fire}" + (f" ({sc['province']})" if sc.get("province") else "")
        fig.text(0.03, 0.978, head, fontsize=21, fontweight="bold", color="black", va="top")
        sub = [f"HEO image {sc['tag'].split('_')[0]}, {_when(sc['tag'])}"]
        if sc.get("effis_id"):
            sub.append(f"EFFIS fire {sc['effis_id']}, {sc.get('dates', '')}, {sc.get('effis_ha', '?')} ha in EFFIS")
        if sc.get("role"):
            sub.append(f"used in development: {sc['role']} set")
        ch = sc["chips"]
        sub.append(f"{len(ch)} chips of 4096 x 4096 px, {ch.seconds.sum():.0f} s on the Myriad X")
        fig.text(0.03, 0.938, "   |   ".join(sub), fontsize=11.5, color="#444444", va="top")
    else:
        fig = plt.figure(figsize=(22, 10.3), facecolor="white")
        gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.13], hspace=0.07, wspace=0.035, left=0.03, right=0.995,
                              top=0.955, bottom=0.005)
    for row, key in enumerate(("full", "zoom")):
        v = V[key]
        f = v["f"]
        axes = [fig.add_subplot(gs[row, i]) for i in range(5)]
        for i, ax in enumerate(axes):
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#808080"); s.set_linewidth(0.6)
            if row == 0:
                ax.set_title(titles[i], fontsize=13 * k, loc="left", color="black", pad=6)
        axes[0].set_ylabel("Whole scene" if key == "full" else "Around the EFFIS fire", fontsize=13 * k, labelpad=8)
        base = v.get("rgb")
        dim = None
        if base is not None:
            dim = base.copy()
            dim[..., :3] *= 0.7
        pm = v["pred"]
        fresh, old = pm == 1, pm == 2
        keep = v.get("keep")
        if keep is None:
            keep = fresh | old
        # (a) image
        if base is not None:
            axes[0].imshow(base, interpolation="lanczos" if key == "zoom" else "antialiased")
        else:
            _missing(axes[0], "image not available")
        # (b) reference
        if has_ref:
            axes[1].imshow(_codes_rgba(v["ref"]), interpolation="nearest")
        else:
            _missing(axes[1], "reference not available")
        # (c) flatsat map
        axes[2].imshow(_codes_rgba(pm), interpolation="nearest")
        if (pm == 7).any():
            _nomap_hatch(axes[2], pm == 7, 8 * k)
        # (d) the map's burns on the image, the reference burns as a line
        under = dim if dim is not None else _codes_rgba(np.where(pm < 6, 0, pm).astype(np.uint8))
        axes[3].imshow(under, interpolation="antialiased")
        ov = np.zeros(pm.shape + (4,))
        ov[fresh] = to_rgba(PALETTE[1], 0.6)
        ov[old] = to_rgba(PALETTE[2], 0.7)
        axes[3].imshow(ov, interpolation="nearest")
        if has_ref:
            rb = np.isin(v["ref"], BURN)
            _outline(axes[3], rb, "black", lw=2.2 if key == "zoom" else 1.3)
            _outline(axes[3], rb, REF_LINE, lw=1.1 if key == "zoom" else 0.7)
        # (e) the scars of the GeoJSON as outlines on the image
        axes[4].imshow(base if base is not None else under, interpolation="lanczos" if key == "zoom" else "antialiased")
        _outline(axes[4], keep, "black", lw=2.6 if key == "zoom" else 1.6)
        _outline(axes[4], fresh & keep, FRESH_LINE, lw=1.4 if key == "zoom" else 0.9)
        _outline(axes[4], old & keep, OLD_LINE, lw=1.4 if key == "zoom" else 0.9)
        for ax in axes:
            ax.set_xlim(-0.5, pm.shape[1] - 0.5); ax.set_ylim(pm.shape[0] - 0.5, -0.5)
            ax.set_aspect("equal")
        lead = axes[0] if base is not None else axes[2]
        _scalebar(lead, sc["px"], f, pm.shape[1], fs=8.5 * k)
        if key == "full":
            r0, c0, r1, c1 = box
            for ax, shown in zip(axes, (base is not None, has_ref, True, True, True)):
                if not shown:
                    continue
                for ec, lw, ls in (("black", 2.6, "-"), ("white", 1.4, "--")):
                    ax.add_patch(Rectangle((c0 / f - 0.5, r0 / f - 0.5), (c1 - c0) / f, (r1 - r0) / f, fill=False, ec=ec,
                                           lw=lw, ls=ls))
            label = f"{W * sc['px'] / 1000:.1f} × {H * sc['px'] / 1000:.1f} km"
        else:
            label = f"{(box[3] - box[1]) * sc['px'] / 1000:.1f} × {(box[2] - box[0]) * sc['px'] / 1000:.1f} km"
        lead.text(0.025, 0.975, label, transform=lead.transAxes, ha="left", va="top", fontsize=10 * k, color="white",
                  fontweight="bold", path_effects=_halo())
    if numbers:
        _legend_and_numbers(fig, gs, sc, table, agree, smalls, mmu_ha, stats)
    else:
        ax = fig.add_subplot(gs[2, :])
        ax.axis("off")
        ax.legend(handles=_legend_handles(mmu_ha), loc="center", ncol=6, frameon=False, fontsize=12 * k, handlelength=1.8,
                  columnspacing=1.8, labelspacing=0.5)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if jpeg:
        buf = io.BytesIO()
        fig.savefig(buf, dpi=dpi, facecolor="white", format="png")
        from PIL import Image as _PIL
        _PIL.open(buf).convert("RGB").save(path, "JPEG", quality=90, optimize=True)
    else:
        fig.savefig(path, dpi=dpi, facecolor="white")
    return fig


def _legend_handles(mmu_ha):
    hs = [Patch(fc=PALETTE[k], ec="#808080", lw=0.5, label=NAMES[c]) for k, c in enumerate(CLASSES)]
    hs += [Patch(fc="white", ec="#808080", lw=0.5, label="excluded edge band / outside scene"),
           Patch(fc=PALETTE[7], ec="#808080", hatch="////", lw=0.5, label="chip without map (no burn)"),
           Line2D([], [], color=REF_LINE, lw=2.2, path_effects=_halo(), label="reference burn outline (EFFIS)"),
           Line2D([], [], color=FRESH_LINE, lw=2.2, path_effects=_halo(), label=f"scar ≥ {mmu_ha:g} ha, fresh burn"),
           Line2D([], [], color=OLD_LINE, lw=2.2, path_effects=_halo(), label=f"scar ≥ {mmu_ha:g} ha, old burn")]
    return hs


def _missing(ax, text):
    ax.set_facecolor("#f5f5f5")
    ax.text(0.5, 0.5, text, ha="center", va="center", color="#707070", fontsize=11, transform=ax.transAxes)


def _nomap_hatch(ax, m, fs=8):
    ax.contourf(m.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    ys, xs = np.nonzero(m)
    ax.text(xs.mean(), ys.mean(), "no map:\nno burn found", ha="center", va="center", fontsize=fs, color="#333",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))


def _when(tag):
    t = tag.split("_", 1)[1]
    d = dt.datetime.strptime(t, "%Y%m%dT%H%M%S")
    return d.strftime("%d %b %Y, %H:%M UTC")


def _legend_and_numbers(fig, gs, sc, table, agree, smalls, mmu_ha, stats=None):
    ax = fig.add_subplot(gs[2, :2])
    ax.axis("off")
    hs = _legend_handles(mmu_ha)
    ax.legend(handles=hs, loc="upper left", ncol=3, frameon=False, fontsize=10.5, handlelength=1.6, columnspacing=1.4,
              labelspacing=0.7, bbox_to_anchor=(0.0, 0.97))
    ax2 = fig.add_subplot(gs[2, 2:])
    ax2.axis("off")
    ink, muted, mono = "black", "#555555", "DejaVu Sans Mono"
    cols = [0.36, 0.47, 0.60, 0.71]
    y, dy = 0.97, 0.125

    def put(x, text, **kw):
        ax2.text(x, y, text, transform=ax2.transAxes, va="top", fontsize=10.5, color=kw.pop("color", ink), **kw)
    if table is not None:
        put(0.0, "Against the EFFIS-based labels", fontweight="bold")
        for x, h in zip(cols, ("IoU", "precision", "recall", "F1")):
            put(x, h, color=muted)
        y -= dy
        for r in ("fresh burn", "old burn", "burn (fresh + old)"):
            put(0.0, r)
            for x, c in zip(cols, ("IoU", "precision", "recall", "F1")):
                val = table.loc[r, c]
                put(x, "–" if pd.isna(val) else f"{val:.2f}", family=mono,
                    fontweight="bold" if r.startswith("burn") else "normal")
            y -= dy
        b = table.loc["burn (fresh + old)"]
        put(0.0, "burnt area, flatsat / labels")
        put(cols[0], f"{b.map_ha:,.0f} ha / {b.ref_ha:,.0f} ha", family=mono)
        y -= dy
    if stats:
        put(0.0, "all six classes")
        put(cols[0], f"overall accuracy {stats['overall_accuracy']:.3f}, kappa {stats['kappa']:.3f}", family=mono)
        y -= dy
    if agree is not None and len(agree):
        same = (agree.same_class * agree.compared_px).sum() / max(agree.compared_px.sum(), 1)
        put(0.0, "Myriad X against the ground (CPU)")
        put(cols[0], f"{same:.3%} of pixels in the same class", family=mono)
        y -= dy
    if smalls:
        put(0.0, f"scars of at least {mmu_ha:g} ha")
        put(cols[0], f"{smalls.get('n_scars', 0)}  (+ {smalls['scars_below_mmu']} smaller, "
                     f"{smalls['area_below_mmu_ha']:.1f} ha, not in the GeoJSON)", family=mono)


# ---- summary figures ---------------------------------------------------------------------------------------------------
def timing_figure(run, path, budget_s=40.0, predicted_full_s=256 * 0.0465):
    """Seconds per chip on the Myriad X, image by image, against the budget agreed with Argotec."""
    ch = run["chips"].sort_values(["tag", "row", "col"]).reset_index(drop=True)
    tags = list(dict.fromkeys(ch.tag))
    x, pos = [], 0.0
    for t in tags:
        n = int((ch.tag == t).sum())
        x += [pos + i for i in range(n)]
        pos += n + 0.9
    x = np.array(x)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    full = (ch.share_with_data > 0.6).values
    ax.bar(x, ch.seconds, width=0.8, color=np.where(full, "#e4572e", "#f2a385"), edgecolor="none", zorder=2)
    for xi, s, m in zip(x, ch.seconds, ch["map"].notna()):
        ax.text(xi, s + 0.5, f"{s:.1f}", ha="center", va="bottom", fontsize=8.5, color="#1d2733")
        if not m:
            ax.text(xi, s / 2, "no burn,\nno map", ha="center", va="center", fontsize=7, color="#5f6a75")
    ax.axhline(budget_s, color="#1d2733", lw=1.2, ls="--", zorder=1)
    ax.axhline(predicted_full_s, color="#2e7bbf", lw=1.1, ls=":", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"r{r}c{c}" for r, c in zip(ch.row, ch.col)], fontsize=9, color="#5f6a75")
    for t in tags:
        xs = x[(ch.tag == t).values]
        ax.text(xs.mean(), -0.1, FIRES.get(t, {}).get("fire", t), transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=10.5, fontweight="bold", color="#1d2733")
    ax.set_ylabel("seconds per chip")
    ax.set_ylim(0, budget_s * 1.08)
    ax.set_xlim(x.min() - 0.7, x.max() + 0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eceef0", zorder=0)
    ax.legend(handles=[Patch(fc="#e4572e", label="chip mostly inside the image"),
                       Patch(fc="#f2a385", label="chip mostly outside (padding skipped)"),
                       Line2D([], [], color="#1d2733", lw=1.2, ls="--", label=f"budget agreed with Argotec, {budget_s:.0f} s"),
                       Line2D([], [], color="#2e7bbf", lw=1.1, ls=":",
                              label=f"network time predicted for a full chip, {predicted_full_s:.1f} s")],
              frameon=False, fontsize=9.5, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.01), handlelength=2.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    return fig


def iou_figure(per_scene, path):
    """IoU per class and image (against the labels)."""
    cls = ["fresh burn", "old burn", "burn (fresh + old)", "clear land", "cloud", "cloud shadow", "water"]
    names = list(per_scene)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    w = 0.8 / len(names)
    cols = ["#e4572e", "#7a2e12", "#2e7bbf", "#5d6d78", "#9bb7c9"]
    for j, n in enumerate(names):
        t = per_scene[n]
        vals = np.array([t.loc[c, "IoU"] if c in t.index else np.nan for c in cls], float)
        xs = np.arange(len(cls)) + (j - (len(names) - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, label=n, color=cols[j % len(cols)], zorder=2)
        for xi, v in zip(xs, vals):
            if np.isnan(v):
                ax.text(xi, 0.01, "–", ha="center", va="bottom", fontsize=8, color="#8a939c")
    ax.axvspan(-0.5, 2.5, color="#fbeee8", zorder=0)
    ax.set_xticks(range(len(cls)))
    ax.set_xticklabels(cls, fontsize=10)
    ax.set_xlim(-0.5, len(cls) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU against the EFFIS-based labels")
    ax.legend(frameon=False, ncol=len(names), fontsize=9.5, loc="lower left", bbox_to_anchor=(0.0, 1.01))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e8ea", zorder=1)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    return fig


def confusion_figure(cm, path, title, rows_name="labels", cols_name="flatsat map"):
    with np.errstate(invalid="ignore", divide="ignore"):
        share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(np.nan_to_num(share), cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if cm[i].sum():
                ax.text(j, i, f"{share[i, j]:.0%}" if share[i, j] >= 0.005 else "", ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.6 else "#1d2733")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels([NAMES[c] for c in CLASSES], rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels([NAMES[c] for c in CLASSES], fontsize=9)
    ax.set_xlabel(cols_name); ax.set_ylabel(rows_name)
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    return fig


# ---- the report --------------------------------------------------------------------------------------------------------
NICE = {"ref_ha": "labels, ha", "map_ha": "flatsat, ha", "tp": "true pos. px", "fp": "false pos. px", "fn": "false neg. px",
        "myriad_burn_px": "burn px, Myriad X", "ground_burn_px": "burn px, ground", "compared_px": "pixels compared",
        "same_class": "same class", "same_burn": "same burn / no burn", "myriad_seconds": "s, Myriad X",
        "ground_seconds": "s, ground (CPU)", "area_ha": "area, ha", "fresh_ha": "fresh, ha", "old_ha": "old, ha",
        "in_reference_burn": "inside the labels' burn", "seconds": "s", "share_with_data": "share with data",
        "burn_px": "burn px", "cloud_px": "cloud px", "shadow_px": "shadow px", "water_px": "water px",
        "map_written": "map written", "pixels_with_data": "pixels with data"}


def _img64(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _fmt_table(t, pct=(), dec2=(), ha=(), ints=(), deg=()):
    """A table as HTML: the columns formatted by kind, NaN as a dash, readable column names."""
    t = t.copy()
    for col in t.columns:
        c = col[-1] if isinstance(col, tuple) else col
        if c in pct:
            f = "{:.2%}"
        elif c in dec2:
            f = "{:.2f}"
        elif c in ha:
            f = "{:,.1f}"
        elif c in ints:
            f = "{:,.0f}"
        elif c in deg:
            f = "{:.4f}"
        else:
            continue
        t[col] = [("–" if pd.isna(x) else f.format(x)) for x in t[col]]
    if isinstance(t.columns, pd.MultiIndex):
        t.columns = pd.MultiIndex.from_tuples([tuple(a[:-1]) + (NICE.get(a[-1], a[-1]),) for a in t.columns])
    else:
        t.columns = [NICE.get(c, c) for c in t.columns]
    return t.to_html(classes="tbl", border=0, escape=True, index_names=False, na_rep="–")


CSS = """
:root{--ink:#1d2733;--muted:#5f6a75;--line:#e3e6ea;--accent:#e4572e;--bg:#fbfaf8}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1480px;margin:0 auto;padding:40px 28px 80px}h1{font-size:34px;margin:0 0 6px;letter-spacing:-.5px}
h2{font-size:23px;margin:52px 0 12px;padding-top:20px;border-top:1px solid var(--line)}h3{font-size:16.5px;margin:26px 0 8px}
.sub{color:var(--muted);font-size:15.5px;margin:0 0 20px}nav{display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 8px}
nav a{color:var(--ink);text-decoration:none;background:#fff;border:1px solid var(--line);border-radius:20px;padding:4px 14px;
font-size:13.5px}nav a:hover{border-color:var(--accent);color:var(--accent)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}.card b{display:block;font-size:25px;
letter-spacing:-.4px;line-height:1.25;white-space:nowrap}.card span{color:var(--muted);font-size:13px;line-height:1.3;
display:block;margin-top:4px}.note{background:#fff;border:1px solid var(--line);border-left:4px solid #5d6d78;padding:12px 16px;
border-radius:6px;margin:12px 0;font-size:14px}.note.warn{background:#fff8eb;border-left-color:#f59f00}
.note.info{border-left-color:#2e7bbf}img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff;
cursor:zoom-in;display:block}img.full{position:fixed;inset:0;width:100vw;height:100vh;max-width:none;object-fit:contain;
z-index:10;border:0;border-radius:0;cursor:zoom-out;background:rgba(255,255,255,.97)}
.tbl{border-collapse:collapse;font-size:13.5px;background:#fff;margin:8px 0 18px;min-width:40%;font-variant-numeric:tabular-nums}
.tbl th,.tbl td{padding:6px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.tbl th:first-child,.tbl td:first-child{text-align:left}.tbl thead th{background:#f3f4f6;font-weight:600}
.tbl tbody th{text-align:left;font-weight:600}.scroll{overflow-x:auto}code{background:#f1f2f4;padding:1px 5px;
border-radius:4px;font-size:13px}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}}.hint{color:var(--muted);font-size:13px;margin:6px 0 0}
footer{color:var(--muted);font-size:13px;margin-top:50px}
"""

JS = """<script>document.querySelectorAll('img').forEach(function(i){i.addEventListener('click',function(){
i.classList.toggle('full')})});document.addEventListener('keydown',function(e){if(e.key==='Escape'){
document.querySelectorAll('img.full').forEach(function(i){i.classList.remove('full')})}});</script>"""


def _anchor(text):
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


def html_report(path, run, cards, sections, summary_figs, overall_table, chips_table, notes, files, title=None,
                intro=None, explain=None):
    """One self-contained HTML file. cards: (value, label); notes: (kind, html) with kind '', 'info' or 'warn';
    summary_figs: (title, png) or a list of them, shown side by side; sections: dict(title, sub, png, tables)."""
    s = run["summary"]
    task = run.get("task")
    head = (f"Argotec task <code>{task}</code>" + (f" ({run['name']})" if run.get("name") else "") + ": "
            if task else f"Run <code>{s.get('run_id')}</code>: ")
    head += (f"application {s.get('version')} (package {s.get('package')}), model <code>{s.get('model')}</code> on the "
             f"{'Intel Myriad X' if s.get('device') == 'MYRIAD' else s.get('device')}, OpenVINO "
             f"{str(s.get('openvino', '')).split('-')[0]}" + (f", {run['started']:%d %B %Y}" if run.get("started") else ""))
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>{title or 'Flatsat test results'}</title><style>{CSS}</style></head><body><main>",
             f"<h1>{title or 'Burn-scar mapper on the flatsat'}</h1><p class='sub'>{head}</p>"]
    if sections:
        parts.append("<nav>" + "".join(f"<a href='#{_anchor(sec['title'])}'>{sec['title']}</a>" for sec in sections)
                     + "<a href='#chips'>Chips</a><a href='#files'>Files</a></nav>")
    if intro:
        parts.append(f"<p>{intro}</p>")
    parts.append("<div class='cards'>" + "".join(f"<div class='card'><b>{v}</b><span>{k}</span></div>" for v, k in cards)
                 + "</div>")
    for kind, text in notes:
        parts.append(f"<div class='note {kind}'>{text}</div>")
    parts.append("<h2 id='summary'>Summary</h2>")
    for item in summary_figs:
        if isinstance(item, list):
            parts.append("<div class='grid2'>" + "".join(f"<div><h3>{t}</h3><img src='{_img64(p)}' alt='{t}'></div>"
                                                         for t, p in item) + "</div>")
        else:
            t, p = item
            parts.append(f"<h3>{t}</h3><img src='{_img64(p)}' alt='{t}'>")
    if overall_table is not None:
        h, t = overall_table if isinstance(overall_table, tuple) else ("Per class, the four images together", overall_table)
        parts.append(f"<h3>{h}</h3><div class='scroll'>{t}</div>")
        if explain:
            parts.append(f"<p class='hint'>{explain}</p>")
    for sec in sections:
        parts.append(f"<h2 id='{_anchor(sec['title'])}'>{sec['title']}</h2>")
        if sec.get("sub"):
            parts.append(f"<p class='sub'>{sec['sub']}</p>")
        parts.append(f"<img src='{_img64(sec['png'])}' alt='{sec['title']}'><p class='hint'>Click a picture to see it "
                     f"full screen.</p>")
        for h, t in sec.get("tables", []):
            parts.append(f"<h3>{h}</h3><div class='scroll'>{t}</div>")
    parts.append("<h2 id='chips'>Chips</h2><div class='scroll'>" + chips_table + "</div>")
    if files:
        parts.append("<h2 id='files'>Files</h2><ul>" + "".join(f"<li><code>{f}</code>: {d}</li>" for f, d in files)
                     + "</ul>")
    parts.append("</main>" + JS + "</body></html>")
    Path(path).write_text("\n".join(parts))
    return Path(path)


# ---- the PDF report ----------------------------------------------------------------------------------------------------
# A formal report to share: title page, contents, summary table, set-up, on-board performance, consistency with the
# ground processing, agreement with the reference, one section per scene and the definitions. Needs reportlab.
TDP_MYRIAD_W = 1.5          # thermal design power of the Myriad X VPU given at its launch (Intel, 2017)
BOARD_W = (5.0, 10.0, 15.0)  # assumed average powers of the on-board computer for the energy estimate (not measured)
MIN_SHARE = 0.10            # an object counts as matched when at least this share of it is covered by the other map


def _stamp(line):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?", line)
    if not m:
        return None
    t = dt.datetime.fromisoformat(m.group(1))
    return t + dt.timedelta(seconds=float(m.group(2) or 0))


def run_timeline(run):
    """Start, model ready, end of the last chip and end of the process, from the log of the run."""
    t = {}
    for line in run["log"]:
        ts = _stamp(line)
        if ts is None:
            continue
        t.setdefault("first", ts)
        if "model " in line and " on " in line and "model" not in t:
            t["model"] = ts
        if " done in " in line:
            t["done"] = ts
        t["last"] = ts
    out = dict(t)
    if "first" in t and "model" in t:
        out["model_s"] = (t["model"] - t["first"]).total_seconds()
    return out


def chip_tiles(sc, tile=CHIP // 16):
    """Tiles of 256 x 256 pixels with data in each chip (those the application runs the network on), from the image."""
    out = {}
    valid = sc.get("valid")
    off = sc.get("offset", (0, 0))
    for c in sc["chips"].to_dict("records"):
        if valid is None:
            out[c["chip"]] = int(math.ceil((c.get("pixels_with_data") or 0) / tile ** 2))
            continue
        r0, c0 = int(c["row"]) * CHIP + off[0], int(c["col"]) * CHIP + off[1]
        reg = np.zeros((CHIP, CHIP), bool)
        rs, cs = max(0, -r0), max(0, -c0)
        h, w = min(CHIP - rs, valid.shape[0] - r0 - rs), min(CHIP - cs, valid.shape[1] - c0 - cs)
        if h > 0 and w > 0:
            reg[rs:rs + h, cs:cs + w] = valid[r0 + rs:r0 + rs + h, c0 + cs:c0 + cs + w]
        out[c["chip"]] = int(reg.reshape(CHIP // tile, tile, CHIP // tile, tile).any(axis=(1, 3)).sum())
    return out


def performance(run, SC, AGR=None):
    """One row per chip: time, data, tiles, outputs, and the ground run of the same chip."""
    rows = []
    for tag, sc in SC.items():
        tiles = chip_tiles(sc)
        ag = AGR.get(tag) if AGR else None
        for c in sc["chips"].to_dict("records"):
            m = c["map"]
            has = m is not None and not (isinstance(m, float) and np.isnan(m))
            r = dict(chip=c["chip"], tag=tag, fire=sc.get("fire", tag), rc=f"r{c['row']}c{c['col']}",
                     seconds=c["seconds"], share=c["share_with_data"], pixels=c["pixels_with_data"],
                     tiles=tiles.get(c["chip"]), map=has, map_kb=Path(m).stat().st_size / 1e3 if has else 0.0,
                     burn_px=c["burn_px"])
            if ag is not None and c["chip"] in ag.index:
                a = ag.loc[c["chip"]]
                r.update(ground_burn_px=a.ground_burn_px, same_class=a.same_class, ground_map=a.ground_map,
                         ground_seconds=a.ground_seconds, compared_px=a.compared_px)
            rows.append(r)
    p = pd.DataFrame(rows)
    p["ms_per_tile"] = p.seconds / p.tiles.where(p.tiles > 0) * 1e3
    return p


def time_fit(perf):
    """seconds = a + b * tiles over the chips: a the fixed cost of a chip, b the cost of a tile."""
    x, y = perf.tiles.to_numpy(float), perf.seconds.to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    b, a = np.polyfit(x[ok], y[ok], 1)
    r2 = 1 - ((y[ok] - (a + b * x[ok])) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
    return dict(a=a, b=b, r2=r2, full=a + b * 256)


def objects(sc, scar_table, mmu_ha=3.0, min_share=MIN_SHARE):
    """Object-level agreement: reference burns of at least mmu_ha found by the map, map scars on a reference burn, and
    the share of the EFFIS fire (the largest fresh burn of the reference) the map marks as burnt."""
    if sc.get("ref") is None:
        return None
    ref, pred, px = sc["ref"], sc["pred"], sc["px"]
    min_px = int(math.ceil(mmu_ha * 1e4 / px ** 2))
    mapped = np.isin(pred, BURN)
    lab, n = ndimage.label(np.isin(ref, BURN), structure=np.ones((3, 3), int))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    hit = np.bincount(lab.ravel(), weights=mapped.ravel(), minlength=n + 1)
    big = np.flatnonzero(size >= min_px)
    big = big[big > 0]
    out = dict(ref_n=int(len(big)), ref_found=int((hit[big] / size[big] >= min_share).sum()))
    lf, nf = ndimage.label(ref == 1, structure=np.ones((3, 3), int))
    if nf:
        k = int(np.argmax(np.bincount(lf.ravel())[1:]) + 1)
        m = lf == k
        out.update(fire_ha=float(m.sum() * px ** 2 / 1e4), fire_share=float(mapped[m].mean()))
    n_s = len(scar_table)
    on = int((scar_table.in_reference_burn >= min_share).sum()) if n_s and "in_reference_burn" in scar_table else 0
    out.update(scars=n_s, scars_on=on, scars_off=n_s - on)
    return out


def ground_differences(sc):
    """Where the flatsat and the ground maps differ: the share of the differing pixels next to a class boundary."""
    g = sc.get("ground")
    if g is None:
        return None
    p = sc["pred"]
    both = (p < 6) & (g < 6)
    diff = both & (p != g)
    edge = ndimage.maximum_filter(g, 3) != ndimage.minimum_filter(g, 3)
    return dict(pixels=int(both.sum()), differ=int(diff.sum()), on_edge=float((diff & edge).sum() / max(diff.sum(), 1)))


def inputs_identical(run, SC):
    """Chips whose input statistics (per band: minimum, percentiles, maximum, empty pixels) are the same on the flatsat
    and on the ground: (chips compared, chips identical)."""
    fl = {r["image"][5:]: r for r in run["summary"]["images"]}
    n = same = 0
    keys = ("min", "p1", "median", "p99", "max", "zero_px")
    for sc in SC.values():
        for chip, g in (sc.get("ground_recs") or {}).items():
            a, b = (fl.get(chip) or {}).get("band_stats"), (g or {}).get("band_stats")
            if not a or not b:
                continue
            n += 1
            same += int(len(a) == len(b) and all(x.get(k) == y.get(k) for x, y in zip(a, b) for k in keys))
    return n, same


def pdf_time_figure(perf, path, budget_s=40.0, predicted_full_s=None):
    _mpl_fonts()
    p = perf.reset_index(drop=True)
    tags = list(dict.fromkeys(p.tag))
    x, pos = [], 0.0
    for t in tags:
        n = int((p.tag == t).sum())
        x += [pos + i for i in range(n)]
        pos += n + 0.8
    x = np.array(x)
    fig, ax = plt.subplots(figsize=(6.7, 2.9))
    full = (p.share > 0.6).to_numpy()
    ax.bar(x, p.seconds, width=0.78, color=np.where(full, "#404040", "#a8a8a8"), edgecolor="none", zorder=2)
    for xi, s, m in zip(x, p.seconds, p["map"]):
        ax.text(xi, s + 0.5, f"{s:.1f}", ha="center", va="bottom", fontsize=6.5)
        if not m:
            ax.text(xi, 0.6, "no\nmap", ha="center", va="bottom", fontsize=5.5, color="#202020")
    ax.axhline(budget_s, color="black", lw=0.9, ls="--", zorder=1)
    if predicted_full_s:
        ax.axhline(predicted_full_s, color="black", lw=0.7, ls=":", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(p.rc, fontsize=6.5)
    for t in tags:
        xs = x[(p.tag == t).to_numpy()]
        ax.text(xs.mean(), -0.16, FIRES.get(t, {}).get("fire", t), transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=7.5)
    ax.set_ylabel("Processing time per chip (s)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0, budget_s * 1.12)
    ax.set_xlim(x.min() - 0.7, x.max() + 0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    hs = [Patch(fc="#404040", label="chip mostly inside the scene"),
          Patch(fc="#a8a8a8", label="chip mostly outside the scene"),
          Line2D([], [], color="black", lw=0.9, ls="--", label=f"budget per chip ({budget_s:.0f} s)")]
    if predicted_full_s:
        hs.append(Line2D([], [], color="black", lw=0.7, ls=":",
                         label=f"expected network time of a full chip ({predicted_full_s:.1f} s)"))
    ax.legend(handles=hs, frameon=False, fontsize=7, loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return path


def pdf_time_model_figure(perf, fit, path, tile_ms=None):
    _mpl_fonts()
    fig, ax = plt.subplots(figsize=(6.7, 2.8))
    marks = ["o", "s", "^", "D", "v", "P"]
    for k, (t, g) in enumerate(perf.groupby("tag", sort=False)):
        ax.scatter(g.tiles, g.seconds, s=22, marker=marks[k % len(marks)], facecolor="white", edgecolor="black",
                   lw=0.8, zorder=3, label=FIRES.get(t, {}).get("fire", t))
    xs = np.linspace(0, 256, 50)
    ax.plot(xs, fit["a"] + fit["b"] * xs, color="black", lw=0.9, zorder=2,
            label=f"fit: {fit['a']:.2f} s + {fit['b'] * 1e3:.1f} ms \u00d7 tiles  (R\u00b2 = {fit['r2']:.3f})")
    if tile_ms:
        ax.plot(xs, xs * tile_ms / 1e3, color="black", lw=0.7, ls=":", zorder=1,
                label=f"expected network time alone ({tile_ms:g} ms per tile)")
    ax.set_xlim(0, 260)
    ax.set_ylim(0, max(perf.seconds.max(), fit["full"]) * 1.15)
    ax.set_xlabel("Tiles of 256 \u00d7 256 pixels with data in the chip", fontsize=8)
    ax.set_ylabel("Processing time (s)", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return path


def pdf_confusion_figure(cm, path, rows_name, cols_name):
    _mpl_fonts()
    with np.errstate(invalid="ignore", divide="ignore"):
        share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.imshow(np.nan_to_num(share), cmap="Greys", vmin=0, vmax=1.15)
    for i in range(6):
        for j in range(6):
            if cm[i].sum() and share[i, j] >= 0.005:
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if share[i, j] > 0.55 else "black")
    names = [NAMES[c] for c in CLASSES]
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6.5)
    ax.set_yticklabels(names, fontsize=6.5)
    ax.set_xlabel(cols_name, fontsize=7.5); ax.set_ylabel(rows_name, fontsize=7.5)
    ax.tick_params(length=2)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return path


def _font_files():
    """Arial if installed, else Liberation Sans (Arial's metrics): {style: path}, or None for the built-in Helvetica."""
    names = {"Arial": dict(r=["Arial.ttf", "arial.ttf"], b=["Arial_Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"],
                           i=["Arial_Italic.ttf", "Arial Italic.ttf", "ariali.ttf"],
                           bi=["Arial_Bold_Italic.ttf", "Arial Bold Italic.ttf", "arialbi.ttf"]),
             "LiberationSans": dict(r=["LiberationSans-Regular.ttf"], b=["LiberationSans-Bold.ttf"],
                                    i=["LiberationSans-Italic.ttf"], bi=["LiberationSans-BoldItalic.ttf"])}
    dirs = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
            Path.home() / ".local/share/fonts", Path("C:/Windows/Fonts"), Path("/Library/Fonts"),
            Path("/System/Library/Fonts/Supplemental")]
    found = {}
    for d in dirs:
        if d.exists():
            for f in d.rglob("*.ttf"):
                found.setdefault(f.name, f)
    for fam, styles in names.items():
        got = {k: next((found[n] for n in v if n in found), None) for k, v in styles.items()}
        if all(got.values()):
            return fam, got
    return None, None


def _pdf_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.fonts import addMapping
    fam, files = _font_files()
    if fam is None:
        return dict(r="Helvetica", b="Helvetica-Bold", i="Helvetica-Oblique", bi="Helvetica-BoldOblique", ttf=False,
                    name="Helvetica")
    names = {}
    for k, f in files.items():
        nm = f"{fam}-{k}"
        try:
            pdfmetrics.getFont(nm)
        except KeyError:
            pdfmetrics.registerFont(TTFont(nm, str(f)))
        names[k] = nm
    addMapping(fam, 0, 0, names["r"]); addMapping(fam, 1, 0, names["b"])
    addMapping(fam, 0, 1, names["i"]); addMapping(fam, 1, 1, names["bi"])
    return dict(**names, ttf=True, name=fam)


def _logo(path_stem, height_cm, max_w=None):
    from reportlab.platypus import Image as RLImage
    from reportlab.lib.units import cm
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
        p = Path(str(path_stem) + ext)
        if p.exists():
            from PIL import Image as _PIL
            w, h = _PIL.open(p).size
            hh = height_cm * cm
            if max_w and hh * w / h > max_w:                 # wide logos: fit the width of their cell
                hh = max_w * h / w
            img = RLImage(str(p), width=hh * w / h, height=hh, mask="auto")
            return img, hh * w / h
    p = Path(str(path_stem) + ".svg")
    if p.exists():
        try:
            from svglib.svglib import svg2rlg
            d = svg2rlg(str(p))
            s = height_cm * cm / d.height
            d.width, d.height = d.width * s, d.height * s
            d.scale(s, s)
            return d, d.width
        except Exception:
            pass
    print(f"logo not found: {path_stem}.png/.jpg (or .svg with svglib installed)")
    return None, 0


def _fmt(x, d=1, unit=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "\u2013"
    return f"{x:,.{d}f}{unit}"


def _pc(x, d=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "\u2013"
    return f"{100 * x:.{d}f}%"


def _nw(n):
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    return words[n] if 0 <= n < len(words) else f"{n:,}"


def _sig(x, n=2):
    if not np.isfinite(x) or x <= 0:
        return "\u2013"
    d = n - 1 - int(math.floor(math.log10(x)))
    return f"{round(x, d):,.{max(d, 0)}f}"


def _long_date(d):
    return f"{d.day} {d:%B %Y}"


def pdf_report(path, meta, ctx):
    """The report as a PDF. meta: title, subtitle, author, email, affiliations, supervisors [(role, name, affiliation)],
    logos [path stems], date, version, hardware {board, accelerator}, budget_s, tile_ms, mmu_ha.
    ctx: the results of notebook 14 (run, SC, TAB, CM, OVR, FIRE, ALL, CM_ALL, OV_ALL, AGR, agree, CM_G, GJ, SCARS,
    SMALL, OUT)."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (BaseDocTemplate, Frame, Image as RLImage, KeepTogether, NextPageTemplate,
                                    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle, CondPageBreak)
    from reportlab.platypus.tableofcontents import TableOfContents

    F = _pdf_fonts()
    phi = "\u03a6" if F["ttf"] else "Phi"
    run, SC = ctx["run"], ctx["SC"]
    TAB, FIRE, OVR = ctx.get("TAB") or {}, ctx.get("FIRE") or {}, ctx.get("OVR") or {}
    AGR, SCARS, SMALL, GJ = ctx.get("AGR") or {}, ctx["SCARS"], ctx["SMALL"], ctx["GJ"]
    OUT = Path(ctx["OUT"])
    mmu = meta.get("mmu_ha", 3.0)
    budget = meta.get("budget_s", 40.0)
    tile_ms = meta.get("tile_ms")
    s = run["summary"]
    figdir = Path(path).parent / "pdf_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    tags = list(SC)
    names = {t: SC[t].get("fire", t) for t in tags}
    has_ref = any(SC[t].get("ref") is not None for t in tags)
    has_ground = any(SC[t].get("ground") is not None for t in tags)
    has_img = any(SC[t].get("rgb") is not None for t in tags)
    when = meta.get("date") or dt.date.today()
    if isinstance(when, str):
        when = dt.date.fromisoformat(when)

    # ---- numbers ------------------------------------------------------------------------------------------------
    perf = performance(run, SC, AGR)
    fit = time_fit(perf) if perf.tiles.notna().sum() >= 3 else None
    tl = run_timeline(run)
    ch = run["chips"]
    OBJ = {t: objects(SC[t], SCARS[t], mmu) for t in tags}
    GD = {t: ground_differences(SC[t]) for t in tags}
    n_in, n_same = inputs_identical(run, SC)
    byte_in = 7 * CHIP * CHIP * 2
    zips = sorted(Path(run["dir"], "received").rglob("*_burnscar.zip"))
    zip_kb = zips[0].stat().st_size / 1e3 if zips else None
    sum_kb = next(iter(Path(run["dir"], "received", "maps").glob("*_summary.json")), None)
    sum_kb = sum_kb.stat().st_size / 1e3 if sum_kb else None
    sc_rows = {}
    for t in tags:
        sc, p, c = SC[t], perf[perf.tag == t], ch[ch.tag == t]
        area = float(sc["valid"].sum()) * sc["px"] ** 2 / 1e6 if sc.get("valid") is not None else np.nan
        px_data = c.pixels_with_data.sum()
        cls = {k: c[f"{k}_px"].sum() / px_data if px_data else np.nan for k in CLASSES}
        gj = OUT / "polygons" / f"{t}_burn_scars.geojson"
        st = SCARS[t]
        sc_rows[t] = dict(
            area=area, seconds=p.seconds.sum(), slowest=p.seconds.max(), tiles=p.tiles.sum(),
            ms_tile=p.seconds.sum() / p.tiles.sum() * 1e3 if p.tiles.sum() else np.nan,
            thr=area / p.seconds.sum() if p.seconds.sum() else np.nan, mb_in=len(p) * byte_in / 1e6,
            kb_maps=p.map_kb.sum(), kb_geojson=gj.stat().st_size / 1e3 if gj.exists() else np.nan,
            burn_ha=float(c.fresh_ha.sum() + c.old_ha.sum()), cls=cls, n_chips=len(p), n_maps=int(p["map"].sum()),
            scars=SMALL[t]["n_scars"], polys=len(GJ[t]["features"]), scar_ha=st.area_ha.sum() if len(st) else 0.0,
            scar_max=st.area_ha.max() if len(st) else np.nan, scar_med=st.area_ha.median() if len(st) else np.nan,
            small_n=SMALL[t]["scars_below_mmu"], small_ha=SMALL[t]["area_below_mmu_ha"])
    T = dict(area=sum(sc_rows[t]["area"] for t in tags), seconds=perf.seconds.sum(), slowest=perf.seconds.max(),
             tiles=perf.tiles.sum(), mb_in=len(perf) * byte_in / 1e6, kb_maps=perf.map_kb.sum(),
             kb_geojson=sum(sc_rows[t]["kb_geojson"] for t in tags if np.isfinite(sc_rows[t]["kb_geojson"])),
             burn_ha=float(ch.fresh_ha.sum() + ch.old_ha.sum()), n_chips=len(perf), n_maps=int(perf["map"].sum()),
             scars=sum(SMALL[t]["n_scars"] for t in tags), polys=sum(len(GJ[t]["features"]) for t in tags),
             small_n=sum(SMALL[t]["scars_below_mmu"] for t in tags),
             small_ha=sum(SMALL[t]["area_below_mmu_ha"] for t in tags))
    T["ms_tile"] = T["seconds"] / T["tiles"] * 1e3 if T["tiles"] else np.nan
    T["thr"] = T["area"] / T["seconds"]
    allscars = pd.concat([SCARS[t] for t in tags if len(SCARS[t])]) if any(len(SCARS[t]) for t in tags) else None
    T["scar_ha"] = allscars.area_ha.sum() if allscars is not None else 0.0
    T["scar_max"] = allscars.area_ha.max() if allscars is not None else np.nan
    T["scar_med"] = allscars.area_ha.median() if allscars is not None else np.nan
    pxd = ch.pixels_with_data.sum()
    T["cls"] = {k: ch[f"{k}_px"].sum() / pxd for k in CLASSES}
    burn_all = ctx["ALL"].loc["burn (fresh + old)"] if has_ref and ctx.get("ALL") is not None else None
    if has_ground:
        ag = pd.concat([a for a in AGR.values() if a is not None])
        same_all = (ag.same_class * ag.compared_px).sum() / ag.compared_px.sum()
        g_burn = ag.ground_burn_px.sum()
        burn_diff_all = (ag.myriad_burn_px.sum() - g_burn) / g_burn if g_burn else np.nan
    fit_txt = None

    # ---- figures --------------------------------------------------------------------------------------------------
    f_time = pdf_time_figure(perf, figdir / "time_per_chip.png", budget,
                             predicted_full_s=256 * tile_ms / 1e3 if tile_ms else None)
    f_model = pdf_time_model_figure(perf, fit, figdir / "time_model.png", tile_ms) if fit else None
    f_cm_ref = pdf_confusion_figure(ctx["CM_ALL"], figdir / "confusion_reference.png", "EFFIS-based reference",
                                    "flatsat map") if has_ref else None
    f_cm_gnd = pdf_confusion_figure(ctx["CM_G"], figdir / "confusion_ground.png", "ground processing (CPU)",
                                    "flatsat processing (Myriad X)") if has_ground else None
    f_scene = {}
    for t in tags:
        f_scene[t] = figdir / f"panels_{t}.jpg"
        figure(SC[t], TAB.get(t), f_scene[t], mmu, header=False, numbers=False, dpi=150, jpeg=True)
        plt.close("all")

    # ---- styles -----------------------------------------------------------------------------------------------------
    R, B, I = F["r"], F["b"], F["i"]
    st = {
        "body": ParagraphStyle("body", fontName=R, fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=6),
        "bullet": ParagraphStyle("bullet", fontName=R, fontSize=10, leading=14, alignment=TA_LEFT, leftIndent=12,
                                 bulletIndent=2, spaceAfter=3),
        "h1": ParagraphStyle("h1", fontName=B, fontSize=14, leading=18, spaceBefore=14, spaceAfter=8, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName=B, fontSize=11, leading=14, spaceBefore=10, spaceAfter=4, keepWithNext=1),
        "cap": ParagraphStyle("cap", fontName=R, fontSize=8.5, leading=11, alignment=TA_JUSTIFY, spaceBefore=4,
                              spaceAfter=10),
        "cell": ParagraphStyle("cell", fontName=R, fontSize=8, leading=9.6),
        "cellb": ParagraphStyle("cellb", fontName=B, fontSize=8, leading=9.6),
        "cellr": ParagraphStyle("cellr", fontName=R, fontSize=8, leading=9.6, alignment=2),
        "cellbr": ParagraphStyle("cellbr", fontName=B, fontSize=8, leading=9.6, alignment=2),
        "small": ParagraphStyle("small", fontName=R, fontSize=8.5, leading=11),
        "ref": ParagraphStyle("ref", fontName=R, fontSize=8.5, leading=11, leftIndent=16, firstLineIndent=-16,
                              spaceAfter=3),
    }
    W_P = A4[0] - 4.4 * cm
    W_L = landscape(A4)[0] - 3.6 * cm
    counters = dict(fig=0, tab=0)

    def P(text, style="body"):
        return Paragraph(text, st[style])

    def H1(text):
        return Paragraph(text, st["h1"])

    def H2(text):
        return Paragraph(text, st["h2"])

    def caption(kind, text):
        counters[kind] += 1
        label = "Figure" if kind == "fig" else "Table"
        return Paragraph(f"<font name='{B}'>{label} {counters[kind]}.</font> {text}", st["cap"]), counters[kind]

    def table(rows, widths, head=1, groups=(), right_from=1, bold_rows=(), pad=1.6):
        data = []
        for i, r in enumerate(rows):
            out = []
            for j, v in enumerate(r):
                if isinstance(v, str):
                    is_head = i < head
                    if i in groups:
                        sty = "cellb"
                    elif is_head:
                        sty = "cellbr" if j >= right_from else "cellb"
                    elif i in bold_rows:
                        sty = "cellbr" if j >= right_from else "cellb"
                    else:
                        sty = "cellr" if j >= right_from else "cell"
                    out.append(Paragraph(v, st[sty]))
                else:
                    out.append(v)
            data.append(out)
        t = Table(data, colWidths=widths, repeatRows=head, hAlign="LEFT")
        sty = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), pad),
               ("BOTTOMPADDING", (0, 0), (-1, -1), pad), ("LEFTPADDING", (0, 0), (-1, -1), 3),
               ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black),
               ("LINEBELOW", (0, head - 1), (-1, head - 1), 0.5, colors.black),
               ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black)]
        for g in groups:
            sty += [("SPAN", (0, g), (-1, g)), ("TOPPADDING", (0, g), (-1, g), pad + 3),
                    ("LINEBELOW", (0, g), (-1, g), 0.3, colors.HexColor("#808080"))]
        t.setStyle(TableStyle(sty))
        return t

    def img(p, width):
        from PIL import Image as _PIL
        w, h = _PIL.open(p).size
        return RLImage(str(p), width=width, height=width * h / w)

    # ---- document ------------------------------------------------------------------------------------------------
    running = meta.get("running_title", "Burn-scar mapping for IRIDE \u2013 flatsat test report")

    class Numbered(rl_canvas.Canvas):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._saved)
            for state in self._saved:
                self.__dict__.update(state)
                if self._pageNumber > 1:
                    w, h = self._pagesize
                    self.setFont(R, 8)
                    self.setFillColor(colors.HexColor("#404040"))
                    self.drawCentredString(w / 2, 1.2 * cm, f"Page {self._pageNumber} of {n}")
                super().showPage()
            super().save()

    def header(canv, doc):
        canv.saveState()
        w, h = canv._pagesize
        left = 2.2 * cm if w < h else 1.8 * cm
        canv.setFont(R, 8)
        canv.setFillColor(colors.HexColor("#404040"))
        canv.drawString(left, h - 1.25 * cm, running)
        canv.drawRightString(w - left, h - 1.25 * cm, meta.get("author", ""))
        canv.setStrokeColor(colors.HexColor("#808080"))
        canv.setLineWidth(0.4)
        canv.line(left, h - 1.4 * cm, w - left, h - 1.4 * cm)
        canv.restoreState()

    class Doc(BaseDocTemplate):
        def afterFlowable(self, f):
            if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
                level = 0 if f.style.name == "h1" else 1
                key = f"h{id(f)}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(f.getPlainText(), key, level=level, closed=level > 0)
                self.notify("TOCEntry", (level, f.getPlainText(), self.page, key))

    doc = Doc(str(path), pagesize=A4, title=meta.get("title", ""), author=meta.get("author", ""),
              subject=meta.get("subtitle", ""), leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.2 * cm,
              bottomMargin=2.0 * cm)
    pw, ph = A4
    lw, lh = landscape(A4)
    doc.addPageTemplates([
        PageTemplate("title", [Frame(2.2 * cm, 2.0 * cm, pw - 4.4 * cm, ph - 4.0 * cm, id="t")], pagesize=A4),
        PageTemplate("body", [Frame(2.2 * cm, 2.0 * cm, pw - 4.4 * cm, ph - 4.2 * cm, id="b")], onPage=header,
                     pagesize=A4),
        PageTemplate("land", [Frame(1.8 * cm, 1.7 * cm, lw - 3.6 * cm, lh - 3.6 * cm, id="l")], onPage=header,
                     pagesize=landscape(A4))])
    S = []

    # ---- title page ------------------------------------------------------------------------------------------------
    n_logo = max(len(meta.get("logos", [])), 1)
    logos = [_logo(p, meta.get("logo_cm", 1.7), W_P / n_logo - 0.6 * cm) for p in meta.get("logos", [])]
    logos = [lg for lg in logos if lg[0] is not None]
    if logos:
        cw = W_P / len(logos)
        row = Table([[lg[0] for lg in logos]], colWidths=[cw] * len(logos), hAlign="CENTER")
        al = ["LEFT"] + ["CENTER"] * (len(logos) - 2) + ["RIGHT"] if len(logos) > 1 else ["CENTER"]
        row.setStyle(TableStyle([("ALIGN", (i, 0), (i, 0), a) for i, a in enumerate(al)] +
                                [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                 ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        S += [row]
    S += [Spacer(1, 4.2 * cm)]
    S += [Paragraph(meta.get("title", ""), ParagraphStyle("tt", fontName=B, fontSize=22, leading=27, spaceAfter=10))]
    if meta.get("subtitle"):
        S += [Paragraph(meta["subtitle"], ParagraphStyle("ts", fontName=R, fontSize=13, leading=17, spaceAfter=6))]
    S += [Paragraph(meta.get("doc_type", "Test report"),
                    ParagraphStyle("td", fontName=R, fontSize=11, leading=14, textColor=colors.HexColor("#505050"))),
          Spacer(1, 2.2 * cm)]
    S += [Paragraph(meta.get("author", ""), ParagraphStyle("ta", fontName=B, fontSize=13, leading=17, spaceAfter=3))]
    for a in meta.get("affiliations", []):
        S += [Paragraph(a, ParagraphStyle("taf", fontName=R, fontSize=10.5, leading=14))]
    if meta.get("email"):
        S += [Paragraph(meta["email"], ParagraphStyle("tem", fontName=R, fontSize=10, leading=14,
                                                     textColor=colors.HexColor("#404040"), spaceBefore=2))]
    S += [Spacer(1, 1.4 * cm),
          Paragraph("Supervision", ParagraphStyle("tsv", fontName=B, fontSize=10.5, leading=14, spaceAfter=4))]
    sup = [[Paragraph(n, st["small"]), Paragraph(r, st["small"]), Paragraph(a.replace("\u03a6", phi), st["small"])]
           for r, n, a in meta.get("supervisors", [])]
    if sup:
        ts = Table(sup, colWidths=[4.2 * cm, 3.6 * cm, W_P - 7.8 * cm], hAlign="LEFT")
        ts.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        S += [ts]
    S += [Spacer(1, 2.4 * cm)]
    info = [["Date", _long_date(when)], ["Version", meta.get("version", "1.0")],
            ["Test", f"Argotec flatsat, {_long_date(tl['first'].date()) if tl.get('first') else ''}"
                     + (f", task {run['task']}" if run.get("task") else "")]]
    ti = Table([[Paragraph(a, st["small"]), Paragraph(b, st["small"])] for a, b in info],
               colWidths=[2.2 * cm, W_P - 2.2 * cm], hAlign="LEFT")
    ti.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1.2),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2), ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.black)]))
    S += [ti, NextPageTemplate("body"), PageBreak()]

    # ---- contents ----------------------------------------------------------------------------------------------------
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc0", fontName=B, fontSize=10, leading=15, leftIndent=0, firstLineIndent=0),
                       ParagraphStyle("toc1", fontName=R, fontSize=9.5, leading=13, leftIndent=14, firstLineIndent=0)]
    toc.dotsMinLevel = 0
    S += [Paragraph("Contents", st["h1"].clone("hc")), Spacer(1, 4), toc, PageBreak()]

    # ---- 1 summary ------------------------------------------------------------------------------------------------------
    test_day = _long_date(tl["first"].date()) if tl.get("first") else ""
    S += [H1("1  Summary")]
    S += [P(f"This report presents the results of the flatsat test of the burn-scar mapping application developed for "
            f"IRIDE HEO imagery. On {test_day}, Argotec executed version {s.get('version')} of "
            f"the application (package {s.get('package')}) on the Intel Myriad X vision processing unit of its flatsat. "
            f"The input consisted of {_nw(len(tags))} HEO L1C scenes of wildfires that occurred in Italy in summer 2026, cut "
            f"into {len(perf)} chips of 4096 \u00d7 4096 pixels in the layout used on the flatsat. The class maps returned by "
            f"Argotec were mosaicked for each scene"
            + (", compared with an EFFIS-based reference" if has_ref else "")
            + (" and with the same application executed on the ground" if has_ground else "")
            + ", and converted into burn-scar polygons.")]
    S += [P("The main results are the following.")]
    bl = []
    per_scene = [sc_rows[t]["seconds"] for t in tags]
    bl.append(f"The application ran on the Myriad X and processed the {len(perf)} chips in {T['seconds']:.1f} s "
              f"({s.get('seconds', T['seconds']):.1f} s including start-up), that is "
              f"{min(per_scene):.1f}\u2013{max(per_scene):.1f} s per scene. The slowest chip took {T['slowest']:.1f} s, "
              f"{T['slowest'] / budget:.0%} of the {budget:.0f} s budget per chip.")
    if fit:
        bl.append(f"The processing time of a chip is described by a fixed cost of {fit['a']:.1f} s plus "
                  f"{fit['b'] * 1e3:.0f} ms per 256 \u00d7 256 tile with data (R\u00b2 = {fit['r2']:.2f}). The throughput "
                  f"is {T['thr']:.1f} km\u00b2 of imaged area per second.")
    if zip_kb:
        bl.append(f"The products returned for the {_nw(len(tags))} scenes total {zip_kb / 1e3:.2f} MB, against "
                  f"{T['mb_in'] / 1e3:.2f} GB of input image data, a reduction by a factor of about "
                  f"{_sig(T['mb_in'] * 1e3 / zip_kb)}.")
    if has_ground:
        same_in = (f"identical for all {n_in} chips" if n_in and n_same == n_in else
                   f"identical for {n_same} of the {n_in} chips")
        bl.append(f"The flatsat maps agree with the maps of the same application executed on the ground (CPU) on "
                  f"{same_all:.2%} of the pixels; the input statistics recorded on the flatsat and on the ground are "
                  f"{same_in}.")
    if burn_all is not None:
        nf = sum(1 for t in tags if OBJ[t] and OBJ[t].get("fire_share", 0) >= 0.5)
        fires = (f"All {_nw(len(tags))} EFFIS fires are" if nf == len(tags) else
                 f"{_nw(nf).capitalize()} of the {_nw(len(tags))} EFFIS fires are" if nf != 1 else
                 f"One of the {_nw(len(tags))} EFFIS fires is")
        txt = (f"Against the EFFIS-based reference, the burn class (fresh and old) reaches a recall of "
               f"{burn_all.recall:.2f} and a precision of {burn_all.precision:.2f} (F1 score {burn_all.F1:.2f}, IoU "
               f"{burn_all.IoU:.2f}). {fires} mapped as burn over at least half of their area.")
        ratio = burn_all.map_ha / burn_all.ref_ha if burn_all.ref_ha else np.nan
        if np.isfinite(ratio) and ratio > 1.2:
            txt += (f" The mapped burnt area is {ratio:.1f} times the reference area; the excess lies outside the EFFIS "
                    f"perimeters.")
        bl.append(txt)
    bl.append(f"{T['scars']} burn scars of at least {mmu:g} ha, with a total area of {T['scar_ha']:,.0f} ha, were "
              f"delivered as {T['polys']} polygons in GeoJSON format.")
    if run.get("crash"):
        bl.append("After writing its outputs, the process terminated abnormally at shutdown (Section 3.5). The outputs "
                  "were complete; the exit status was not zero.")
    S += [Paragraph(b, st["bullet"], bulletText="\u2022") for b in bl]
    S += [P("Table 1 summarises the results for each scene.")]

    # table 1
    def row(label, key=None, fmt=None, total=None):
        vals = [fmt(t) for t in tags]
        return [label] + vals + [total if total is not None else "\u2013"]
    cols = [5.0 * cm] + [2.35 * cm] * len(tags) + [W_P - 5.0 * cm - 2.35 * cm * len(tags)]
    if cols[-1] < 1.8 * cm:
        cols = [4.4 * cm] + [(W_P - 6.4 * cm) / len(tags)] * len(tags) + [2.0 * cm]
    rows = [[""] + [names[t] for t in tags] + ["All scenes"]]
    groups = []

    def group(text):
        groups.append(len(rows))
        rows.append([text] + [""] * (len(tags) + 1))
    group("Scene")
    rows.append(row("Province", fmt=lambda t: SC[t].get("province", "\u2013")))
    rows.append(row("HEO satellite", fmt=lambda t: t.split("_")[0]))
    rows.append(row("Acquisition, 2026 (UTC)", fmt=lambda t: _when(t).replace(" UTC", "").replace(",", "")
                    .replace(" 2026", ",")))
    rows.append(row("EFFIS fire ID", fmt=lambda t: str(SC[t].get("effis_id", "\u2013"))))
    rows.append(row("EFFIS fire dates", fmt=lambda t: SC[t].get("dates", "\u2013").replace(" 2026", "").replace("-", "\u2013")))
    rows.append(row("EFFIS burnt area (ha)", fmt=lambda t: _fmt(SC[t].get("effis_ha"), 0),
                    total=_fmt(sum(SC[t].get("effis_ha", 0) for t in tags), 0)))
    rows.append(row("Scene size (pixels)", fmt=lambda t: f"{SC[t]['shape'][0]:,} \u00d7 {SC[t]['shape'][1]:,}"))
    rows.append(row("Area with data (km\u00b2)", fmt=lambda t: _fmt(sc_rows[t]["area"], 1), total=_fmt(T["area"], 1)))
    rows.append(row("Chips processed / maps written", fmt=lambda t: f"{sc_rows[t]['n_chips']} / {sc_rows[t]['n_maps']}",
                    total=f"{T['n_chips']} / {T['n_maps']}"))
    group("Flatsat processing (Intel Myriad X)")
    rows.append(row("Processing time (s)", fmt=lambda t: _fmt(sc_rows[t]["seconds"], 1), total=_fmt(T["seconds"], 1)))
    rows.append(row("Slowest chip (s)", fmt=lambda t: _fmt(sc_rows[t]["slowest"], 1), total=_fmt(T["slowest"], 1)))
    rows.append(row(f"Slowest chip, share of {budget:.0f} s budget", fmt=lambda t: _pc(sc_rows[t]["slowest"] / budget),
                    total=_pc(T["slowest"] / budget)))
    rows.append(row("Tiles with data (256 \u00d7 256 px)", fmt=lambda t: _fmt(sc_rows[t]["tiles"], 0),
                    total=_fmt(T["tiles"], 0)))
    rows.append(row("Time per tile with data, all included (ms)", fmt=lambda t: _fmt(sc_rows[t]["ms_tile"], 0),
                    total=_fmt(T["ms_tile"], 0)))
    rows.append(row("Throughput (km\u00b2/s)", fmt=lambda t: _fmt(sc_rows[t]["thr"], 2),
                    total=_fmt(T["thr"], 2)))
    rows.append(row("Input image data, 7 bands (MB)", fmt=lambda t: _fmt(sc_rows[t]["mb_in"], 0),
                    total=_fmt(T["mb_in"], 0)))
    rows.append(row("Output class maps (kB)", fmt=lambda t: _fmt(sc_rows[t]["kb_maps"], 0), total=_fmt(T["kb_maps"], 0)))
    rows.append(row("Data reduction, input / output", fmt=lambda t: _fmt(sc_rows[t]["mb_in"] * 1e3 / sc_rows[t]["kb_maps"], 0)
                    if sc_rows[t]["kb_maps"] else "\u2013", total=_fmt(T["mb_in"] * 1e3 / T["kb_maps"], 0)))
    group("Content of the flatsat map (share of the area with data)")
    for k, lab in (("fresh", "Fresh burn"), ("old", "Old burn"), ("cloud", "Cloud"), ("shadow", "Cloud shadow"),
                   ("water", "Water")):
        rows.append(row(lab, fmt=lambda t, k=k: _pc(sc_rows[t]["cls"][k], 2), total=_pc(T["cls"][k], 2)))
    rows.append(row("Burnt area, fresh and old (ha)", fmt=lambda t: _fmt(sc_rows[t]["burn_ha"], 1),
                    total=_fmt(T["burn_ha"], 1)))
    group(f"Burn scars (minimum mapping unit {mmu:g} ha)")
    rows.append(row("Burn scars", fmt=lambda t: str(sc_rows[t]["scars"]), total=str(T["scars"])))
    rows.append(row("Polygons in the GeoJSON", fmt=lambda t: str(sc_rows[t]["polys"]), total=str(T["polys"])))
    rows.append(row("Total area of the scars (ha)", fmt=lambda t: _fmt(sc_rows[t]["scar_ha"], 1), total=_fmt(T["scar_ha"], 1)))
    rows.append(row("Largest scar (ha)", fmt=lambda t: _fmt(sc_rows[t]["scar_max"], 1), total=_fmt(T["scar_max"], 1)))
    rows.append(row("Median scar (ha)", fmt=lambda t: _fmt(sc_rows[t]["scar_med"], 1), total=_fmt(T["scar_med"], 1)))
    rows.append(row(f"Burn groups below {mmu:g} ha (number / ha)",
                    fmt=lambda t: f"{sc_rows[t]['small_n']} / {sc_rows[t]['small_ha']:.1f}",
                    total=f"{T['small_n']} / {T['small_ha']:.1f}"))
    if has_ref:
        group("Agreement with the EFFIS-based reference (burn: fresh and old)")
        bt = {t: TAB[t].loc["burn (fresh + old)"] for t in tags if t in TAB}
        for lab, k in (("Recall", "recall"), ("Precision", "precision"), ("F1 score", "F1"), ("IoU", "IoU")):
            rows.append(row(lab, fmt=lambda t, k=k: _fmt(bt[t][k], 2) if t in bt else "\u2013",
                            total=_fmt(burn_all[k], 2)))
        rows.append(row("EFFIS fire area mapped as burn", fmt=lambda t: _pc(OBJ[t].get("fire_share")) if OBJ[t] else "\u2013"))
        rows.append(row(f"Reference burns \u2265 {mmu:g} ha detected",
                        fmt=lambda t: f"{OBJ[t]['ref_found']} of {OBJ[t]['ref_n']}" if OBJ[t] else "\u2013",
                        total=f"{sum(OBJ[t]['ref_found'] for t in tags if OBJ[t])} of "
                              f"{sum(OBJ[t]['ref_n'] for t in tags if OBJ[t])}"))
        rows.append(row("Scars on a reference burn",
                        fmt=lambda t: f"{OBJ[t]['scars_on']} of {OBJ[t]['scars']}" if OBJ[t] else "\u2013",
                        total=f"{sum(OBJ[t]['scars_on'] for t in tags if OBJ[t])} of "
                              f"{sum(OBJ[t]['scars'] for t in tags if OBJ[t])}"))
        rows.append(row("Overall accuracy, six classes", fmt=lambda t: _fmt(OVR[t]["overall_accuracy"], 3) if t in OVR else
                        "\u2013", total=_fmt(ctx["OV_ALL"]["overall_accuracy"], 3)))
        rows.append(row("Cohen's kappa, six classes", fmt=lambda t: _fmt(OVR[t]["kappa"], 3) if t in OVR else "\u2013",
                        total=_fmt(ctx["OV_ALL"]["kappa"], 3)))
    if has_ground:
        group("Flatsat against ground processing (CPU)")

        def same_t(t):
            a = AGR.get(t)
            return _pc((a.same_class * a.compared_px).sum() / a.compared_px.sum(), 2) if a is not None else "\u2013"

        def bd(t):
            a = AGR.get(t)
            if a is None or not a.ground_burn_px.sum():
                return "\u2013"
            return f"{(a.myriad_burn_px.sum() - a.ground_burn_px.sum()) / a.ground_burn_px.sum():+.1%}"
        rows.append(row("Pixels in the same class", fmt=same_t, total=_pc(same_all, 2)))
        rows.append(row("Burn pixels, flatsat relative to ground", fmt=bd, total=f"{burn_diff_all:+.1%}"))
    t1 = table(rows, cols, groups=groups, pad=1.1)
    c1, _ = caption("tab", "Results per scene. Times are those reported by the application for each chip on the "
                           "flatsat; tiles with data are counted from the scene; input image data are the seven 16-bit "
                           "bands of the chips; the shares of the map content are computed by the application over the "
                           "pixels with data. Reference scores exclude the 10 m edge band around reference burns.")
    S += [CondPageBreak(19 * cm), KeepTogether([c1, t1])]

    # ---- 2 test set-up ---------------------------------------------------------------------------------------------------
    hw = meta.get("hardware", {})
    S += [CondPageBreak(9 * cm), H1("2  Test set-up"), H2("2.1  Flatsat computer and software")]
    S += [P(f"The test was executed by Argotec on its flatsat in the ArgOS environment. The application ran in a "
            f"container with Python {s.get('python', '')}, NumPy {s.get('numpy', '')} and {s.get('geotiff_library', '')} "
            f"for GeoTIFF access, and performed inference with OpenVINO {str(s.get('openvino', '')).split('-')[0]} on the "
            f"Myriad X (MYRIAD plugin). Table 2 lists the configuration.")]
    cfg = [["Item", "Configuration"],
           ["Flatsat computer", hw.get("board", "\u2013")],
           ["Accelerator", hw.get("accelerator", "Intel Movidius Myriad X VPU")],
           ["Inference runtime", f"OpenVINO {str(s.get('openvino', '')).split('-')[0]}, MYRIAD plugin"],
           ["Application", f"Burn-scar mapper {s.get('version', '')}, package {s.get('package', '')}"],
           ["Model", f"{str(s.get('model', '')).replace('.xml', '')} (OpenVINO IR, FP16); input 7 \u00d7 256 \u00d7 256"],
           ["Execution", f"asynchronous inference, {s.get('requests_in_flight', '')} requests in flight; tiles without data "
                         f"skipped; GDAL cache {s.get('gdal_cachemax_mb', '')} MB"],
           ["Input conversion", str(s.get("conversion", "")).replace("HEO L1C value / 4094 = reflectance, as in training",
                                                                     "HEO L1C value / 4094 = reflectance")],
           ["Output", f"class map per chip (GeoTIFF, 2.5 m) when at least {s.get('min_burn_px', 2000):,} burn pixels are "
                      f"found; JSON summary of every chip; one zip per run"],
           ["Classes", "0 clear land, 1 fresh burn, 2 old burn, 3 cloud, 4 cloud shadow, 5 water; 255 no data"],
           ["Test run", f"{run.get('name') or ''}, Argotec task {run.get('task') or ''}, {test_day}"]]
    c2, _ = caption("tab", "Configuration of the flatsat test.")
    S += [KeepTogether([c2, table(cfg, [3.6 * cm, W_P - 3.6 * cm], right_from=9)])]
    S += [H2("2.2  Input data")]
    acq = sorted(dt.datetime.strptime(t.split("_", 1)[1], "%Y%m%dT%H%M%S") for t in tags)
    S += [P(f"The input consisted of {_nw(len(tags))} HEO L1C scenes acquired between "
            f"{_long_date(acq[0])} and {_long_date(acq[-1])} over fires mapped by the "
            f"European Forest Fire Information System (EFFIS). Each scene was converted into a stack of seven bands (blue, "
            f"green, red, red edge 1\u20133, near infrared) at 2.5 m and cut, from its upper-left corner, into chips of "
            f"4096 \u00d7 4096 pixels stored as one GeoTIFF per band, which is the layout of the input on the flatsat. Chips "
            f"extending beyond the scene are padded with no-data values, and the application skips the tiles without data. "
            f"Table 3 lists the scenes.")]
    sc_tab = [["Scene", "HEO product", "Acquisition (UTC)", "EFFIS fire", "Fire dates", "EFFIS area (ha)", "Size (pixels)"]]
    for t in tags:
        sc_tab.append([f"{names[t]} ({SC[t].get('province', '')})", t.split("_")[0],
                       _when(t).replace(" UTC", "").replace(",", ""), str(SC[t].get("effis_id", "\u2013")),
                       SC[t].get("dates", "\u2013"), _fmt(SC[t].get("effis_ha"), 0),
                       f"{SC[t]['shape'][0]:,} \u00d7 {SC[t]['shape'][1]:,}"])
    c3, _ = caption("tab", "HEO L1C scenes of the test and the EFFIS fires they cover.")
    S += [KeepTogether([c3, table(sc_tab, [3.5 * cm, 1.6 * cm, 2.7 * cm, 1.6 * cm, 2.4 * cm, 1.9 * cm, W_P - 13.7 * cm],
                                  right_from=5)])]
    S += [H2("2.3  Reference data")]
    S += [P("The reference is derived from the EFFIS burnt-area perimeters [2]. Pixels inside the perimeter of a fire that "
            "occurred up to 90 days before the acquisition are labelled fresh burn, pixels inside older perimeters old "
            "burn; clouds and cloud shadows are taken from OmniCloudMask and water from the NDWI. A band of 10 m along every "
            "burn boundary is excluded from the comparison to absorb the positional uncertainty of the perimeters. The "
            "reference contains only the fires mapped by EFFIS: burnt areas not mapped by EFFIS count as commission errors "
            "of the map.")]
    S += [H2("2.4  Ground processing")]
    S += [P("To separate the effect of the flatsat hardware from that of the model, the same application and model were "
            "executed on the ground on the same chips, in the Argotec base container, with the OpenVINO CPU plugin "
            "(32-bit floating-point inference instead of the 16-bit inference of the Myriad X).")]
    S += [H2("2.5  Processing of the results")]
    S += [P(f"The class maps returned by the flatsat were placed on the grid of each scene. Chips without a returned map "
            f"(fewer than {s.get('min_burn_px', 2000):,} burn pixels) are counted as containing no burn. Burn scars are "
            f"8-connected groups of fresh or old burn pixels of at least {mmu:g} ha, the minimum mapping unit; the fresh and "
            f"old parts of each scar are vectorised as polygons in WGS 84. The metrics are defined in Appendix A.")]

    # ---- 3 on-board performance -----------------------------------------------------------------------------------------
    S += [CondPageBreak(9 * cm), H1("3  Flatsat performance"), H2("3.1  Processing time")]
    full = perf[perf.share > 0.6]
    part = perf[perf.share <= 0.6]
    rng = lambda d: f"{d.seconds.min():.1f}\u2013{d.seconds.max():.1f} s" if len(d) else "\u2013"
    S += [P(f"Figure 1 shows the processing time of each chip as reported by the application. Chips mostly inside the "
            f"scene took {rng(full)}; chips mostly outside the scene, whose "
            f"empty tiles are skipped, took {rng(part)}. The slowest chip used "
            f"{T['slowest'] / budget:.0%} of the {budget:.0f} s budget per chip agreed with Argotec. The {_nw(len(tags))} scenes "
            f"took {T['seconds']:.1f} s in total; with start-up and the writing of the output archive the run lasted "
            f"{s.get('seconds', T['seconds']):.1f} s"
            + (f", of which {tl['model_s']:.1f} s were spent loading and compiling the model for the Myriad X"
               if tl.get("model_s") is not None else "") + ".")]
    S += [img(f_time, W_P)]
    c, nfig_time = caption("fig", "Processing time per chip on the flatsat. Chips are identified by their row and column "
                                  "in the scene; \u2018no map\u2019 marks the chips in which no burn was found."
                                  + (" The dotted line is the network time expected for a chip fully covered by data."
                                     if tile_ms else ""))
    S += [c]
    if fit:
        S += [H2("3.2  Time model")]
        S += [P(f"The processing time of a chip depends on the number of 256 \u00d7 256 tiles with data it contains "
                f"(Figure 2). A linear fit over the {len(perf)} chips gives a fixed cost of {fit['a']:.2f} s per chip and "
                f"{fit['b'] * 1e3:.1f} ms per tile (R\u00b2 = {fit['r2']:.3f})."
                + (f" The cost per tile is close to the expected network time of {tile_ms:g} ms per tile, so the inference "
                   f"dominates the processing of the tiles, while the fixed cost corresponds to reading and decoding the "
                   f"seven band files of the chip and writing its outputs." if tile_ms else "")
                + f" For a chip fully covered by data (256 tiles) the model predicts {fit['full']:.1f} s.")]
        S += [img(f_model, W_P)]
        c, _ = caption("fig", "Processing time of each chip against the number of tiles with data, with the linear fit"
                              + (" and the expected network time alone." if tile_ms else "."))
        S += [c]
    S += [H2("3.3  Throughput and data volume")]
    S += [P(f"Table 4 gives, for each scene, the area with data, the throughput and the data volumes. Over the test the "
            f"flatsat processed {T['thr']:.2f} km\u00b2 of imaged area per second. The input image data of a chip (seven "
            f"16-bit bands of 4096 \u00d7 4096 pixels) amount to {byte_in / 1e6:.1f} MB, while the class maps returned for "
            f"a scene amount to {min(sc_rows[t]['kb_maps'] for t in tags):,.0f}\u2013"
            f"{max(sc_rows[t]['kb_maps'] for t in tags):,.0f} kB"
            + (f"; the archive returned for the whole test, including the JSON summary, is {zip_kb:,.0f} kB" if zip_kb else "")
            + f". Returning the class maps instead of the image reduces the data volume by a factor of "
              f"{T['mb_in'] * 1e3 / T['kb_maps']:,.0f} over the test.")]
    vt = [["Scene", "Area with data (km\u00b2)", "Time (s)", "Throughput (km\u00b2/s)",
           "Input (MB)", "Maps (kB)", "GeoJSON (kB)", "Reduction"]]
    for t in tags:
        r = sc_rows[t]
        vt.append([names[t], _fmt(r["area"], 1), _fmt(r["seconds"], 1), _fmt(r["thr"], 2), _fmt(r["mb_in"], 0),
                   _fmt(r["kb_maps"], 0), _fmt(r["kb_geojson"], 0),
                   _fmt(r["mb_in"] * 1e3 / r["kb_maps"], 0) if r["kb_maps"] else "\u2013"])
    vt.append(["All scenes", _fmt(T["area"], 1), _fmt(T["seconds"], 1), _fmt(T["thr"], 2), _fmt(T["mb_in"], 0),
               _fmt(T["kb_maps"], 0), _fmt(T["kb_geojson"], 0), _fmt(T["mb_in"] * 1e3 / T["kb_maps"], 0)])
    c, _ = caption("tab", "Throughput and data volume per scene. Reduction is the input volume divided by the volume of "
                          "the class maps. The GeoJSON polygons are produced from the maps on the ground and carry "
                          "coordinates at full precision.")
    S += [KeepTogether([c, table(vt, [3.2 * cm] + [(W_P - 3.2 * cm) / 7] * 7, bold_rows=(len(vt) - 1,))])]
    S += [H2("3.4  Energy")]
    S += [P(f"The power drawn by the flatsat was not measured during the test. Table 5 therefore estimates the energy "
            f"per scene as E = P \u00b7 t from the processing time t: for the Myriad X alone at its thermal design power "
            f"of {TDP_MYRIAD_W:g} W [1], an upper bound for the accelerator, and for assumed average powers of the flatsat "
            f"computer of {', '.join(f'{w:g}' for w in BOARD_W[:-1])} and {BOARD_W[-1]:g} W. A measurement of the power "
            f"drawn by the flatsat computer while the application runs is needed to replace these estimates.")]
    et = [["Scene", "Time (s)", f"Myriad X, {TDP_MYRIAD_W:g} W (J)"] + [f"{w:g} W (J)" for w in BOARD_W]]
    for t in tags:
        tt = sc_rows[t]["seconds"]
        et.append([names[t], _fmt(tt, 1), _fmt(TDP_MYRIAD_W * tt, 0)] + [_fmt(w * tt, 0) for w in BOARD_W])
    tt = T["seconds"]
    et.append(["All scenes", _fmt(tt, 1), _fmt(TDP_MYRIAD_W * tt, 0)] + [_fmt(w * tt, 0) for w in BOARD_W])
    et.append(["All scenes (Wh)", "", _fmt(TDP_MYRIAD_W * tt / 3600, 3)] + [_fmt(w * tt / 3600, 3) for w in BOARD_W])
    c, _ = caption("tab", "Estimated energy per scene for the Myriad X at its thermal design power and for assumed average "
                          "powers of the flatsat computer (not measured).")
    S += [KeepTogether([c, table(et, [3.4 * cm] + [(W_P - 3.4 * cm) / (2 + len(BOARD_W))] * (2 + len(BOARD_W)),
                                 bold_rows=(len(et) - 2, len(et) - 1))])]
    if run.get("crash"):
        S += [H2("3.5  Execution anomaly")]
        S += [P(f"The application reported the completion of the run and wrote its output archive. The process then "
                f"terminated with the message \u2018{run['crash']}\u2019 and a core dump, so its exit status was not zero. "
                f"All outputs were complete and valid. The error most likely occurs while the Python interpreter "
                f"releases the OpenVINO objects of the Myriad X (inference queue, compiled model, runtime core) at "
                f"shutdown. Releasing "
                f"these objects explicitly at the end of the run, or terminating the process directly after the outputs "
                f"are written, avoids it; the correction is recommended for the next version of the application.")]

    # ---- 4 consistency with the ground processing ------------------------------------------------------------------
    if has_ground:
        S += [CondPageBreak(9 * cm), H1("4  Consistency with the ground processing")]
        gd_px = sum(GD[t]["pixels"] for t in tags if GD[t])
        gd_diff = sum(GD[t]["differ"] for t in tags if GD[t])
        gd_edge = sum(GD[t]["on_edge"] * GD[t]["differ"] for t in tags if GD[t]) / max(gd_diff, 1)
        gm = perf["ground_map"] if "ground_map" in perf else pd.Series("not run", index=perf.index)
        near = perf[(gm != "not run") & gm.notna() & (perf["map"] != (gm == "yes"))]
        txt = (f"Table 6 compares the flatsat maps with the maps of the ground processing, chip by chip. Of the "
               f"{gd_px / 1e6:.1f} million pixels classified by both, {same_all:.2%} have the same class; "
               f"{gd_edge:.0%} of the differing pixels lie next to a class boundary. ")
        if n_in:
            txt += (f"The input statistics recorded by the application (minimum, percentiles, maximum and number of empty "
                    f"pixels of each band) are identical in the two runs for "
                    f"{'all ' + str(n_in) if n_same == n_in else str(n_same) + ' of ' + str(n_in)} chips, which confirms that "
                    f"the same data were processed: the remaining differences come from the inference on the Myriad X "
                    f"(16-bit floating point) instead of the CPU (32-bit). ")
        if np.isfinite(burn_diff_all):
            txt += (f"Over all chips, the flatsat found {abs(burn_diff_all):.1%} "
                    f"{'more' if burn_diff_all >= 0 else 'fewer'} burn pixels than the ground processing. ")
        txt += "Figure 3 shows the class confusion between the two runs."
        S += [P(txt)]
        for r in near.to_dict("records"):
            S += [P(f"Chip {r['rc']} of {r['fire']} lies close to the threshold of {s.get('min_burn_px', 2000):,} burn "
                    f"pixels for writing a map: the flatsat found {int(r['burn_px']):,} burn pixels"
                    + (" and wrote a map" if r["map"] else " and wrote no map")
                    + (f", the ground processing {int(r['ground_burn_px']):,}" if pd.notna(r.get("ground_burn_px")) else "")
                    + (" and wrote none." if r["map"] else " and wrote one."))]
        gt = [["Scene", "Chip", "Time on flatsat (s)", "Burn px, flatsat", "Burn px, ground", "Pixels compared",
               "Same class"]]
        for r in perf.to_dict("records"):
            gt.append([r["fire"], r["rc"], _fmt(r["seconds"], 1), _fmt(r["burn_px"], 0),
                       _fmt(r.get("ground_burn_px"), 0), _fmt(r.get("compared_px"), 0),
                       _pc(r.get("same_class"), 2)])
        c, _ = caption("tab", "Flatsat against ground processing per chip. Pixels compared are the pixels with a class in "
                              "both maps; chips without a map in either run are not compared.")
        S += [KeepTogether([c, table(gt, [3.2 * cm, 1.3 * cm] + [(W_P - 4.5 * cm) / 5] * 5, right_from=2)])]
        S += [img(f_cm_gnd, 8.2 * cm)]
        c, _ = caption("fig", "Class confusion between the ground processing (rows) and the flatsat processing (columns), "
                              "as the share of each row, over all chips.")
        S += [c]

    # ---- 5 agreement with the reference --------------------------------------------------------------------------------
    sec = 5 if has_ground else 4
    if has_ref:
        S += [CondPageBreak(9 * cm), H1(f"{sec}  Agreement with the EFFIS-based reference"), H2(f"{sec}.1  Pixel-based agreement")]
        A = ctx["ALL"]
        b = A.loc["burn (fresh + old)"]
        txt = (f"Table 7 gives the agreement of the flatsat maps with the reference for each class over the {len(tags)} "
               f"scenes. For the burn class (fresh and old together) the recall is {b.recall:.2f} and the precision "
               f"{b.precision:.2f} (IoU {b.IoU:.2f}, F1 score {b.F1:.2f}): most of the burnt area of the reference is "
               f"detected, while the mapped burnt area ({b.map_ha:,.0f} ha) is {b.map_ha / b.ref_ha:.1f} times the "
               f"reference ({b.ref_ha:,.0f} ha). ")
        worst = max(tags, key=lambda t: TAB[t].loc["cloud", "ref_ha"] if t in TAB else 0)
        if worst in TAB and TAB[worst].loc["cloud", "ref_ha"] > 0.2 * A.loc["cloud", "ref_ha"] and \
                A.loc["cloud", "ref_ha"] > 100:
            cw_ = TAB[worst].loc["cloud"]
            txt += (f"The agreement for the cloud class is low: in the {names[worst]} scene the reference marks "
                    f"{cw_.ref_ha:,.0f} ha as cloud, of which the map classifies {cw_.recall:.0%} as cloud, so the overall "
                    f"accuracy over the six classes ({ctx['OV_ALL']['overall_accuracy']:.3f}, kappa "
                    f"{ctx['OV_ALL']['kappa']:.3f}) is driven by this scene. ")
        txt += "Figure 4 shows the confusion between the classes."
        S += [P(txt)]
        at = [["Class", "Reference (ha)", "Flatsat (ha)", "IoU", "Precision", "Recall", "F1 score"]]
        for cl in A.index:
            r = A.loc[cl]
            at.append([cl[0].upper() + cl[1:], _fmt(r.ref_ha, 1), _fmt(r.map_ha, 1), _fmt(r.IoU, 2),
                       _fmt(r.precision, 2), _fmt(r.recall, 2), _fmt(r.F1, 2)])
        c, _ = caption("tab", f"Agreement with the reference per class, {len(tags)} scenes together (overall accuracy "
                              f"{ctx['OV_ALL']['overall_accuracy']:.3f}, Cohen's kappa {ctx['OV_ALL']['kappa']:.3f}).")
        S += [KeepTogether([c, table(at, [3.6 * cm] + [(W_P - 3.6 * cm) / 6] * 6, bold_rows=(len(at) - 1,))])]
        S += [img(f_cm_ref, 8.2 * cm)]
        c, _ = caption("fig", "Class confusion between the reference (rows) and the flatsat map (columns), as the share of "
                              "each row, over the four scenes.")
        S += [c]
        S += [H2(f"{sec}.2  Object-based agreement")]
        tot_s = sum(OBJ[t]["scars"] for t in tags if OBJ[t])
        tot_on = sum(OBJ[t]["scars_on"] for t in tags if OBJ[t])
        nf = sum(1 for t in tags if OBJ[t] and OBJ[t].get("fire_share", 0) >= 0.5)
        S += [P(f"Table 8 evaluates the results as objects. An object is matched when at least {MIN_SHARE:.0%} of its area "
                f"is covered by the other map. {nf} of the {len(tags)} EFFIS fires are mapped as burn over at least half of "
                f"their area. Of the {tot_s} scars delivered, {tot_on} lie on a reference burn; the other {tot_s - tot_on} "
                f"lie outside the EFFIS perimeters and are either burnt areas not mapped by EFFIS or false detections. "
                f"Their verification requires independent data, such as Sentinel-2 imagery acquired before and after the "
                f"fire season.")]
        ot = [["Scene", "EFFIS fire mapped", f"Reference burns \u2265 {mmu:g} ha", "Detected", f"Scars \u2265 {mmu:g} ha",
               "On a reference burn", "Outside"]]
        for t in tags:
            o = OBJ[t]
            if not o:
                continue
            ot.append([names[t], _pc(o.get("fire_share")), str(o["ref_n"]), str(o["ref_found"]), str(o["scars"]),
                       str(o["scars_on"]), str(o["scars_off"])])
        ot.append(["All scenes", "\u2013"] + [str(sum(OBJ[t][k] for t in tags if OBJ[t]))
                                              for k in ("ref_n", "ref_found", "scars", "scars_on", "scars_off")])
        c, _ = caption("tab", "Object-based agreement. \u2018EFFIS fire mapped\u2019 is the share of the largest fresh burn "
                              "of the reference mapped as burn.")
        S += [KeepTogether([c, table(ot, [3.2 * cm] + [(W_P - 3.2 * cm) / 6] * 6, bold_rows=(len(ot) - 1,))])]

    # ---- per scene ----------------------------------------------------------------------------------------------------
    sec_s = sec + 1 if has_ref else sec
    S += [PageBreak(), H1(f"{sec_s}  Results per scene")]
    S += [P("For each scene, a page of tables is followed by a figure with the scene, the reference, the flatsat map, the "
            "flatsat burn over the scene and the outlines of the burn scars delivered as polygons, for the whole scene and "
            "for the area around the EFFIS fire.")]
    for k, t in enumerate(tags):
        sc, r, o = SC[t], sc_rows[t], OBJ[t]
        if k:
            S += [PageBreak()]
        S += [H2(f"{sec_s}.{k + 1}  {names[t]} ({sc.get('province', '')})")]
        txt = (f"HEO {t.split('_')[0]} scene acquired on {_when(t).replace(',', ' at')} ({sc['shape'][0]:,} \u00d7 "
               f"{sc['shape'][1]:,} pixels, {r['area']:.1f} km\u00b2 with data)")
        if sc.get("effis_id"):
            txt += f", covering EFFIS fire {sc['effis_id']} ({sc.get('dates', '')}, {sc.get('effis_ha', '')} ha)"
        txt += (f". The flatsat processed {r['n_chips']} chips in {r['seconds']:.1f} s and returned {r['n_maps']} class "
                f"maps. The map contains {r['burn_ha']:,.1f} ha of burn and {r['scars']} scars of at least {mmu:g} ha "
                f"({r['scar_ha']:,.1f} ha)")
        if t in TAB:
            bt_ = TAB[t].loc["burn (fresh + old)"]
            txt += (f". Against the reference, the burn class has a recall of {bt_.recall:.2f} and a precision of "
                    f"{bt_.precision:.2f}")
            if o and o.get("fire_share") is not None:
                txt += f"; the EFFIS fire is mapped as burn over {o['fire_share']:.0%} of its area"
        nfig = counters["fig"] + 1
        S += [P(txt + f". The results are shown in Figure {nfig}.")]
        if t in TAB:
            ft = [["Class", "Ref. (ha)", "Map (ha)", "IoU", "Prec.", "Recall", "F1", "Ref. (ha)", "Map (ha)", "IoU",
                   "Prec.", "Recall", "F1"]]
            for cl in TAB[t].index:
                a_, f_ = TAB[t].loc[cl], FIRE[t].loc[cl]
                ft.append([cl[0].upper() + cl[1:]] + [_fmt(a_.ref_ha, 0), _fmt(a_.map_ha, 0), _fmt(a_.IoU, 2),
                                                       _fmt(a_.precision, 2), _fmt(a_.recall, 2), _fmt(a_.F1, 2)]
                          + [_fmt(f_.ref_ha, 1), _fmt(f_.map_ha, 1), _fmt(f_.IoU, 2), _fmt(f_.precision, 2),
                             _fmt(f_.recall, 2), _fmt(f_.F1, 2)])
            w0 = 2.7 * cm
            tb = table([["", "Whole scene", "", "", "", "", "", "Around the EFFIS fire", "", "", "", "", ""]] + ft,
                       [w0] + [(W_P - w0) / 12] * 12, head=2, bold_rows=(len(ft),))
            tb.setStyle(TableStyle([("SPAN", (1, 0), (6, 0)), ("SPAN", (7, 0), (12, 0)),
                                    ("LINEBELOW", (1, 0), (6, 0), 0.3, colors.black),
                                    ("LINEBELOW", (7, 0), (12, 0), 0.3, colors.black)]))
            ov_ = OVR.get(t, {})
            c, _ = caption("tab", f"{names[t]}: agreement with the reference per class, for the whole scene (overall "
                                  f"accuracy {ov_.get('overall_accuracy', float('nan')):.3f}, kappa "
                                  f"{ov_.get('kappa', float('nan')):.3f}) and around the EFFIS fire.")
            S += [KeepTogether([c, tb])]
        pt = [["Chip", "Data (%)", "Tiles", "Time (s)", "ms / tile", "Burn px", "Map (kB)"]
              + (["Burn px, ground", "Same class"] if has_ground else [])]
        for rr in perf[perf.tag == t].to_dict("records"):
            pt.append([rr["rc"], _pc(rr["share"], 1), _fmt(rr["tiles"], 0), _fmt(rr["seconds"], 1),
                       _fmt(rr["ms_per_tile"], 0), _fmt(rr["burn_px"], 0), _fmt(rr["map_kb"], 1) if rr["map"] else "no map"]
                      + ([_fmt(rr.get("ground_burn_px"), 0), _pc(rr.get("same_class"), 2)] if has_ground else []))
        c, _ = caption("tab", f"{names[t]}: processing of each chip on the flatsat"
                              + (" and comparison with the ground processing." if has_ground else "."))
        S += [KeepTogether([c, table(pt, [1.5 * cm] + [(W_P - 1.5 * cm) / (len(pt[0]) - 1)] * (len(pt[0]) - 1))])]
        st_ = SCARS[t]
        if len(st_):
            top = st_.sort_values("area_ha", ascending=False).head(10)
            sr = [["Scar", "Area (ha)", "Fresh (ha)", "Old (ha)", "Longitude", "Latitude"]
                  + (["On reference burn"] if "in_reference_burn" in top else [])]
            for i, rr in enumerate(top.to_dict("records")):
                sr.append([str(i + 1), _fmt(rr["area_ha"], 1), _fmt(rr["fresh_ha"], 1), _fmt(rr["old_ha"], 1),
                           f"{rr['lon']:.4f}", f"{rr['lat']:.4f}"]
                          + ([_pc(rr["in_reference_burn"])] if "in_reference_burn" in rr else []))
            c, _ = caption("tab", f"{names[t]}: the {len(top)} largest of the {len(st_)} burn scars of at least {mmu:g} ha, "
                                  f"with the coordinates of their centroid and the share of their area on a reference burn.")
            S += [KeepTogether([c, table(sr, [1.3 * cm] + [(W_P - 1.3 * cm) / (len(sr[0]) - 1)] * (len(sr[0]) - 1))])]
        S += [NextPageTemplate("land"), PageBreak()]
        box = sc.get("zoom") or zoom_box(sc)
        km = (box[3] - box[1]) * sc["px"] / 1000
        S += [img(f_scene[t], W_L)]
        c, _ = caption("fig", f"{names[t]} ({sc.get('province', '')}), HEO {t.split('_')[0]}, {_when(t)}. "
                              f"(a) True-colour composite of the L1C scene; (b) EFFIS-based reference; (c) class map "
                              f"produced on the flatsat; (d) flatsat burn over the scene, with the reference burns outlined "
                              f"in yellow; (e) outlines of the burn scars of at least {mmu:g} ha delivered as polygons "
                              f"(red: fresh burn, orange: old burn). Top: whole scene, with the area of the lower row "
                              f"marked by the dashed frame; bottom: {km:.1f} \u00d7 {km:.1f} km around the EFFIS fire.")
        S += [c, NextPageTemplate("body")]

    # ---- appendix -------------------------------------------------------------------------------------------------------
    S += [PageBreak(), H1("Appendix A  Definitions")]
    defs = [
        ("Precision", "share of the pixels of a class in the map that have the same class in the reference (user's "
                      "accuracy): TP / (TP + FP)."),
        ("Recall", "share of the pixels of a class in the reference that have the same class in the map (producer's "
                   "accuracy): TP / (TP + FN)."),
        ("F1 score", "harmonic mean of precision and recall: 2 TP / (2 TP + FP + FN)."),
        ("IoU", "intersection over union of the class in the map and in the reference: TP / (TP + FP + FN)."),
        ("Overall accuracy", "share of the pixels with the same class in the map and in the reference, over the six "
                             "classes."),
        ("Cohen's kappa", "agreement over the six classes corrected for the agreement expected by chance."),
        ("Burn", "fresh and old burn together. Chips without a returned map count as containing no burn."),
        ("Burn scar", f"8-connected group of burn pixels of at least {mmu:g} ha (minimum mapping unit); its fresh and old "
                      f"parts are delivered as separate polygons with the same scar number."),
        ("Matched object", f"a reference burn of at least {mmu:g} ha is detected when at least {MIN_SHARE:.0%} of its area "
                           f"is mapped as burn; a scar lies on a reference burn when at least {MIN_SHARE:.0%} of its area "
                           f"is burn in the reference."),
        ("EFFIS fire mapped", "share of the largest fresh burn of the reference (the EFFIS fire of the scene) mapped as "
                              "burn."),
        ("Tile with data", "tile of 256 \u00d7 256 pixels of a chip containing at least one pixel of the scene; the "
                           "network runs only on these tiles."),
        ("Excluded pixels", "pixels within 10 m of a reference burn boundary and pixels without data are excluded from "
                            "the comparison with the reference."),
    ]
    dt_ = [["Term", "Definition"]] + [[a, b_[0].upper() + b_[1:]] for a, b_ in defs]
    c, _ = caption("tab", "Definitions of the metrics and terms used in the report.")
    S += [KeepTogether([c, table(dt_, [3.4 * cm, W_P - 3.4 * cm], right_from=9)])]
    leg = [["Code", "Class", "Colour in the maps"]]
    for k, cl in enumerate(CLASSES):
        leg.append([str(k), NAMES[cl][0].upper() + NAMES[cl][1:], ""])
    tl_ = table(leg, [1.5 * cm, 4.0 * cm, 3.0 * cm], right_from=9)
    tl_.setStyle(TableStyle([("BACKGROUND", (2, k + 1), (2, k + 1), colors.HexColor(PALETTE[k])) for k in range(6)]))
    c, n_leg = caption("tab", "Classes of the class maps and their colours in the figures.")
    S += [Spacer(1, 6), KeepTogether([c, tl_])]
    S += [H1("Appendix B  Delivered products")]
    S += [P(f"<font name='{B}'>Burn-scar polygons.</font> GeoJSON in WGS 84, one file per scene and one for all scenes. "
            f"Each feature is the fresh or old part of a burn scar, with the attributes image, fire, effis_id, scar, cls "
            f"(class), area_ha, perimeter_m, scar_area_ha"
            + (", scar_in_reference_burn" if has_ref else "")
            + ", source, task, run, model and processed (start of the run on the flatsat).")]
    S += [P(f"<font name='{B}'>Class maps.</font> One GeoTIFF per scene on the grid of the scene, 8-bit, with the class "
            f"codes of Table {n_leg}, 254 for the chips without a returned map and 255 for no data.")]
    S += [H1("References")]
    refs = meta.get("references") or [
        "[1] Intel Movidius Myriad X vision processing unit; thermal design power of 1.5 W as announced by Intel in 2017. "
        "Notebookcheck, \u2018Intel announces the Movidius Myriad X\u2019, "
        "https://www.notebookcheck.net/Intel-announces-the-Movidius-Myriad-X-the-world-s-first-vision-processing-unit."
        "244942.0.html.",
        "[2] European Forest Fire Information System (EFFIS), Joint Research Centre of the European Commission, "
        "https://effis.jrc.ec.europa.eu."]
    S += [Paragraph(r_, st["ref"]) for r_ in refs]

    doc.multiBuild(S, canvasmaker=Numbered)
    return Path(path)
