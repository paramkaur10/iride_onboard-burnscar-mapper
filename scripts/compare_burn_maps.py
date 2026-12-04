#!/usr/bin/env python3
"""Compare burnt-area maps of the same fires on one grid.

  python compare_burn_maps.py template > fires.json     # a config to fill in, one entry per fire
  python compare_burn_maps.py run fires.json            # scores every fire, then all fires together

Maps are what is being judged (our model's map, the S4-08 product); references are what they are judged against
(ESA's validation polygons, an EFFIS perimeter, a dNBR map, or another map). Every map is scored against every
reference of the same fire, inside a buffer around that reference (aoi_buffer_m), on the grid of one raster
(normally our model's output), and only where both are valid. For each pair it reports

  ESA's scores, as defined in the S4-08 validation:
    esa_acc_pct         map area / reference area x 100 (an area ratio: it says nothing about where the burn is)
    esa_omission_pct    missed area / reference area x 100
    esa_commission_pct  false-alarm area / reference area x 100
    esa_avg_pct         mean of the two
  overlap scores:
    precision (user's accuracy), recall (producer's accuracy), f1 (Dice), iou

each with every pixel scored and with a band along the reference's edge left out (edges_m), and each as the
maps stand ("as is") and at the shift, within shift_m, that best aligns the map with the reference ("aligned").
The aligned rows diagnose geolocation offsets; the "as is" rows are the scores. It also draws found (yellow),
missed (cyan) and false alarm (magenta) for each pair over the image, when one is given.

Vectors: any format geopandas reads; every feature counts as burn unless "filter" keeps only some, e.g.
  {"path": "effis.gpkg", "filter": {"id": "562306"}}
Rasters: classes or scores, reprojected to the grid; "values" lists the burn classes (default: any value > 0),
"invalid" the classes not to score (cloud, no data), "threshold" turns a score into burn (score >= threshold).

Nothing in this file is specific to any fire or report: paths and settings come from the config.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio import features
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from scipy import ndimage

TEMPLATE = {
    "out": "results/compare_burn_maps",
    "crs_if_geographic": "EPSG:32633",
    "resolution_m": None,
    "aoi_buffer_m": 500,
    "edges_m": [0, 10],
    "shift_m": 40,
    "fires": {
        "fire_a": {
            "grid": "ours",
            "background": {"path": "path/to/post_fire_image.tif", "rgb": [3, 2, 1]},
            "maps": {
                "ours": {"path": "path/to/our_prediction.tif", "values": [1], "invalid": [255]},
                "s408": {"path": "path/to/s408_product.gpkg"},
            },
            "refs": {
                "esa": {"path": "path/to/esa_reference.gpkg"},
                "effis": {"path": "path/to/effis_perimeters.gpkg", "filter": {"id": "EFFIS_ID"}},
                "s408": {"path": "path/to/s408_product.gpkg"},
            },
        },
    },
}

FIELDS = ["fire", "map", "ref", "edge_m", "alignment", "shift_east_m", "shift_north_m", "scored_ha", "map_ha",
          "ref_ha", "tp_ha", "omission_ha", "commission_ha", "esa_acc_pct", "esa_omission_pct",
          "esa_commission_pct", "esa_avg_pct", "precision", "recall", "f1", "iou"]
COLOURS = {"found": (1.0, 0.83, 0.0), "missed": (0.0, 0.78, 1.0), "false alarm": (1.0, 0.18, 0.67)}


def say(text):
    print(text, flush=True)


def is_raster(path):
    return Path(path).suffix.lower() in (".tif", ".tiff", ".vrt", ".img", ".jp2")


# ---------------------------------------------------------------- the grid

class Grid:
    """A north-up pixel grid: crs, pixel size, and the transform and shape of the window being scored."""

    def __init__(self, crs, res_x, res_y, origin_x, origin_y):
        self.crs, self.res_x, self.res_y = crs, res_x, res_y
        self.origin_x, self.origin_y = origin_x, origin_y
        self.transform, self.shape = None, None

    @property
    def px_ha(self):
        return self.res_x * self.res_y / 1e4

    def set_window(self, left, bottom, right, top):
        """Snap the bounds outward to the grid's pixel edges."""
        c0 = math.floor((left - self.origin_x) / self.res_x)
        c1 = math.ceil((right - self.origin_x) / self.res_x)
        r0 = math.floor((self.origin_y - top) / self.res_y)
        r1 = math.ceil((self.origin_y - bottom) / self.res_y)
        self.transform = from_origin(self.origin_x + c0 * self.res_x, self.origin_y - r0 * self.res_y,
                                     self.res_x, self.res_y)
        self.shape = (r1 - r0, c1 - c0)


def grid_from(path, crs_if_geographic, resolution_m):
    with rasterio.open(path) as src:
        if src.crs is None:
            raise SystemExit(f"{path} has no CRS")
        crs, transform = src.crs, src.transform
        if abs(transform.b) > 1e-9 or abs(transform.d) > 1e-9:
            raise SystemExit(f"{path} is rotated; warp it north-up first")
        if crs.is_geographic:
            crs = CRS.from_user_input(crs_if_geographic)
            transform, _, _ = calculate_default_transform(src.crs, crs, src.width, src.height, *src.bounds)
    res_x, res_y = abs(transform.a), abs(transform.e)
    if resolution_m:
        res_x = res_y = float(resolution_m)
    return Grid(crs, res_x, res_y, transform.c, transform.f)


# ---------------------------------------------------------------- reading layers

def read_vector(spec, crs):
    import geopandas as gpd
    frame = gpd.read_file(spec["path"], layer=spec.get("layer"))
    for column, value in (spec.get("filter") or {}).items():
        if column not in frame.columns:
            raise SystemExit(f"{spec['path']} has no column {column!r}; it has {list(frame.columns)}")
        frame = frame[frame[column].astype(str) == str(value)]
    if frame.crs is None:
        raise SystemExit(f"{spec['path']} has no CRS")
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty].to_crs(crs)
    try:
        fixed = frame.geometry.make_valid()
    except AttributeError:  # geopandas before 0.12
        import shapely
        fixed = frame.geometry.apply(shapely.make_valid)
    return frame.set_geometry(fixed)


def layer_bounds(spec, grid):
    """Bounds of the layer's burn, in the grid's CRS, or None if it has none."""
    if is_raster(spec["path"]):
        with rasterio.open(spec["path"]) as src:
            data = src.read(spec.get("band", 1)).astype("float64")
            if src.nodata is not None:
                data[data == src.nodata] = np.nan
            burn = burn_of(data, spec)
            if not burn.any():
                return None
            rows, cols = np.nonzero(burn)
            xs, ys = rasterio.transform.xy(src.transform, [rows.min(), rows.max() + 1], [cols.min(), cols.max() + 1],
                                           offset="ul")
            return transform_bounds(src.crs, grid.crs, min(xs), min(ys), max(xs), max(ys))
    frame = read_vector(spec, grid.crs)
    return None if frame.empty else tuple(frame.total_bounds)


def burn_of(data, spec):
    valid = ~np.isnan(data)
    if spec.get("threshold") is not None:
        burn = valid & (data >= float(spec["threshold"]))
    elif spec.get("values"):
        burn = valid & np.isin(data, [float(v) for v in spec["values"]])
    else:
        burn = valid & (data > 0)
    return burn


def load_layer(spec, grid):
    """(burn, valid) on the grid's window."""
    if not is_raster(spec["path"]):
        frame = read_vector(spec, grid.crs)
        shapes = [(geom, 1) for geom in frame.geometry]
        burn = np.zeros(grid.shape, bool)
        if shapes:
            burn = features.rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0,
                                      dtype="uint8", all_touched=False).astype(bool)
        return burn, np.ones(grid.shape, bool)
    data = np.full(grid.shape, np.nan, "float32")
    with rasterio.open(spec["path"]) as src:
        reproject(source=rasterio.band(src, spec.get("band", 1)), destination=data, src_transform=src.transform,
                  src_crs=src.crs, src_nodata=src.nodata, dst_transform=grid.transform, dst_crs=grid.crs,
                  dst_nodata=np.nan,
                  resampling=Resampling.bilinear if spec.get("threshold") is not None else Resampling.nearest)
    valid = ~np.isnan(data)
    if spec.get("invalid"):
        valid &= ~np.isin(data, [float(v) for v in spec["invalid"]])
    return burn_of(data, spec) & valid, valid


def load_background(spec, grid):
    if not spec or not Path(spec.get("path", "")).is_file():
        return None
    bands = []
    with rasterio.open(spec["path"]) as src:
        for band in spec.get("rgb", [1, 2, 3]):
            data = np.full(grid.shape, np.nan, "float32")
            reproject(source=rasterio.band(src, band), destination=data, src_transform=src.transform,
                      src_crs=src.crs, src_nodata=src.nodata, dst_transform=grid.transform, dst_crs=grid.crs,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
            finite = data[np.isfinite(data)]
            lo, hi = (np.percentile(finite, [2, 98]) if finite.size else (0.0, 0.0))
            if hi - lo <= 1e-6 * max(abs(hi), 1.0):  # a flat band: plain grey, not noise
                bands.append(np.where(np.isfinite(data), 0.6, np.nan))
            else:
                bands.append(np.clip((data - lo) / (hi - lo), 0, 1))
    rgb = np.dstack(bands)
    rgb[~np.isfinite(rgb)] = 0.85
    return rgb


# ---------------------------------------------------------------- scoring

def metrics(tp, fp, fn, px_ha):
    tp_ha, fp_ha, fn_ha = tp * px_ha, fp * px_ha, fn * px_ha
    map_ha, ref_ha = tp_ha + fp_ha, tp_ha + fn_ha

    def ratio(a, b, scale=1.0):
        return a / b * scale if b > 0 else float("nan")

    om, com = ratio(fn_ha, ref_ha, 100), ratio(fp_ha, ref_ha, 100)
    return {"map_ha": map_ha, "ref_ha": ref_ha, "tp_ha": tp_ha, "omission_ha": fn_ha, "commission_ha": fp_ha,
            "esa_acc_pct": ratio(map_ha, ref_ha, 100), "esa_omission_pct": om, "esa_commission_pct": com,
            "esa_avg_pct": (om + com) / 2, "precision": ratio(tp_ha, map_ha), "recall": ratio(tp_ha, ref_ha),
            "f1": ratio(2 * tp_ha, map_ha + ref_ha), "iou": ratio(tp_ha, tp_ha + fp_ha + fn_ha)}


def shifted(a, dy, dx):
    """a moved dy rows down and dx columns right, filled with False."""
    out = np.zeros_like(a)
    h, w = a.shape
    if abs(dy) >= h or abs(dx) >= w:
        return out
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def counts(map_b, ref_m, mask):
    m = map_b & mask
    tp = int(np.count_nonzero(m & ref_m))
    return tp, int(np.count_nonzero(m)) - tp, int(np.count_nonzero(ref_m)) - tp


def best_shift(map_b, ref_m, mask, kx, ky):
    """The whole-pixel shift within (kx, ky) pixels that gives the highest IoU: coarse steps, then single pixels."""
    def iou_at(dy, dx):
        tp, fp, fn = counts(shifted(map_b, dy, dx), ref_m, mask)
        return tp / (tp + fp + fn) if tp + fp + fn else 0.0

    def candidate(dy, dx):  # on equal IoU, the smaller shift wins
        return (round(iou_at(dy, dx), 9), -(abs(dy) + abs(dx)), dy, dx)

    step = max(1, max(kx, ky) // 6)
    best = candidate(0, 0)
    for dy in range(-ky, ky + 1, step):
        for dx in range(-kx, kx + 1, step):
            best = max(best, candidate(dy, dx))
    by, bx = best[2], best[3]
    for dy in range(max(-ky, by - step), min(ky, by + step) + 1):
        for dx in range(max(-kx, bx - step), min(kx, bx + step) + 1):
            best = max(best, candidate(dy, dx))
    return best[2], best[3]


def draw(path, title, map_b, ref_b, mask, aoi, background):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    h, w = map_b.shape
    base = background if background is not None else np.full((h, w, 3), 0.85)
    image = base.copy()
    image[~aoi] = image[~aoi] * 0.45 + 0.55
    for name, layer in (("found", map_b & ref_b & mask), ("missed", ~map_b & ref_b & mask),
                        ("false alarm", map_b & ~ref_b & mask)):
        image[layer] = image[layer] * 0.2 + np.array(COLOURS[name]) * 0.8
    fig, ax = plt.subplots(figsize=(max(4, w / max(w, h) * 10), max(4, h / max(w, h) * 10) + 0.6))
    ax.imshow(image, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in COLOURS.items()], loc="lower right", fontsize=9,
              framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_fire(name, fire, cfg, out):
    maps, refs = fire.get("maps") or {}, fire.get("refs") or {}
    grid_label = fire.get("grid")
    grid_spec = maps.get(grid_label) or refs.get(grid_label)
    if not grid_spec or not is_raster(grid_spec["path"]):
        raise SystemExit(f"{name}: 'grid' must name a raster map or reference (normally our model's output)")
    grid = grid_from(grid_spec["path"], cfg.get("crs_if_geographic", "EPSG:32633"), cfg.get("resolution_m"))

    aoi_buffer, shift_m = float(cfg.get("aoi_buffer_m", 500)), float(cfg.get("shift_m", 0))
    bounds = [b for b in (layer_bounds(spec, grid) for spec in refs.values()) if b is not None]
    if fire.get("aoi"):
        bounds.append(layer_bounds(fire["aoi"], grid))
    if not bounds:
        say(f"{name}: no reference has any burn; skipped")
        return []
    margin = aoi_buffer + shift_m + 4 * max(grid.res_x, grid.res_y)
    grid.set_window(min(b[0] for b in bounds) - margin, min(b[1] for b in bounds) - margin,
                    max(b[2] for b in bounds) + margin, max(b[3] for b in bounds) + margin)
    pixels = grid.shape[0] * grid.shape[1]
    say(f"{name}: grid {grid.crs.to_string()}, {grid.res_x:.2f} x {grid.res_y:.2f} m, window {grid.shape[1]} x {grid.shape[0]} px")
    if pixels > 60e6:
        raise SystemExit(f"{name}: window of {pixels / 1e6:.0f} M pixels; set resolution_m (e.g. 5) or a smaller aoi_buffer_m")

    layers = {}
    for label, spec in {**refs, **maps}.items():
        layers[label] = load_layer(spec, grid)
    fixed_aoi = load_layer(fire["aoi"], grid)[0] if fire.get("aoi") else None
    background = load_background(fire.get("background"), grid)
    kx, ky = int(round(shift_m / grid.res_x)), int(round(shift_m / grid.res_y))

    rows = []
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for ref_label in refs:
        ref_b, ref_valid = layers[ref_label]
        if not ref_b.any():
            say(f"{name}: {ref_label} has no burn in the window; skipped")
            continue
        sampling = (grid.res_y, grid.res_x)
        d_out = ndimage.distance_transform_edt(~ref_b, sampling=sampling)
        d_in = ndimage.distance_transform_edt(ref_b, sampling=sampling)
        aoi = fixed_aoi if fixed_aoi is not None else d_out <= aoi_buffer
        for map_label in maps:
            if map_label == ref_label:
                continue
            map_b, map_valid = layers[map_label]
            base_mask = aoi & ref_valid & map_valid
            if not base_mask.any():
                say(f"{name}: {map_label} has no valid pixel near {ref_label}; skipped")
                continue
            for edge in cfg.get("edges_m", [0]):
                edge = float(edge)
                band = (ref_b & (d_in <= edge)) | (~ref_b & (d_out <= edge)) if edge > 0 else np.zeros_like(ref_b)
                mask = base_mask & ~band
                ref_m = ref_b & mask
                options = [("as is", 0, 0)]
                if kx or ky:
                    dy, dx = best_shift(map_b, ref_m, mask, kx, ky)
                    options.append(("aligned", dy, dx))
                for alignment, dy, dx in options:
                    tp, fp, fn = counts(shifted(map_b, dy, dx) if (dy or dx) else map_b, ref_m, mask)
                    row = {"fire": name, "map": map_label, "ref": ref_label, "edge_m": edge, "alignment": alignment,
                           "shift_east_m": dx * grid.res_x, "shift_north_m": -dy * grid.res_y,
                           "scored_ha": int(np.count_nonzero(mask)) * grid.px_ha,
                           **metrics(tp, fp, fn, grid.px_ha)}
                    rows.append(row)
            first = min((r for r in rows if r["map"] == map_label and r["ref"] == ref_label and r["alignment"] == "as is"),
                        key=lambda r: r["edge_m"])
            draw(folder / f"{map_label}_vs_{ref_label}.png",
                 f"{name}: {map_label} against {ref_label}   F1 {first['f1']:.2f}   IoU {first['iou']:.2f}"
                 f"   area ratio {first['esa_acc_pct']:.1f} %",
                 map_b, ref_b, base_mask, aoi, background)
    write_rows(folder / "metrics.csv", rows)
    return rows


# ---------------------------------------------------------------- output

def write_rows(path, rows, fields=FIELDS):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def combine(rows):
    """Per map, reference, edge and alignment: the mean over fires (as ESA averages) and the pooled areas."""
    groups = {}
    for row in rows:
        groups.setdefault((row["map"], row["ref"], row["edge_m"], row["alignment"]), []).append(row)
    out = []
    for (map_label, ref_label, edge, alignment), members in groups.items():
        tp = sum(r["tp_ha"] for r in members)
        fp = sum(r["commission_ha"] for r in members)
        fn = sum(r["omission_ha"] for r in members)
        pooled = metrics(tp, fp, fn, 1.0)
        mean = lambda key: float(np.nanmean([r[key] for r in members]))
        out.append({"map": map_label, "ref": ref_label, "edge_m": edge, "alignment": alignment, "fires": len(members),
                    "mean_esa_acc_pct": mean("esa_acc_pct"), "mean_esa_avg_pct": mean("esa_avg_pct"),
                    "mean_f1": mean("f1"), "mean_iou": mean("iou"), "pooled_precision": pooled["precision"],
                    "pooled_recall": pooled["recall"], "pooled_f1": pooled["f1"], "pooled_iou": pooled["iou"]})
    return sorted(out, key=lambda r: (r["ref"], r["map"], r["edge_m"], r["alignment"]))


SHARES = {"precision", "recall", "f1", "iou", "mean_f1", "mean_iou", "pooled_precision", "pooled_recall",
          "pooled_f1", "pooled_iou"}


def table(rows, fields):
    def fmt(key, v):
        if not isinstance(v, float):
            return str(v)
        if math.isnan(v):
            return "n/a"
        if key in SHARES:
            return f"{v:.3f}"
        if key in ("edge_m", "shift_east_m", "shift_north_m"):
            return f"{v:.0f}" if key == "edge_m" else f"{v:.1f}"
        return f"{v:.2f}"
    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    lines += ["| " + " | ".join(fmt(f, r[f]) for f in fields) + " |" for r in rows]
    return "\n".join(lines)


def run(config_path):
    cfg = json.loads(Path(config_path).read_text())
    out = Path(cfg.get("out", "results/compare_burn_maps"))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fire in cfg["fires"].items():
        rows += score_fire(name, fire, cfg, out)
    if not rows:
        raise SystemExit("Nothing was scored.")
    write_rows(out / "all_fires.csv", rows)
    summary = combine(rows)
    summary_fields = ["map", "ref", "edge_m", "alignment", "fires", "mean_esa_acc_pct", "mean_esa_avg_pct",
                      "mean_f1", "mean_iou", "pooled_precision", "pooled_recall", "pooled_f1", "pooled_iou"]
    write_rows(out / "summary.csv", summary, summary_fields)
    fire_fields = ["fire", "map", "ref", "edge_m", "alignment", "shift_east_m", "shift_north_m", "map_ha", "ref_ha",
                   "esa_acc_pct", "esa_omission_pct", "esa_commission_pct", "esa_avg_pct", "precision", "recall",
                   "f1", "iou"]
    text = ("# Per fire\n\n" + table(rows, fire_fields) + "\n\n# All fires\n\n" + table(summary, summary_fields) + "\n")
    (out / "summary.md").write_text(text)
    say("\n" + text)
    say(f"Wrote {out}/: all_fires.csv, summary.csv, summary.md and a figure per pair in each fire's folder.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["template", "run"])
    parser.add_argument("config", nargs="?")
    args = parser.parse_args()
    if args.command == "template":
        print(json.dumps(TEMPLATE, indent=2))
    else:
        if not args.config:
            raise SystemExit("Give the config: python compare_burn_maps.py run fires.json")
        run(args.config)


if __name__ == "__main__":
    main()
