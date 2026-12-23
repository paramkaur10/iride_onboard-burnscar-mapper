"""Stages for the JAG revision (E2, E3, E4, E6), run like the other paper_fill stages:

    PAPER_FILL_BURN=1 python paper_fill/run.py --out results/paper_fill_fresh --stages geoloc,upsample,nullrate,e6sheet

  geoloc    (E2, CPU, ~15 min)  how the burn agreement falls when a map is misplaced by 5-50 m, in 8 directions:
                                (a) the map from L1C against itself shifted; (b) the map from L1B, placed on the L1C
                                grid, shifted, against the map from L1C. Also the shift that best aligns (b). Uses the
                                maps of the L1B test (--l1b-maps, default results/paper_prep).
                                -> geoloc/{shifts,summary,best_shift}.csv, figures/fig_geoloc.pdf, numbers Geo*
  upsample  (E4, CPU, ~30 min)  why the flatsat maps differ from the ground run of the same chips: the network's last
                                x2 upsampling done several ways, the logits rounded to FP16, the input rounded to FP16,
                                and the margin between the two top classes at the pixels that differ. First a check that
                                the network here reproduces the ground run.
                                -> upsample/{interpolate.txt,variants.csv,margin.csv,fig_margin.pdf}, numbers Ups*
  nullrate  (E3, network, ~1 h) how often the Sentinel-2 screen 'confirms' a burn where there is none: each burn outside
                                EFFIS copied to unburnt ground of the same land cover in the same scene (more than
                                --near m from any burn of our map and from any EFFIS perimeter, fully observed), and
                                screened with the same rule as the original.
                                E3_COPIES (default 10) copies per burn, E3_TRIES (default 400) placements tried.
                                -> nullrate/{copies,per_patch,summary}.csv, numbers Null*
  nullrate_dark (E3b, network, ~1-2 h) as nullrate, but each copy is also as dark in the HEO NIR as the burn (median
                                within E3B_TOL, default 15%); and the continuous test: the Sentinel-2 dNBR median of each
                                burn against those of its copies (rank per burn, Fisher; Mann-Whitney over all), for the
                                dark copies and for the copies of nullrate.
                                E3B_COPIES (10), E3B_TRIES (4000). -> nullrate_dark/{copies,originals,summary,rank_dark,
                                rank_e3}.csv, numbers NullDark*
  e6sheet   (E6, CPU, minutes)  one page per burn outside EFFIS and per missed fire (EFFIS >= 5 ha): the HEO image,
                                our map, Sentinel-2 after the fire and its dNBR, for a visual check.
                                -> e6/sheet_outside.pdf, e6/sheet_missed.pdf, e6/items.csv
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import BURN, CLASSES, NODATA, PALETTE, UNSEEN, log, put_numbers, read_csv

WORDS = {0: "Zero", 5: "Five", 10: "Ten", 15: "Fifteen", 20: "Twenty", 30: "Thirty", 50: "Fifty", 100: "Hundred", 150: "HundredFifty", 200: "TwoHundred"}


def _maps_of_l1b_test(ctx):
    d = ctx.p(ctx.a.l1b_maps)
    keys = sorted(p.name[:-len("_map_from_l1c.tif")] for p in d.glob("*_map_from_l1c.tif"))
    return d, [k for k in keys if (d / f"{k}_map_from_l1b_on_l1c_grid.tif").exists()]


# ==== E2: geolocation ==================================================================================================
def _shift(a, dy, dx, fill=NODATA):
    """b[r, c] = a[r - dy, c - dx]: the map moved by (dy, dx) pixels (down, right)."""
    H, W = a.shape
    b = np.full_like(a, fill)
    if abs(dy) >= H or abs(dx) >= W:
        return b
    src_r = slice(max(0, -dy), H - max(0, dy))
    dst_r = slice(max(0, dy), H - max(0, -dy))
    src_c = slice(max(0, -dx), W - max(0, dx))
    dst_c = slice(max(0, dx), W - max(0, -dx))
    b[dst_r, dst_c] = a[src_r, src_c]
    return b


def _burn_agree(ref, test, ref_lab=None, n_lab=0):
    m = (ref < 6) & (test < 6)
    rb, tb = np.isin(ref, BURN) & m, np.isin(test, BURN) & m
    inter, union = int((rb & tb).sum()), int((rb | tb).sum())
    rec = dict(inter_px=inter, union_px=union, iou=inter / union if union else np.nan,
               ref_px=int(rb.sum()), test_px=int(tb.sum()))
    if ref_lab is not None and n_lab:
        from scipy import ndimage
        idx = np.arange(1, n_lab + 1)
        size = ndimage.sum(np.ones(ref_lab.shape, np.uint8), ref_lab, idx)
        over = ndimage.sum(tb.astype(np.uint8), ref_lab, idx)
        rec.update(patches=n_lab, patches_kept=int((over >= 0.5 * size).sum()))
    return rec


def geoloc(ctx):
    """E2."""
    import rasterio
    from scipy import ndimage
    from common import mmu_filter
    out = ctx.d("geoloc")
    d, keys = _maps_of_l1b_test(ctx)
    if not keys:
        log(f"no maps of the L1B test in {d} (*_map_from_l1c.tif with *_map_from_l1b_on_l1c_grid.tif): stage skipped")
        return
    shifts_m = (0, 5, 10, 15, 20, 30, 50, 100, 150, 200)
    dirs = [(round(math.sin(t), 6), round(math.cos(t), 6)) for t in np.arange(8) * math.pi / 4]
    rows, best = [], []
    for key in keys:
        with rasterio.open(d / f"{key}_map_from_l1c.tif") as f:
            mc, Tm = f.read(1), f.transform
        with rasterio.open(d / f"{key}_map_from_l1b_on_l1c_grid.tif") as f:
            mb = f.read(1)
        if mb.shape != mc.shape:
            log(f"{key}: the two maps differ in size {mc.shape} {mb.shape}: left out")
            continue
        px = abs(Tm.a)
        pad = int(math.ceil(max(shifts_m) / px)) + 8
        anyb = np.isin(mc, BURN) | np.isin(mb, BURN)
        if not anyb.any():
            log(f"{key}: no burn in either map: left out")
            continue
        rr, cc = np.where(anyb.any(1))[0], np.where(anyb.any(0))[0]
        r0, r1 = max(0, rr[0] - pad), min(mc.shape[0], rr[-1] + pad + 1)
        c0, c1 = max(0, cc[0] - pad), min(mc.shape[1], cc[-1] + pad + 1)
        mc, mb = mc[r0:r1, c0:c1], mb[r0:r1, c0:c1]               # IoU depends only on the pixels near the burns
        refb = mmu_filter(np.isin(mc, BURN), px * px, ctx.a.mmu)
        lab, n = ndimage.label(refb, structure=np.ones((3, 3), bool))
        for variant, test in (("L1C map, itself shifted", mc), ("L1B map, shifted", mb)):
            for s in shifts_m:
                for k, (sy, sx) in enumerate(dirs if s else dirs[:1]):
                    dy, dx = int(round(s / px * sy)), int(round(s / px * sx))
                    rec = _burn_agree(mc, _shift(test, dy, dx), lab, n)
                    rows.append(dict(scene=key, variant=variant, shift_m=s, direction_deg=45 * k, dy_px=dy, dx_px=dx,
                                     **rec))
        grid = []
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                grid.append((dy, dx, _burn_agree(mc, _shift(mb, dy, dx))["iou"]))
        g = pd.DataFrame(grid, columns=["dy", "dx", "iou"])
        b = g.loc[g.iou.idxmax()]
        i0 = float(g[(g.dy == 0) & (g.dx == 0)].iou.iloc[0])
        best.append(dict(scene=key, px_m=px, best_dy_px=int(b.dy), best_dx_px=int(b.dx),
                         best_shift_m=float(np.hypot(b.dy, b.dx) * px), iou_at_best=float(b.iou), iou_at_zero=i0))
        log(f"{key}: L1B map against L1C map, burn IoU {i0:.3f} as placed, {b.iou:.3f} moved by "
            f"({int(b.dy)}, {int(b.dx)}) px = {best[-1]['best_shift_m']:.1f} m")
        pd.DataFrame(rows).to_csv(out / "shifts.csv", index=False)
    if not rows:
        return
    R = pd.DataFrame(rows)
    B = pd.DataFrame(best)
    B.to_csv(out / "best_shift.csv", index=False)
    has = R[R.ref_px > 0]
    S = has.groupby(["variant", "shift_m"]).agg(inter=("inter_px", "sum"), union=("union_px", "sum"),
                                                 worst=("iou", "min"), patches=("patches", "sum"),
                                                 kept=("patches_kept", "sum")).reset_index()
    S["pooled_iou"] = S.inter / S.union.where(S.union > 0)
    S["patches_kept_share"] = S.kept / S.patches.where(S.patches > 0)
    S.to_csv(out / "summary.csv", index=False)
    log(f"burn IoU (BURN = {BURN}) against the map from L1C, pooled over {R.scene.nunique()} acquisitions and 8 "
        "directions:\n" + S[["variant", "shift_m", "pooled_iou", "worst", "patches_kept_share"]].round(3).to_string(index=False))
    nums = {}
    for v, tag in (("L1C map, itself shifted", "Self"), ("L1B map, shifted", "Lb")):
        for s in shifts_m:
            x = S[(S.variant == v) & (S.shift_m == s)]
            if len(x):
                nums[f"{tag}{WORDS[s]}"] = f"{float(x.pooled_iou.iloc[0]):.2f}"
                nums[f"{tag}Kept{WORDS[s]}"] = f"{100 * float(x.patches_kept_share.iloc[0]):.0f}"
    I0 = (B.iou_at_zero).median()
    nums.update(BestShiftM=f"{B.best_shift_m.median():.1f}", BestShiftMaxM=f"{B.best_shift_m.max():.1f}",
                BestGain=f"{(B.iou_at_best - B.iou_at_zero).median():.2f}", MedianIoUZero=f"{I0:.2f}")
    put_numbers(ctx, "Geo", nums)
    _fig_geoloc(ctx, S, out)


def _fig_geoloc(ctx, S, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        log(f"no figure ({e})")
        return
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for v, c, lab in (("L1C map, itself shifted", "#555555", "Map from L1C, shifted"),
                      ("L1B map, shifted", "#d7191c", "Map from L1B, shifted")):
        x = S[S.variant == v].sort_values("shift_m")
        if len(x):
            ax.plot(x.shift_m, x.pooled_iou, "o-", color=c, ms=3, lw=1.2, label=lab)
            ax.fill_between(x.shift_m, x.worst, x.pooled_iou, color=c, alpha=0.12, lw=0)
    ax.set_xlabel("Shift of the map (m)")
    ax.set_ylabel("Burn IoU against map from L1C")
    ax.set_ylim(0, 1.02)
    ax.margins(x=0.03)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    for p in (out / "fig_geoloc.pdf", ctx.figure("fig_geoloc.pdf")):
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


# ==== E4: the last upsampling of the network, FP16 =====================================================================
def _ov_core():
    try:
        import openvino as ov
        return ov.Core()
    except Exception:
        from openvino.runtime import Core
        return Core()


def interpolate_attributes(xml):
    """The Interpolate layers of the IR with their attributes, from the XML."""
    import xml.etree.ElementTree as ET
    out = []
    for layer in ET.parse(str(xml)).getroot().iter("layer"):
        if layer.get("type") == "Interpolate":
            dd = layer.find("data")
            out.append(dict(name=layer.get("name"), id=layer.get("id"), version=layer.get("version"),
                            **(dd.attrib if dd is not None else {})))
    return out


def _shape(o):
    for f in (lambda: o.get_shape(), lambda: o.shape, lambda: o.get_partial_shape().to_shape()):
        try:
            return tuple(int(v) for v in f())
        except Exception:
            pass
    return ()


class TwoOutputs:
    """The IR with a second output: the logits before its last Interpolate (half resolution)."""

    def __init__(self, xml, settings):
        core = _ov_core()
        model = core.read_model(str(xml))
        node = model.get_results()[0].input_value(0).get_node()
        self.between = []
        while node.get_type_name() not in ("Interpolate", "Parameter"):
            self.between.append(node.get_type_name())
            node = node.input_value(0).get_node()
        if node.get_type_name() != "Interpolate":
            raise RuntimeError("no Interpolate on the path to the output")
        self.interp_name = node.get_friendly_name()
        try:
            self.attrs = {k: str(v) for k, v in dict(node.get_attributes()).items()}
        except Exception:
            self.attrs = {}
        half = node.input_value(0)
        try:
            model.add_outputs(half)
        except Exception:
            model.add_outputs([half])
        self.precision = "CPU default"
        self.compiled = None
        for cfg in ({"INFERENCE_PRECISION_HINT": "f32"}, {"ENFORCE_BF16": "NO"}):
            try:
                self.compiled = core.compile_model(model, "CPU", cfg)
                self.precision = f"{cfg}"
                break
            except Exception:
                continue
        if self.compiled is None:
            self.compiled = core.compile_model(model, "CPU")
        self.request = self.compiled.create_infer_request()
        # the IR as T.Network runs it (CPU default: bf16 on CPUs with native bf16, f32 elsewhere)
        self.dflt = core.compile_model(core.read_model(str(xml)), "CPU")
        self.dflt_request = self.dflt.create_infer_request()
        self.dflt_out = self.dflt.output(0)
        try:
            self.dflt_precision = str(self.dflt.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            self.dflt_precision = "unknown"
        outs = list(self.compiled.outputs)
        self.shape = tuple(int(v) for v in _shape(self.compiled.input(0)))
        T = self.shape[-1]
        self.full = next(o for o in outs if _shape(o)[-1] == T)
        self.half = next(o for o in outs if _shape(o)[-1] == T // 2)
        self.mean = np.asarray(settings["mean"], np.float32)[:, None, None]
        self.std = np.asarray(settings["std"], np.float32)[:, None, None]
        self.clip = float(settings.get("clip", 1.0))

    def prepare(self, block):
        """(C, T, T) reflectance, zero where there is no data -> network input, as T.Network.classify does."""
        empty = (block == 0).all(0)
        x = (np.clip(block, 0.0, self.clip) - self.mean) / self.std
        x[:, empty] = 0.0
        return x.astype(np.float32), empty

    def __call__(self, x):
        r = self.request.infer({0: x[None]})
        return np.asarray(r[self.full])[0], np.asarray(r[self.half])[0]

    def default(self, x):
        return np.asarray(self.dflt_request.infer({0: x[None]})[self.dflt_out])[0]


def _lin(n_in, n_out, mode):
    M = np.zeros((n_out, n_in), np.float64)
    for i in range(n_out):
        if mode == "nearest":
            M[i, min(int(math.floor(i * n_in / n_out)), n_in - 1)] = 1.0
            continue
        if mode == "half_pixel":
            x = (i + 0.5) * n_in / n_out - 0.5
        elif mode == "align_corners":
            x = i * (n_in - 1) / (n_out - 1)
        else:                                                    # asymmetric
            x = i * n_in / n_out
        x = min(max(x, 0.0), n_in - 1.0)
        x0 = int(math.floor(x))
        x1 = min(x0 + 1, n_in - 1)
        w = x - x0
        M[i, x0] += 1 - w
        M[i, x1] += w
    return M.astype(np.float32)


UPS = ["nearest", "half_pixel", "align_corners", "asymmetric"]
VARIANTS = (["IR as delivered (CPU, FP32)"] + [f"x2 upsampling: {m}" for m in UPS]
            + ["IR, logits rounded to FP16", "IR, input rounded to FP16", "IR, CPU default precision"])
MARGIN_BINS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, np.inf]


def _cm(a, b):
    m = (a < 6) & (b < 6)
    return np.bincount(a[m].astype(np.int64) * 6 + b[m], minlength=36).reshape(6, 6)


def upsample(ctx):
    """E4."""
    import rasterio
    from rasterio.windows import Window
    from common import band_indexes, scores
    try:
        import burnscar.flatsat_report as FR
    except Exception as e:
        log(f"burnscar.flatsat_report not importable ({e}): run install_flatsat_report.py first")
        return
    import l1b_l1c_test as T
    T.BURN = tuple(BURN)
    out = ctx.d("upsample")
    run_dir = ctx.p(ctx.a.flatsat)
    zips = sorted(run_dir.glob("service_argos_*.zip")) or sorted(ctx.root.glob("service_argos_*.zip"))
    if not zips:
        log(f"no service_argos_*.zip in {run_dir}: stage skipped")
        return
    fl = FR.load_run(zips[0], run_dir)
    gdir = next((p for p in (ctx.root / "deliveries/flatsat_dryrun/output/L1C-flatsat", ctx.root / "results/argos_record")
                 if p.exists()), None)
    gmaps, _ = FR.ground_maps(gdir, fl["summary"].get("version")) if gdir else ({}, {})
    if not gmaps:
        log("no ground run of the same chips found: stage skipped")
        return
    xml = Path(ctx.a.model) if ctx.a.model else Path(T.delivered_model(ctx.root))
    _, st = (Path(ctx.a.settings), __import__("json").load(open(ctx.a.settings))) if ctx.a.settings \
        else T.delivered_settings(ctx.root)
    lines = [f"IR {xml}"] + [str(a) for a in interpolate_attributes(xml)]
    net = TwoOutputs(xml, st)
    lines += [f"last Interpolate before the output: {net.interp_name}; ops between it and the output: "
              f"{net.between or 'none'}", f"its attributes (OpenVINO): {net.attrs}",
              f"settings: mean {st['mean']}, std {st['std']}, clip {st.get('clip', 1.0)}",
              f"precision here: {net.precision}; CPU default of this machine (as T.Network and the paper_fill maps "
              f"run): {net.dflt_precision}"]
    (out / "interpolate.txt").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    Tt = net.shape[-1]
    Ms = {m: _lin(Tt // 2, Tt, m) for m in UPS}
    try:
        from effis import scenes_table
        scale_of = scenes_table(ctx).drop_duplicates("key").set_index("key").get("scale", pd.Series(dtype=float)).to_dict()
    except Exception:
        scale_of = {}
    cm_f = {v: np.zeros((6, 6), np.int64) for v in VARIANTS}
    cm_g = {v: np.zeros((6, 6), np.int64) for v in VARIANTS}
    cm_fg = np.zeros((6, 6), np.int64)
    nb = len(MARGIN_BINS) - 1
    h_all, h_diff, h_bdiff = np.zeros(nb, np.int64), np.zeros(nb, np.int64), np.zeros(nb, np.int64)
    chips = fl["chips"]
    chips = chips[chips["map"].notna() & chips.chip.isin(list(gmaps))]
    log(f"{len(chips)} chips with a flatsat map and a ground map, {chips.tag.nunique()} scenes")
    for tag, G in chips.groupby("tag", sort=False):
        stack, _ = FR.find_scene(tag, str(ctx.root / "data"))
        if stack is None:
            log(f"{tag}: no image stack in data/heo/images: left out")
            continue
        with rasterio.open(stack) as src:
            off = FR._offset(G, src.transform, src.crs)
            idx = band_indexes(src.descriptions, src.count)
            scale = float(scale_of.get(tag, 4094.0) or 4094.0)
            for c in G.sort_values(["row", "col"]).to_dict("records"):
                with rasterio.open(c["map"]) as f:
                    fmap = f.read(1)
                with rasterio.open(gmaps[c["chip"]]) as f:
                    gmap = f.read(1)
                h, w = min(fmap.shape[0], gmap.shape[0]), min(fmap.shape[1], gmap.shape[1])
                fmap, gmap = fmap[:h, :w], gmap[:h, :w]
                r0, c0 = int(c["row"]) * FR.CHIP + off[0], int(c["col"]) * FR.CHIP + off[1]
                dn = src.read(idx, window=Window(c0, r0, w, h), boundless=True, fill_value=0)
                refl = dn.astype(np.float32) / np.float32(scale)
                del dn
                maps = {v: np.full((h, w), 255, np.uint8) for v in VARIANTS}
                margin = np.full((h, w), np.inf, np.float32)
                for tr in range(0, h, Tt):
                    for tc in range(0, w, Tt):
                        hh, ww = min(Tt, h - tr), min(Tt, w - tc)
                        blk = np.zeros((refl.shape[0], Tt, Tt), np.float32)
                        blk[:, :hh, :ww] = refl[:, tr:tr + hh, tc:tc + ww]
                        if (blk[:, :hh, :ww] == 0).all():
                            continue
                        x, empty = net.prepare(blk)
                        full, half = net(x)
                        ys = {VARIANTS[0]: full}
                        for m in UPS:
                            ys[f"x2 upsampling: {m}"] = np.einsum("ij,cjk,lk->cil", Ms[m], half, Ms[m], optimize=True)
                        ys["IR, logits rounded to FP16"] = full.astype(np.float16)
                        ys["IR, input rounded to FP16"] = net(x.astype(np.float16).astype(np.float32))[0]
                        ys["IR, CPU default precision"] = net.default(x)
                        for v, y in ys.items():
                            k = y.argmax(0).astype(np.uint8)
                            k[empty] = 255
                            maps[v][tr:tr + hh, tc:tc + ww] = k[:hh, :ww]
                        s = np.sort(full, axis=0)
                        mg = (s[-1] - s[-2]).astype(np.float32)
                        mg[empty] = np.inf
                        margin[tr:tr + hh, tc:tc + ww] = mg[:hh, :ww]
                for v in VARIANTS:
                    cm_f[v] += _cm(fmap, maps[v])
                    cm_g[v] += _cm(gmap, maps[v])
                cm_fg += _cm(gmap, fmap)
                both = (fmap < 6) & (gmap < 6) & np.isfinite(margin)
                diff = both & (fmap != gmap)
                bdiff = both & (np.isin(fmap, BURN) != np.isin(gmap, BURN))
                bins = np.clip(np.digitize(margin, MARGIN_BINS[1:-1]), 0, nb - 1)
                h_all += np.bincount(bins[both], minlength=nb)
                h_diff += np.bincount(bins[diff], minlength=nb)
                h_bdiff += np.bincount(bins[bdiff], minlength=nb)
                ok, okd = _cm(gmap, maps[VARIANTS[0]]), _cm(gmap, maps["IR, CPU default precision"])
                log(f"  {c['chip']}: IR here = ground run on {np.trace(ok) / max(ok.sum(), 1):.4%} of the pixels "
                    f"({np.trace(okd) / max(okd.sum(), 1):.4%} at the CPU default precision); "
                    f"flatsat = ground run on {np.trace(_cm(gmap, fmap)) / max(_cm(gmap, fmap).sum(), 1):.4%}")
    if cm_fg.sum() == 0:
        log("nothing compared")
        return
    rows = []
    for v in VARIANTS:
        for ref, cm in (("flatsat", cm_f[v]), ("ground run", cm_g[v])):
            s = scores(cm)
            rows.append(dict(variant=v, against=ref, same=s["same"], burn_iou=s["burn_iou"], fresh_iou=s["fresh_iou"],
                             any_burn_iou=_iou(cm, (1, 2)), differing_px=int(cm.sum() - np.trace(cm)),
                             compared_px=int(cm.sum())))
    s = scores(cm_fg)
    rows.append(dict(variant="flatsat", against="ground run", same=s["same"], burn_iou=s["burn_iou"],
                     fresh_iou=s["fresh_iou"], any_burn_iou=_iou(cm_fg, (1, 2)),
                     differing_px=int(cm_fg.sum() - np.trace(cm_fg)), compared_px=int(cm_fg.sum())))
    V = pd.DataFrame(rows)
    V.to_csv(out / "variants.csv", index=False)
    pd.set_option("display.width", 200)
    log("each way of computing the map against the flatsat map and the ground run (BURN = " + str(BURN) + "):\n"
        + V.round(5).to_string(index=False))
    lab = [f"{MARGIN_BINS[i]:g}-{MARGIN_BINS[i + 1]:g}" for i in range(nb)]
    M = pd.DataFrame(dict(margin=lab, all_px=h_all, flatsat_ne_ground_px=h_diff, burn_status_differs_px=h_bdiff))
    for c in ("all_px", "flatsat_ne_ground_px", "burn_status_differs_px"):
        M[c.replace("_px", "_cum_share")] = M[c].cumsum() / max(M[c].sum(), 1)
    M.to_csv(out / "margin.csv", index=False)
    log("margin between the two top logits (IR on the CPU), at all pixels and where the flatsat differs from the "
        "ground run:\n" + M.round(4).to_string(index=False))
    sanity = V[(V.variant == VARIANTS[0]) & (V.against == "ground run")].iloc[0]
    sd = V[(V.variant == "IR, CPU default precision") & (V.against == "ground run")].iloc[0]
    if sd.same > sanity.same:
        log(f"note: the ground run is closer to the CPU default precision of this machine ({net.dflt_precision}: "
            f"{sd.same:.4%}) than to FP32 ({sanity.same:.4%})")
    if max(sanity.same, sd.same) < 0.999:
        log(f"WARNING: the IR here matches the ground run on {sanity.same:.4%} of the pixels only: the comparison "
            "below is against our CPU run, not the ground run of the application (scale, band order or tiling differ)")
    fl_rows = V[V.against == "flatsat"].set_index("variant")
    best = fl_rows.same.idxmax()
    cum = lambda col, edge: float(M[col.replace("_px", "_cum_share")].iloc[MARGIN_BINS.index(edge) - 1])  # noqa: E731
    put_numbers(ctx, "Ups", {"IrGroundSame": f"{100 * sanity.same:.3f}",
                             "DefaultGroundSame": f"{100 * sd.same:.3f}",
                             "DefaultFlatSame": f"{100 * fl_rows.loc['IR, CPU default precision'].same:.3f}",
                             "IrFlatSame": f"{100 * fl_rows.loc[VARIANTS[0]].same:.3f}",
                             "BestVariant": best.replace("x2 upsampling: ", "").replace("_", " "),
                             "BestFlatSame": f"{100 * fl_rows.loc[best].same:.3f}",
                             "FpSixteenFlatSame": f"{100 * fl_rows.loc['IR, logits rounded to FP16'].same:.3f}",
                             "DiffMarginTenth": f"{100 * cum('flatsat_ne_ground_px', 0.1):.0f}",
                             "AllMarginTenth": f"{100 * cum('all_px', 0.1):.1f}",
                             "BurnDiffMarginTenth": f"{100 * cum('burn_status_differs_px', 0.1):.0f}",
                             "DiffMarginHalf": f"{100 * cum('flatsat_ne_ground_px', 0.5):.0f}",
                             "AllMarginHalf": f"{100 * cum('all_px', 0.5):.1f}"})
    _fig_margin(M, out)


def _iou(cm, cls):
    cls = list(cls)
    tp = cm[np.ix_(cls, cls)].sum()
    u = cm[cls, :].sum() + cm[:, cls].sum() - tp
    return float(tp / u) if u else np.nan


def _fig_margin(M, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    x = np.array(MARGIN_BINS[1:-1] + [4.0])
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for col, c, lab in (("all_cum_share", "#555555", "All pixels"),
                        ("flatsat_ne_ground_cum_share", "#d7191c", "Flatsat differs from ground")):
        ax.plot(x, M[col], "o-", color=c, ms=3, lw=1.2, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Margin between the two top logits")
    ax.set_ylabel("Cumulative share")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_margin.pdf", bbox_inches="tight")
    plt.close(fig)


# ==== E3: null rate of the Sentinel-2 screen ===========================================================================
def _verdict(ctx, f, Tw, mask, crs):
    """The rule of the screen stage, on a patch mask on the grid Tw."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    d = np.full(mask.shape, np.nan, np.float32)
    with rasterio.open(f) as src:
        reproject(rasterio.band(src, 1), d, dst_transform=Tw, dst_crs=crs, dst_nodata=np.nan, src_nodata=np.nan,
                  resampling=Resampling.bilinear)
    v = d[mask]
    ok = np.isfinite(v)
    seen = float(ok.mean())
    share = float((v[ok] >= ctx.a.dnbr).mean()) if ok.any() else np.nan
    verdict = ("unclear" if seen < 0.5 or np.isnan(share) else
               "confirmed" if share >= 0.5 else "not confirmed" if share < 0.2 else "unclear")
    return dict(s2_seen=seen, s2_burnt_share=share, s2_dnbr_median=float(np.median(v[ok])) if ok.any() else np.nan,
                s2=verdict)


def _pool(a, f, how):
    H, W = a.shape
    Hp, Wp = -(-H // f) * f, -(-W // f) * f
    b = np.zeros((Hp, Wp), bool) if how == "any" else np.ones((Hp, Wp), bool)
    b[:H, :W] = a
    b = b.reshape(Hp // f, f, Wp // f, f)
    return b.any((1, 3)) if how == "any" else b.all((1, 3))


def nullrate(ctx):
    """E3."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window, transform as wt
    from scipy import ndimage
    from scipy.stats import beta
    import s2 as S2
    from common import rasterize
    from effis import patch_labels, scenes_table
    from reference import CLC_GROUPS
    try:
        from pystac_client import Client
    except ImportError:
        log("pystac-client is needed: pip install pystac-client")
        return
    out, s2d = ctx.d("nullrate"), ctx.d("nullrate/s2")
    P = read_csv(ctx.out / "effis" / "outside_screened.csv")
    if P is None or not len(P):
        log("no effis/outside_screened.csv (stage screen): stage skipped")
        return
    n_copies = int(os.environ.get("E3_COPIES", 10))
    n_tries = int(os.environ.get("E3_TRIES", 400))
    rng = np.random.default_rng(int(getattr(ctx.a, "seed", 2026)))
    wc = S2.worldcover(getattr(ctx.a, "worldcover", S2.WORLDCOVER))
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg")
    times = scenes_table(ctx).drop_duplicates("key").set_index("key").time.to_dict()
    old = read_csv(out / "copies.csv")
    recs = old.to_dict("records") if old is not None and not ctx.a.force else []
    done = {r["copy_id"] for r in recs if r.get("s2") in ("confirmed", "not confirmed", "unclear")}
    client = Client.open(S2.STAC)
    f = 8                                                       # the placement test runs on 8 x 8 pixel blocks
    for key, G in P.groupby("key", sort=False):
        t = pd.Timestamp(times.get(key, pd.NaT))
        if pd.isna(t):
            log(f"{key}: no date: left out")
            continue
        lab, Tm, crs = patch_labels(ctx, key)
        with rasterio.open(ctx.out / "maps" / f"{key}.tif") as d:
            m = d.read(1)
        H, W = m.shape
        px = abs(Tm.a)
        seen = (m != NODATA) & ~np.isin(m, UNSEEN)
        burn_c = _pool(np.isin(m, (1, 2)), f, "any")             # fresh or old: copies stay away from both
        seen_c = _pool(seen, f, "all")
        Tc = Tm * Tm.scale(f)
        eff_c = rasterize(list(E.to_crs(crs).geometry), burn_c.shape, Tc, all_touched=True)
        far = (ndimage.distance_transform_edt(~burn_c) * px * f > ctx.a.near) & \
              (ndimage.distance_transform_edt(~eff_c) * px * f > ctx.a.near)
        allowed = far & seen_c
        del burn_c, eff_c
        objs = ndimage.find_objects(lab)
        for r in G.itertuples():
            k = int(str(r.patch_id).rsplit("_", 1)[1])
            if k > len(objs) or objs[k - 1] is None:
                continue
            sr, sc = objs[k - 1]
            mask = lab[sr, sc] == k
            h, w = mask.shape
            target = str(getattr(r, "land_cover", "") or "")
            target = "" if target == "nan" else target
            # the original, through the same function (a check of this code against the screen stage)
            fo = ctx.out / "s2" / f"outside_{r.patch_id}_dnbr.tif"
            Two = wt(Window(sc.start, sr.start, w, h), Tm)
            orig = _verdict(ctx, fo, Two, mask, crs) if fo.exists() else dict(s2="no Sentinel-2 dNBR")
            have = [x for x in recs if x["patch_id"] == r.patch_id and x["copy_id"] in done]
            j, tries = len(have), 0
            while j < n_copies and tries < n_tries:
                tries += 1
                if H <= h or W <= w:
                    break
                r0, c0 = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
                if not allowed[r0 // f:(r0 + h - 1) // f + 1, c0 // f:(c0 + w - 1) // f + 1].all():
                    continue
                if not seen[r0:r0 + h, c0:c0 + w][mask].all():
                    continue
                Tw = wt(Window(c0, r0, w, h), Tm)
                cover = ""
                g = wc(Tw, mask.shape, crs)
                if g is not None:
                    cv = g[mask]
                    cv = cv[cv < len(CLC_GROUPS)]
                    cover = CLC_GROUPS[int(np.bincount(cv, minlength=len(CLC_GROUPS)).argmax())] if cv.size else ""
                if target and cover != target:
                    continue
                cid = f"null_{r.patch_id}_{j}"
                (x0, y0), (x1, y1) = Tw * (0, 0), Tw * (w, h)
                b = (min(x0, x1) - 500, min(y0, y1) - 500, max(x0, x1) + 500, max(y0, y1) + 500)
                log(f"{cid}: moved by ({r0 - sr.start}, {c0 - sc.start}) px, {cover or 'land cover unknown'}")
                try:
                    with rasterio.Env(**S2.GDAL_ENV):
                        a2 = S2.one_area(ctx, client, cid, b, crs, t, t - pd.Timedelta(days=60), s2d)
                except Exception as e:
                    a2 = dict(status=f"failed: {str(e)[:120]}")
                rec = dict(patch_id=r.patch_id, key=key, copy_id=cid, area_ha=float(r.area_ha), land_cover=target,
                           copy_land_cover=cover, dy_m=float((r0 - sr.start) * px), dx_m=float((c0 - sc.start) * px),
                           original_s2=getattr(r, "s2", ""), original_recomputed=orig.get("s2"),
                           s2_status=a2.get("status"), pre_date=a2.get("pre_date"), post_date=a2.get("post_date"))
                fd = s2d / f"{cid}_dnbr.tif"
                rec.update(_verdict(ctx, fd, Tw, mask, crs) if a2.get("status") == "ok" and fd.exists()
                           else dict(s2="no Sentinel-2 dNBR"))
                log(f"  {rec['s2']}" + (f" (share {rec['s2_burnt_share']:.2f}, seen {rec['s2_seen']:.2f})"
                                        if "s2_burnt_share" in rec else f" ({rec['s2_status']})"))
                recs = [x for x in recs if x["copy_id"] != cid] + [rec]
                pd.DataFrame(recs).to_csv(out / "copies.csv", index=False)
                j += 1
            if j < n_copies:
                log(f"{r.patch_id}: {j} copies placed in {tries} tries (unburnt, observed, {target or 'any cover'})")
    if wc is not None:
        wc.close()
    if not recs:
        log("no copy screened")
        return
    C = pd.DataFrame(recs)
    C["decided"] = C.s2.isin(["confirmed", "not confirmed"])
    C["conf"] = C.s2 == "confirmed"
    per = C.groupby(["patch_id", "land_cover"]).agg(copies=("copy_id", "count"), decided=("decided", "sum"),
                                                    confirmed=("conf", "sum"), original=("original_s2", "first"),
                                                    original_recomputed=("original_recomputed", "first")).reset_index()
    per["null_rate"] = per.confirmed / per.decided.where(per.decided > 0)
    per.to_csv(out / "per_patch.csv", index=False)

    def upper(k, n):
        return float(beta.ppf(0.975, k + 1, n - k)) if n and k < n else 1.0
    rows = []
    for grp, D in list(C.groupby("land_cover")) + [("all", C)]:
        k, n = int(D.conf.sum()), int(D.decided.sum())
        rows.append(dict(land_cover=grp, copies=len(D), decided=n, confirmed=k, null_rate=k / n if n else np.nan,
                         upper95=upper(k, n), unclear=int((D.s2 == "unclear").sum()),
                         no_s2=int((~D.s2.isin(['confirmed', 'not confirmed', 'unclear'])).sum())))
    Sm = pd.DataFrame(rows)
    Sm.to_csv(out / "summary.csv", index=False)
    p = per[per.decided > 0]
    conf_orig = p[p.original == "confirmed"]
    prod = float(np.prod(conf_orig.null_rate)) if len(conf_orig) else np.nan
    a = Sm[Sm.land_cover == "all"].iloc[0]
    n_orig = len(conf_orig)
    log("Sentinel-2 screen on copies of the burns outside EFFIS, moved to unburnt ground (same rule as screen):\n"
        + Sm.round(3).to_string(index=False) + "\nper burn:\n" + per.round(3).to_string(index=False)
        + f"\nchance that all {n_orig} confirmed originals are confirmed by chance: product of their null rates "
          f"{prod:.2g}; with the pooled rate {a.null_rate:.3f}: {a.null_rate ** n_orig:.2g}; with its 95% upper "
          f"bound {a.upper95:.3f}: {a.upper95 ** n_orig:.2g}")
    if (per.original != per.original_recomputed).any():
        log("note: for some originals this code's verdict differs from effis/outside_screened.csv (see per_patch.csv)")
    nums = {"Copies": int(a.copies), "Decided": int(a.decided), "Confirmed": int(a.confirmed),
            "RatePct": f"{100 * a.null_rate:.0f}" if np.isfinite(a.null_rate) else "--",
            "UpperPct": f"{100 * a.upper95:.0f}", "Originals": n_orig,
            "AllByChance": f"{a.upper95 ** n_orig:.1g}" if n_orig else "--",
            "ProductRates": f"{prod:.1g}" if np.isfinite(prod) else "--"}
    for grp, tag in (("agriculture", "Crop"), ("forest", "Forest"), ("shrub", "Shrub"), ("other natural", "Natural")):
        x = Sm[Sm.land_cover == grp]
        if len(x) and x.decided.iloc[0]:
            nums[f"{tag}RatePct"] = f"{100 * x.null_rate.iloc[0]:.0f}"
            nums[f"{tag}Decided"] = int(x.decided.iloc[0])
    put_numbers(ctx, "Null", nums)


# ==== E3b: the null test with dark-matched copies ======================================================================
def _heo_median(read, Tm, sr, sc, mask):
    """Median reflectance (NIR, red, green) of the HEO image over a patch mask whose box starts at row sr, col sc."""
    from rasterio.windows import Window
    h, w = mask.shape
    x = read(Window(sc, sr, w, h))
    v = x[:, mask]
    v = v[:, (v > 0).all(0)]
    return np.median(v, axis=1) if v.shape[1] else np.full(3, np.nan)


def _rank_tests(orig, copies):
    """orig: {patch: dNBR median}; copies: {patch: [dNBR medians]}. Per burn p = (1 + #copies >= original)/(n + 1);
    Fisher's combination of the per-burn p; one-sided Mann-Whitney of originals against all copies."""
    from scipy.stats import chi2, mannwhitneyu
    rows = []
    for k, o in orig.items():
        c = np.asarray([v for v in copies.get(k, []) if np.isfinite(v)])
        if not np.isfinite(o) or not c.size:
            continue
        ge = int((c >= o).sum())
        rows.append(dict(patch_id=k, original=o, copies=len(c), copies_median=float(np.median(c)),
                         copies_max=float(c.max()), copies_at_or_above=ge, rank_first=ge == 0,
                         p=(1 + ge) / (len(c) + 1)))
    R = pd.DataFrame(rows)
    if not len(R):
        return R, {}
    X = float(-2 * np.log(R.p).sum())
    allc = np.concatenate([[v for v in copies[k] if np.isfinite(v)] for k in R.patch_id])
    mw = mannwhitneyu(R.original, allc, alternative="greater")
    return R, dict(burns=len(R), copies=int(R.copies.sum()), first=int(R.rank_first.sum()),
                   fisher_p=float(chi2.sf(X, 2 * len(R))), mw_p=float(mw.pvalue),
                   orig_median=float(R.original.median()), copies_median=float(np.median(allc)))


def nullrate_dark(ctx):
    """E3b."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window, transform as wt
    from scipy import ndimage
    from scipy.stats import beta
    import s2 as S2
    from common import rasterize
    from effis import patch_labels, scene_rgb, scenes_table
    from reference import CLC_GROUPS
    try:
        from pystac_client import Client
    except ImportError:
        log("pystac-client is needed: pip install pystac-client")
        return
    out, s2d = ctx.d("nullrate_dark"), ctx.d("nullrate_dark/s2")
    P = read_csv(ctx.out / "effis" / "outside_screened.csv")
    if P is None or not len(P):
        log("no effis/outside_screened.csv (stage screen): stage skipped")
        return
    n_copies = int(os.environ.get("E3B_COPIES", 10))
    n_tries = int(os.environ.get("E3B_TRIES", 4000))
    tol = float(os.environ.get("E3B_TOL", 0.15))               # NIR median of the copy within +-15% of the burn's
    rng = np.random.default_rng(int(getattr(ctx.a, "seed", 2026)) + 1)
    wc = S2.worldcover(getattr(ctx.a, "worldcover", S2.WORLDCOVER))
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg")
    S = scenes_table(ctx).drop_duplicates("key")
    times = S.set_index("key").time.to_dict()
    old = read_csv(out / "copies.csv")
    recs = old.to_dict("records") if old is not None and not ctx.a.force else []
    done = {r["copy_id"] for r in recs if r.get("s2") in ("confirmed", "not confirmed", "unclear")}
    origs = {}
    client = Client.open(S2.STAC)
    f = 8
    for key, G in P.groupby("key", sort=False):
        t = pd.Timestamp(times.get(key, pd.NaT))
        srow = S[S.key == key]
        if pd.isna(t) or not len(srow):
            log(f"{key}: no date or not in the scene table: left out")
            continue
        lab, Tm, crs = patch_labels(ctx, key)
        with rasterio.open(ctx.out / "maps" / f"{key}.tif") as d:
            m = d.read(1)
        H, W = m.shape
        px = abs(Tm.a)
        seen = (m != NODATA) & ~np.isin(m, UNSEEN)
        burn_c = _pool(np.isin(m, (1, 2)), f, "any")
        seen_c = _pool(seen, f, "all")
        Tc = Tm * Tm.scale(f)
        eff_c = rasterize(list(E.to_crs(crs).geometry), burn_c.shape, Tc, all_touched=True)
        far = (ndimage.distance_transform_edt(~burn_c) * px * f > ctx.a.near) & \
              (ndimage.distance_transform_edt(~eff_c) * px * f > ctx.a.near)
        allowed = far & seen_c
        del burn_c, eff_c
        objs = ndimage.find_objects(lab)
        with scene_rgb(ctx, next(srow.itertuples())) as read:
            for r in G.itertuples():
                k = int(str(r.patch_id).rsplit("_", 1)[1])
                if k > len(objs) or objs[k - 1] is None:
                    continue
                sr, sc = objs[k - 1]
                mask = lab[sr, sc] == k
                h, w = mask.shape
                target = str(getattr(r, "land_cover", "") or "")
                target = "" if target == "nan" else target
                nir_o, red_o, grn_o = _heo_median(read, Tm, sr.start, sc.start, mask)
                fo = ctx.out / "s2" / f"outside_{r.patch_id}_dnbr.tif"
                Two = wt(Window(sc.start, sr.start, w, h), Tm)
                orig = _verdict(ctx, fo, Two, mask, crs) if fo.exists() else dict(s2="no Sentinel-2 dNBR")
                origs[r.patch_id] = dict(patch_id=r.patch_id, key=key, area_ha=float(r.area_ha), land_cover=target,
                                         nir=float(nir_o), red=float(red_o), green=float(grn_o), **orig)
                log(f"{r.patch_id}: {target or 'any cover'}, HEO NIR {nir_o:.3f} red {red_o:.3f}; Sentinel-2 "
                    f"{orig.get('s2')}, dNBR median {orig.get('s2_dnbr_median', np.nan):.3f}")
                if not np.isfinite(nir_o):
                    continue
                have = [x for x in recs if x["patch_id"] == r.patch_id and x["copy_id"] in done]
                j, tries, dark_seen = len(have), 0, 0
                while j < n_copies and tries < n_tries:
                    tries += 1
                    if H <= h or W <= w:
                        break
                    r0, c0 = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
                    if not allowed[r0 // f:(r0 + h - 1) // f + 1, c0 // f:(c0 + w - 1) // f + 1].all():
                        continue
                    if not seen[r0:r0 + h, c0:c0 + w][mask].all():
                        continue
                    nir_c, red_c, grn_c = _heo_median(read, Tm, r0, c0, mask)
                    if not (np.isfinite(nir_c) and abs(nir_c / nir_o - 1) <= tol):
                        continue
                    dark_seen += 1
                    Tw = wt(Window(c0, r0, w, h), Tm)
                    cover = ""
                    g = wc(Tw, mask.shape, crs)
                    if g is not None:
                        cv = g[mask]
                        cv = cv[cv < len(CLC_GROUPS)]
                        cover = CLC_GROUPS[int(np.bincount(cv, minlength=len(CLC_GROUPS)).argmax())] if cv.size else ""
                    if target and cover != target:
                        continue
                    cid = f"dark_{r.patch_id}_{j}"
                    (x0, y0), (x1, y1) = Tw * (0, 0), Tw * (w, h)
                    b = (min(x0, x1) - 500, min(y0, y1) - 500, max(x0, x1) + 500, max(y0, y1) + 500)
                    log(f"{cid}: moved by ({r0 - sr.start}, {c0 - sc.start}) px, {cover or 'land cover unknown'}, "
                        f"NIR {nir_c:.3f} ({nir_c / nir_o - 1:+.0%})")
                    try:
                        with rasterio.Env(**S2.GDAL_ENV):
                            a2 = S2.one_area(ctx, client, cid, b, crs, t, t - pd.Timedelta(days=60), s2d)
                    except Exception as e:
                        a2 = dict(status=f"failed: {str(e)[:120]}")
                    rec = dict(patch_id=r.patch_id, key=key, copy_id=cid, area_ha=float(r.area_ha), land_cover=target,
                               copy_land_cover=cover, dy_m=float((r0 - sr.start) * px), dx_m=float((c0 - sc.start) * px),
                               nir_original=float(nir_o), nir_copy=float(nir_c), red_original=float(red_o),
                               red_copy=float(red_c), original_s2=orig.get("s2"),
                               original_dnbr_median=orig.get("s2_dnbr_median", np.nan),
                               s2_status=a2.get("status"), pre_date=a2.get("pre_date"), post_date=a2.get("post_date"))
                    fd = s2d / f"{cid}_dnbr.tif"
                    rec.update(_verdict(ctx, fd, Tw, mask, crs) if a2.get("status") == "ok" and fd.exists()
                               else dict(s2="no Sentinel-2 dNBR"))
                    log(f"  {rec['s2']}" + (f" (share {rec['s2_burnt_share']:.2f}, dNBR median "
                                            f"{rec['s2_dnbr_median']:.3f})" if "s2_burnt_share" in rec
                                            else f" ({rec['s2_status']})"))
                    recs = [x for x in recs if x["copy_id"] != cid] + [rec]
                    pd.DataFrame(recs).to_csv(out / "copies.csv", index=False)
                    j += 1
                if j < n_copies:
                    log(f"{r.patch_id}: {j} dark copies in {tries} tries ({dark_seen} places as dark as the burn; "
                        f"unburnt, observed, {target or 'any cover'})")
    if wc is not None:
        wc.close()
    O = pd.DataFrame(list(origs.values()))
    O.to_csv(out / "originals.csv", index=False)
    if not recs:
        log("no dark copy screened")
        return
    C = pd.DataFrame(recs)
    C["decided"] = C.s2.isin(["confirmed", "not confirmed"])
    C["conf"] = C.s2 == "confirmed"
    ok = C.s2.isin(["confirmed", "not confirmed", "unclear"])

    def upper(k, n):
        return float(beta.ppf(0.975, k + 1, n - k)) if n and k < n else 1.0
    rows = []
    for grp, D in list(C.groupby("land_cover")) + [("all", C)]:
        k, n = int(D.conf.sum()), int(D.decided.sum())
        rows.append(dict(land_cover=grp, copies=len(D), decided=n, confirmed=k, null_rate=k / n if n else np.nan,
                         upper95=upper(k, n), unclear=int((D.s2 == "unclear").sum()), no_s2=int((~ok[D.index]).sum()),
                         nir_ratio_median=float(np.median(D.nir_copy / D.nir_original))))
    Sm = pd.DataFrame(rows)
    Sm.to_csv(out / "summary.csv", index=False)
    # continuous dNBR: each original against its dark copies, and (for comparison) against the copies of E3
    orig = {r.patch_id: float(r.s2_dnbr_median) for r in O.itertuples() if "s2_dnbr_median" in O and
            r.s2 in ("confirmed", "not confirmed", "unclear")}
    dark = C[ok].groupby("patch_id").s2_dnbr_median.apply(list).to_dict()
    Rd, td = _rank_tests(orig, dark)
    Rd.to_csv(out / "rank_dark.csv", index=False)
    lines = [f"dark-matched copies: {td}"]
    C3 = read_csv(ctx.out / "nullrate" / "copies.csv")
    t3 = {}
    if C3 is not None and "s2_dnbr_median" in C3:
        ok3 = C3.s2.isin(["confirmed", "not confirmed", "unclear"])
        R3, t3 = _rank_tests(orig, C3[ok3].groupby("patch_id").s2_dnbr_median.apply(list).to_dict())
        R3.to_csv(out / "rank_e3.csv", index=False)
        lines.append(f"E3 copies (same cover, any brightness): {t3}")
    a = Sm[Sm.land_cover == "all"].iloc[0]
    log("Sentinel-2 screen on copies as dark in the HEO NIR as the burn (within "
        f"{tol:.0%}), unburnt, same land cover:\n" + Sm.round(3).to_string(index=False)
        + "\noriginals:\n" + O.round(3).to_string(index=False)
        + "\nper burn, dNBR median of the original against its dark copies:\n" + Rd.round(3).to_string(index=False)
        + "\n" + "\n".join(lines))
    nums = {"Copies": int(a.copies), "Decided": int(a.decided), "Confirmed": int(a.confirmed),
            "RatePct": f"{100 * a.null_rate:.0f}" if np.isfinite(a.null_rate) else "--",
            "UpperPct": f"{100 * a.upper95:.0f}", "TolPct": f"{100 * tol:.0f}"}
    if td:
        nums.update({"Burns": td["burns"], "RankCopies": td["copies"], "First": td["first"],
                     "FisherP": f"{td['fisher_p']:.2g}", "MwP": f"{td['mw_p']:.2g}",
                     "OrigDnbr": f"{td['orig_median']:.2f}", "CopyDnbr": f"{td['copies_median']:.2f}"})
    if t3:
        nums.update({"EThreeFirst": t3["first"], "EThreeFisherP": f"{t3['fisher_p']:.2g}",
                     "EThreeMwP": f"{t3['mw_p']:.2g}", "EThreeCopyDnbr": f"{t3['copies_median']:.2f}"})
    put_numbers(ctx, "NullDark", nums)


# ==== E6: sheets for a visual check ====================================================================================
def _stretch(x):
    ok = np.isfinite(x).all(0) & (x > 0).any(0)
    if not ok.any():
        return np.zeros(x.shape[1:] + (3,))
    lo, hi = np.percentile(x[:, ok], [2, 98], axis=1)
    y = np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1).transpose(1, 2, 0)
    y[~ok] = 1.0
    return y


def _on_grid(f, Tw, shape, crs, bands=1):
    import rasterio
    from rasterio.warp import Resampling, reproject
    d = np.full((bands,) + tuple(shape), np.nan, np.float32)
    with rasterio.open(f) as src:
        for b in range(min(bands, src.count)):
            reproject(rasterio.band(src, b + 1), d[b], dst_transform=Tw, dst_crs=crs, dst_nodata=np.nan,
                      src_nodata=np.nan, resampling=Resampling.bilinear)
    return d


def e6sheet(ctx):
    """E6."""
    import geopandas as gpd
    import rasterio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from rasterio.windows import Window, from_bounds, transform as wt
    from scipy import ndimage
    from effis import patch_labels, scene_rgb, scenes_table
    out = ctx.d("e6")
    S = scenes_table(ctx).drop_duplicates("key")
    items = []
    P = read_csv(ctx.out / "effis" / "outside_screened.csv")
    if P is None:
        P = read_csv(ctx.out / "effis" / "outside_patches.csv")
    if P is not None:
        for r in P.itertuples():
            items.append(dict(kind="outside", key=r.key, id=str(r.patch_id), area_ha=float(r.area_ha),
                              info=f"{getattr(r, 'land_cover', '')}; Sentinel-2: {getattr(r, 's2', '?')} "
                                   f"(share {getattr(r, 's2_burnt_share', np.nan):.2f}); VIIRS "
                                   f"{int(getattr(r, 'viirs_n', 0) or 0) if pd.notna(getattr(r, 'viirs_n', 0)) else '?'}",
                              s2=ctx.out / "s2" / f"outside_{r.patch_id}"))
    F = read_csv(ctx.out / "effis" / "fires.csv")
    E = gpd.read_file(ctx.out / "scenes" / "effis.gpkg") if (ctx.out / "scenes" / "effis.gpkg").exists() else None
    if E is not None:
        E["fire_id"] = E.fire_id.astype(str)
    if F is not None:
        F = F[F.observed.astype(bool) & (F.area_ha >= 5) & ~F.detected.astype(bool)]
        for r in F.itertuples():
            items.append(dict(kind="missed", key=r.key, id=str(r.fire_id), area_ha=float(r.area_ha),
                              info=f"fire {pd.Timestamp(r.fire_date):%d %b}, image {r.delay_days:.0f} d later; "
                                   f"{r.inside_ha:.1f} ha mapped inside; cloud {100 * r.cloud_share:.0f}%",
                              s2=ctx.out / "s2" / f"effis_{r.fire_id}"))
    if not items:
        log("nothing to show")
        return
    cmap = ListedColormap(PALETTE)
    pages = {"outside": PdfPages(out / "sheet_outside.pdf"), "missed": PdfPages(out / "sheet_missed.pdf")}
    rows = []
    for key, I in pd.DataFrame(items).groupby("key", sort=False):
        srow = S[S.key == key]
        if not len(srow):
            log(f"{key}: not in the scene table: left out")
            continue
        fm = ctx.out / "maps" / f"{key}.tif"
        if not fm.exists():
            log(f"{key}: no map: left out")
            continue
        with rasterio.open(fm) as d:
            Tm, crs, H, W = d.transform, d.crs, d.height, d.width
        try:
            lab, _, _ = patch_labels(ctx, key)
            objs = ndimage.find_objects(lab)
        except Exception:
            lab, objs = None, []
        with scene_rgb(ctx, next(srow.itertuples())) as read:
            for it in I.to_dict("records"):
                perim = None
                if it["kind"] == "outside" and lab is not None:
                    k = int(it["id"].rsplit("_", 1)[1])
                    if k > len(objs) or objs[k - 1] is None:
                        continue
                    sr, sc = objs[k - 1]
                    r0, r1, c0, c1 = sr.start, sr.stop, sc.start, sc.stop
                else:
                    if E is None or not (E.fire_id == it["id"]).any():
                        continue
                    perim = E[E.fire_id == it["id"]].to_crs(crs)
                    win = from_bounds(*perim.total_bounds, transform=Tm)
                    r0, c0 = int(win.row_off), int(win.col_off)
                    r1, c1 = r0 + int(math.ceil(win.height)), c0 + int(math.ceil(win.width))
                side = max(r1 - r0, c1 - c0) + 240                 # 300 m around at 2.5 m
                rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
                R0, C0 = max(0, min(H - side, rc - side // 2)), max(0, min(W - side, cc - side // 2))
                hh, ww = min(side, H - R0), min(side, W - C0)
                w_ = Window(C0, R0, ww, hh)
                Tw = wt(w_, Tm)
                with rasterio.open(fm) as d:
                    m = d.read(1, window=w_)
                rgb = _stretch(read(w_).astype(np.float32))
                fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2))
                ext = (0, ww * abs(Tm.a) / 1000, 0, hh * abs(Tm.a) / 1000)
                ax[0].imshow(rgb, extent=ext)
                ax[0].set_title("HEO (NIR, red, green)", fontsize=7)
                mm = np.where(m < 6, m, np.nan)
                ax[1].imshow(mm, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest", extent=ext)
                ax[1].set_title("Our map", fontsize=7)
                burn = np.isin(m, BURN).astype(float)
                pm = None
                if perim is not None:
                    from rasterio.features import rasterize as rz
                    pm = rz([(g, 1) for g in perim.geometry], out_shape=(hh, ww), transform=Tw).astype(float)
                fp, fd = Path(str(it["s2"]) + "_post.tif"), Path(str(it["s2"]) + "_dnbr.tif")
                if fp.exists():
                    ax[2].imshow(_stretch(_on_grid(fp, Tw, (hh, ww), crs, 3)), extent=ext)
                    ax[2].set_title("Sentinel-2 after (B12, B8, red)", fontsize=7)
                else:
                    ax[2].text(0.5, 0.5, "no Sentinel-2", ha="center", va="center", transform=ax[2].transAxes, fontsize=7)
                if fd.exists():
                    dn = _on_grid(fd, Tw, (hh, ww), crs)[0]
                    im = ax[3].imshow(dn, cmap="RdYlGn_r", vmin=-0.3, vmax=0.6, extent=ext)
                    ax[3].set_title("Sentinel-2 dNBR", fontsize=7)
                    cb = fig.colorbar(im, ax=ax[3], fraction=0.046, pad=0.02)
                    cb.ax.tick_params(labelsize=6)
                else:
                    ax[3].text(0.5, 0.5, "no dNBR", ha="center", va="center", transform=ax[3].transAxes, fontsize=7)
                for i_, a_ in enumerate(ax):                           # our burn (red/black), EFFIS (yellow)
                    if burn.any():
                        a_.contour(burn, levels=[0.5], colors="black" if i_ == 1 else "red", linewidths=0.6,
                                   extent=ext, origin="upper")
                    if pm is not None and pm.any():
                        a_.contour(pm, levels=[0.5], colors="yellow" if i_ != 3 else "blue", linewidths=0.8,
                                   extent=ext, origin="upper")
                    a_.set_xticks([])
                    a_.set_yticks([])
                ax[0].set_xlabel(f"{ext[1]:.1f} km wide", fontsize=6)
                fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PALETTE, CLASSES)], loc="lower center",
                           ncol=6, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
                what = "Burn outside EFFIS" if it["kind"] == "outside" else "EFFIS fire missed"
                fig.suptitle(f"{what} {it['id']} ({it['area_ha']:.1f} ha), {key}: {it['info']}\n"
                             "red/black: our burn; yellow (blue on dNBR): EFFIS perimeter", fontsize=7)
                fig.tight_layout(rect=(0, 0.05, 1, 0.95))
                pages[it["kind"]].savefig(fig)
                fig.savefig(out / f"{it['kind']}_{it['id']}.png", dpi=150)
                plt.close(fig)
                rows.append(dict(kind=it["kind"], id=it["id"], key=key, area_ha=it["area_ha"], info=it["info"],
                                 png=f"{it['kind']}_{it['id']}.png", your_verdict=""))
    for p in pages.values():
        p.close()
    pd.DataFrame(rows).to_csv(out / "items.csv", index=False)
    log(f"{len(rows)} items: e6/sheet_outside.pdf, e6/sheet_missed.pdf (and one PNG each); "
        "write your verdict in e6/items.csv (column your_verdict)")


STAGES = {"geoloc": geoloc, "upsample": upsample, "nullrate": nullrate, "nullrate_dark": nullrate_dark,
          "e6sheet": e6sheet}
