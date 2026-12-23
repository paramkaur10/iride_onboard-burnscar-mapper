"""Stage l1b (CPU with OpenVINO, about an hour): what Table 7 and Table A.1 still miss.

  tables/tab_l1b_l1c.tex  Table 7 with every cell, from the summary of the L1B test (results/paper_prep/summary.csv)
  l1b/offsets.csv         band offsets left after the conversion, against the burn IoU and the burnt area
  l1b/roundtrip.csv       the floor of the L1B-L1C comparison. The map from L1C is compared with:
                            (a) itself, after a nearest-neighbour round trip to the 2.85 m pixel and back;
                            (b) the map of the L1C resampled to 2.85 m (bilinear), placed back;
                            (c) the map of the L1C shifted by half a pixel.
  l1b/shifts.csv          sub-pixel misregistration of the L1B: red edge or NIR shifted by 0.5, 1, 1.5 (NIR also 2) px,
                          against the map of the properly converted L1B (as the stress test)
  tables/tab_stress.tex   Table A.1 with the burnt-area ratios and the sub-pixel rows
  tables/tab_esun.tex     E_sun per satellite and band (supplement)
"""
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from common import BURN, log, num, put_numbers, read_csv, write_rows

NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
LAB = {"no sun term (U = 1)": "No sun-distance/elevation term ($U = 1$)",
       "one E_sun for all bands": "One $E_{\\mathrm{sun}}$ for all bands",
       "raw L1B values / 4094, no conversion": "Raw L1B values, no conversion",
       "all bands x 0.8": "All bands $\\times$ 0.8", "all bands x 0.9": "All bands $\\times$ 0.9",
       "all bands x 1.1": "All bands $\\times$ 1.1", "all bands x 1.2": "All bands $\\times$ 1.2",
       "NIR only x 0.9": "NIR $\\times$ 0.9", "NIR only x 1.1": "NIR $\\times$ 1.1",
       "red edge 0.5 px off": "Red edge shifted 0.5 px", "red edge 1 px off": "Red edge shifted 1 px",
       "red edge 1.5 px off": "Red edge shifted 1.5 px", "red edge 2 px off": "Red edge shifted 2 px",
       "red edge 5 px off": "Red edge shifted 5 px", "red edge 10 px off": "Red edge shifted 10 px",
       "NIR 0.5 px off": "NIR shifted 0.5 px", "NIR 1 px off": "NIR shifted 1 px", "NIR 1.5 px off": "NIR shifted 1.5 px",
       "NIR 2 px off": "NIR shifted 2 px",
       "resolution 5.7 m": "Resolution 5.7\\,m", "resolution 11.4 m": "Resolution 11.4\\,m",
       "noise 1% reflectance": "Noise, $\\sigma = 0.01$", "noise 3% reflectance": "Noise, $\\sigma = 0.03$",
       "noise 1 x measured": "Noise, 1$\\times$ measured", "noise 2 x measured": "Noise, 2$\\times$ measured",
       "noise 4 x measured": "Noise, 4$\\times$ measured", "noise 8 x measured": "Noise, 8$\\times$ measured",
       "red edge not binned (noise x 2)": "Red edge not binned (noise $\\times$ 2)"}
BLOCKS = [["no sun term (U = 1)", "one E_sun for all bands", "raw L1B values / 4094, no conversion"],
          ["all bands x 0.8", "all bands x 0.9", "all bands x 1.1", "all bands x 1.2", "NIR only x 0.9", "NIR only x 1.1"],
          ["red edge 0.5 px off", "red edge 1 px off", "red edge 1.5 px off", "red edge 2 px off", "red edge 5 px off",
           "red edge 10 px off", "NIR 0.5 px off", "NIR 1 px off", "NIR 1.5 px off", "NIR 2 px off"],
          ["resolution 5.7 m", "resolution 11.4 m"],
          ["noise 1% reflectance", "noise 3% reflectance", "noise 1 x measured", "noise 2 x measured",
           "noise 4 x measured", "noise 8 x measured", "red edge not binned (noise x 2)"]]


def acq_label(key):
    sat, t = key.split("_")
    return f"{sat}, {pd.Timestamp(t[:8]).strftime('%-d %b')}"


# ---- Table 7 from the summary of the L1B test ------------------------------------------------------------------------
def table7(ctx, S):
    rows, allr, tc, tb, I, U, I2, U2 = [], [], 0.0, 0.0, 0, 0, 0, 0
    for key, r in S.iterrows():
        rr = [float(r[f"refl_ratio_{b}_u_l1c"]) for b in NAMES if f"refl_ratio_{b}_u_l1c" in r and pd.notna(r[f"refl_ratio_{b}_u_l1c"])]
        allr += rr
        sc = float(r.get("l1b_u_calc_same_class", np.nan))
        c, b = float(r.l1c_burn_ha), float(r.l1b_u_calc_burn_ha)
        tc, tb = tc + c, tb + b
        I += r.get("l1b_u_calc_burn_inter_px", 0)
        U += r.get("l1b_u_calc_burn_union_px", 0)
        I2 += r.get("l1b_u_calc_2p5m_burn_inter_px", 0)
        U2 += r.get("l1b_u_calc_2p5m_burn_union_px", 0)
        rows.append(f"{acq_label(key)} & {float(r.u_calc_over_l1c):.3f} & "
                    f"{min(rr):.3f}--{max(rr):.3f} & {float(r.geometry_residual_px):.2f} & "
                    f"{100 * sc:.2f}{'$^{a}$' if sc < 0.95 else ''} & {c:.1f} & {b:.1f} & "
                    f"{float(r.l1b_u_calc_burn_iou):.2f} & {num(r.get('l1b_u_calc_2p5m_burn_iou'))} \\\\")
    rows += ["\\midrule", f"All (pooled) & & {min(allr):.3f}--{max(allr):.3f} & & & {tc:.1f} & {tb:.1f} & "
                          f"{num(I / U if U else np.nan)} & {num(I2 / U2 if U2 else np.nan)} \\\\"]
    write_rows(ctx.table("tab_l1b_l1c.tex"), rows)
    put_numbers(ctx, "Lb", {"AreaLOneC": f"{tc:.1f}", "AreaLOneB": f"{tb:.1f}", "AreaDiff": f"{100 * (tb / tc - 1):+.0f}",
                            "IoU": num(I / U if U else np.nan), "IoUTwoFive": num(I2 / U2 if U2 else np.nan)})
    if "convert_s_per_4096_chip" in S:
        v = pd.to_numeric(S.convert_s_per_4096_chip, errors="coerce")
        put_numbers(ctx, "Lb", {"ConvertChipS": f"{v.median():.1f}", "ConvertChipSmax": f"{v.max():.1f}"})


def offsets(ctx, S, out):
    recs = []
    for key, r in S.iterrows():
        best, band = 0.0, ""
        for b in NAMES:
            v = r.get(f"shift_{b}_px")
            m = re.match(r"\s*([-+]?[\d.]+)\s*/\s*([-+]?[\d.]+)", str(v)) if isinstance(v, str) else None
            if m:
                mag = float(np.hypot(float(m.group(1)), float(m.group(2))))
                if mag > best:
                    best, band = mag, b
        recs.append(dict(acquisition=key, max_offset_px=best, band=band, burn_iou=float(r.l1b_u_calc_burn_iou),
                         l1c_burn_ha=float(r.l1c_burn_ha)))
    d = pd.DataFrame(recs)
    d.to_csv(out / "offsets.csv", index=False)
    from scipy.stats import spearmanr
    ro = spearmanr(d.max_offset_px, d.burn_iou).statistic if len(d) > 2 else np.nan
    ra = spearmanr(d.l1c_burn_ha, d.burn_iou).statistic if len(d) > 2 else np.nan
    log("band offsets after the conversion against the burn IoU (L1B against L1C):\n" + d.round(3).to_string(index=False)
        + f"\nSpearman: offset {ro:.2f}, burnt area {ra:.2f}")
    put_numbers(ctx, "Lb", {"RhoOffset": f"{ro:.2f}", "RhoArea": f"{ra:.2f}"})


# ---- round trips and sub-pixel shifts --------------------------------------------------------------------------------
def nearest_idx(n_from, z):
    """Indexes (nearest, pixel centres) of a grid z times as many pixels as n_from, into n_from."""
    n_to = int(round(n_from * z))
    return np.clip(np.floor((np.arange(n_to) + 0.5) / z).astype(np.int64), 0, n_from - 1)


def roundtrip_map(m, z):
    """Nearest round trip of a class map to a grid z times as fine and back."""
    H, W = m.shape
    ri, ci = nearest_idx(H, z), nearest_idx(W, z)
    small = m[np.ix_(ri, ci)]
    rb = np.clip(np.floor((np.arange(H) + 0.5) * z).astype(np.int64), 0, len(ri) - 1)
    cb = np.clip(np.floor((np.arange(W) + 0.5) * z).astype(np.int64), 0, len(ci) - 1)
    return small[np.ix_(rb, cb)]


def back_to(m_small, shape, z):
    H, W = shape
    rb = np.clip(np.floor((np.arange(H) + 0.5) * z).astype(np.int64), 0, m_small.shape[0] - 1)
    cb = np.clip(np.floor((np.arange(W) + 0.5) * z).astype(np.int64), 0, m_small.shape[1] - 1)
    return m_small[np.ix_(rb, cb)]


def shifted(refl, bands, s):
    x = refl.copy()
    nod = refl[0] == 0
    for k in bands:
        x[k] = ndimage.shift(refl[k], (s, 0), order=1, mode="nearest")
    x[:, nod] = 0.0
    return x


def per_acquisition(ctx, T, net, key, z, maps, px_l1b=2.85):
    a = ctx.a
    rt, sh = [], []
    with tempfile.TemporaryDirectory(dir=ctx.out) as tmp:
        bc, xc = T.unpack(z["1C"], Path(tmp, "1C"))
        mc = T.metadata(xc)
        dn, Tr, crs = T.l1c_stack(bc)
        q = mc.get("quantification", 4094.0)
        f = maps / f"{key}_map_from_l1c.tif"
        map_c = None
        if f.exists():
            import rasterio
            with rasterio.open(f) as d:
                map_c = d.read(1)
            if map_c.shape != dn.shape[1:]:
                map_c = None
        if map_c is None:
            map_c = net.classify(T.Lazy(dn, 1.0 / q))
        px_c = abs(Tr.a * Tr.e)
        zf = 2.5 / px_l1b
        refl = dn.astype(np.float32) / np.float32(q)
        del dn
        variants = {"(a) map, nearest round trip to 2.85 m": lambda: roundtrip_map(map_c, zf)}

        def resampled():
            small, zr, zc = T.to_pixel(refl, (2.5, 2.5), px_l1b)
            m = net.classify(T.Lazy(small, 1.0))
            return back_to(m, map_c.shape, zr)
        variants["(b) L1C resampled to 2.85 m, map placed back"] = resampled
        variants["(c) L1C shifted by half a pixel"] = lambda: net.classify(T.Lazy(shifted(refl, range(7), 0.5), 1.0))
        for name, fn in variants.items():
            m = fn()
            m[map_c == 255] = 255
            g, _ = T.agreement(map_c, m)
            rt.append(dict(acquisition=key, variant=name, same_class=g["same"], burn_iou=g["burn_iou"],
                           burn_inter_px=g["burn_inter_px"], burn_union_px=g["burn_union_px"],
                           burn_ha=T.burn_ha(m, px_c), burn_ha_l1c=T.burn_ha(map_c, px_c)))
            log(f"  {name}: same class {g['same']:.2%}, burn IoU {g['burn_iou']:.3f}")
        del refl
        # the L1B, as in the stress test, with sub-pixel misregistration
        bb, xb = T.unpack(z["1B"], Path(tmp, "1B"))
        mb = T.metadata(xb)
        refl_b, info = T.l1b_reflectance(bb, mb, mc["esun"])
        px_b = (mb["gsd"][0] * mb["gsd"][1]) if mb.get("gsd") and all(mb["gsd"]) else px_l1b ** 2
        fb = maps / f"{key}_map_from_l1b_sensor_geometry.npy"
        base = np.load(fb) if fb.exists() else None
        if base is None or base.shape != refl_b.shape[1:]:
            base = net.classify(T.Lazy(refl_b, 1.0))
        nb = np.isin(base, BURN)
        for name, bands, s in ([(f"red edge {s:g} px off", (3, 4, 5), s) for s in (0.5, 1, 1.5)]
                               + [(f"NIR {s:g} px off", (6,), s) for s in (0.5, 1, 1.5, 2)]):
            m = net.classify(T.Lazy(shifted(refl_b, bands, s), 1.0))
            g, _ = T.agreement(base, m)
            b = np.isin(m, BURN)
            both = (base < 6) & (m < 6)
            sh.append(dict(scene=key, variant=name, group="band alignment", same_class=g["same"],
                           burn_iou=g["burn_iou"], burn_ha=T.burn_ha(m, px_b), burn_ha_proper=T.burn_ha(base, px_b),
                           burn_inter_px=int((nb & b & both).sum()), burn_union_px=int(((nb | b) & both).sum())))
            log(f"  {name}: burn IoU {g['burn_iou']:.3f}")
    return rt, sh


def stress_table(ctx, out):
    parts = [read_csv(ctx.p(ctx.a.stress), "stress test"), read_csv(out / "shifts.csv")]
    d = pd.concat([p for p in parts if p is not None], ignore_index=True)
    if not len(d):
        return
    d = d[d.variant != "proper conversion"]
    g = d.groupby("variant").agg(i=("burn_inter_px", "sum"), u=("burn_union_px", "sum"), worst=("burn_iou", "min"),
                                 a=("burn_ha", "sum"), ap=("burn_ha_proper", "sum"))
    g["pooled"] = g.i / g.u.where(g.u > 0)
    g["area"] = g.a / g.ap.where(g.ap > 0)
    g.to_csv(out / "stress_table.csv")
    rows = []
    for block in BLOCKS:
        have = [v for v in block if v in g.index]
        if not have:
            continue
        if rows:
            rows.append("\\midrule")
        for v in have:
            r = g.loc[v]
            rows.append(f"{LAB.get(v, v)} & {num(r.pooled)} & {num(r.worst if np.isfinite(r.worst) else 0)} & "
                        f"{num(r.area)} \\\\")
    write_rows(ctx.table("tab_stress.tex"), rows)


def esun_table(ctx, maps):
    f = maps / "coefficients.json"
    if not f.exists():
        log(f"{f} not found: no E_sun table")
        return
    c = json.load(open(f))
    by = {}
    for key, v in c.items():
        e = {int(k): float(x) for k, x in v.get("esun", {}).items()}
        by.setdefault(key.split("_")[0], []).append([e.get(b, np.nan) for b in range(1, 8)])
    rows = []
    for sat, vals in sorted(by.items()):
        v = np.array(vals)
        spread = np.nanmax(np.abs(v / v[0] - 1)) if len(v) > 1 else 0.0
        rows.append(f"{sat} & " + " & ".join(num(x, 1) for x in v[0]) + " \\\\")
        if spread > 1e-6:
            log(f"E_sun of {sat} differs between its acquisitions by up to {100 * spread:.3f}%")
    write_rows(ctx.table("tab_esun.tex"), rows)


def run(ctx):
    import l1b_l1c_test as T
    T.BURN = tuple(BURN)                      # the comparisons of l1b_l1c_test with this burn class
    out = ctx.d("l1b")
    maps = ctx.p(ctx.a.l1b_maps)
    S = read_csv(maps / "summary.csv", "summary of the L1B test")
    if S is not None:
        S = S.set_index("scene")
        table7(ctx, S)
        offsets(ctx, S, out)
    esun_table(ctx, maps)
    if not (out / "shifts.csv").exists() or ctx.a.force:
        P = T.pairs(ctx.p(ctx.a.l1b_folder))
        if not P:
            log(f"no L1B/L1C pairs in {ctx.p(ctx.a.l1b_folder)}: round trips and shifts skipped")
        else:
            net = T.load_network(ctx.root, ctx.a.model, ctx.a.settings)
            RT, SH = [], []
            for key, z in P.items():
                if ctx.a.quick and RT:
                    break
                log(f"==== {key}")
                rt, sh = per_acquisition(ctx, T, net, key, z, maps)
                RT += rt
                SH += sh
                pd.DataFrame(RT).to_csv(out / "roundtrip.csv", index=False)
                pd.DataFrame(SH).to_csv(out / "shifts.csv", index=False)
    rt = read_csv(out / "roundtrip.csv")
    if rt is not None and len(rt):
        g = rt.groupby("variant").agg(i=("burn_inter_px", "sum"), u=("burn_union_px", "sum"),
                                      lo=("burn_iou", "min"), hi=("burn_iou", "max"))
        g["pooled"] = g.i / g.u
        log("noise floor of the comparison (map from L1C against itself after a round trip):\n" + g.round(3).to_string())
        tags = {"(a)": "MapTrip", "(b)": "InputTrip", "(c)": "HalfPx"}
        for v, r in g.iterrows():
            t = tags[v[:3]]
            put_numbers(ctx, "Floor", {f"{t}IoU": num(r.pooled), f"{t}Lo": num(r.lo), f"{t}Hi": num(r.hi)})
    stress_table(ctx, out)


STAGES = {"l1b": run}
