"""Stage figures (CPU, minutes): the figures still missing, and two existing ones redrawn with scale bars and coordinates.

  fig_study_area.pdf  Fig. 1:
                        (a) Italy with the 2026 EFFIS fires and the footprints of the HEO scenes used in Tables 4-5,
                            the fires of Table 5 marked
                        (b) the strata and the drawn tiles of one scene (only with an interpreted sample)
  fig_dates.pdf       when each image was taken relative to each fire: HEO image, Sentinel-2 before and after
  fig_spectra.pdf     Fig. 2: reflectance of the six classes in the seven bands (median and interquartile range,
                      HEO training windows)
  fig_field.pdf       Fig. 4 with an interpreted sample: examples against the reference. Columns: post-fire image,
                      network map, Sentinel-2 dNBR, and the reference and EFFIS outlines. Rows: a large fire, a small
                      fire, a burn missing from EFFIS, a false alarm.
  fig_examples.pdf    Fig. 4 without it (5 Dec): the same columns with the network's burn and EFFIS outlines. Rows,
                      chosen by rule: the largest and the smallest EFFIS fire detected, the largest burn outside EFFIS
                      that Sentinel-2 confirms (natural land cover first), the largest one it does not.
  fig_l1b_l1c.pdf     the Acri maps from L1C and L1B (Fig. 6 of the draft), from the GeoTIFFs, with scale bars and
                      coordinates
  fig_svc.pdf         the three S4-08 fires (Fig. 5 of the draft): before, after with the S4-08 outline, our L1B map
                      against S4-08, with scale bars and coordinates
Each figure is drawn only when its inputs exist. The others are skipped and the reason is printed.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import BURN, NODATA, PALETTE, load_effis, log, natural_earth, rasterize, read_csv, to_crs, window_of

MM = 1 / 25.4
CLS_COLOURS = {"clear": "#8c8c8c", "fresh": "#d7191c", "old": "#7b3f00", "cloud": "#6baed6", "shadow": "#252525",
               "water": "#2166ac"}
STRATUM_COLOURS = {"burnt": "#d7191c", "near": "#fdae61", "mapped": "#7b3294", "elsewhere": "#bababa"}


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42})
    return plt


# ---- helpers ---------------------------------------------------------------------------------------------------------
def classes_rgb(m):
    from matplotlib.colors import to_rgb
    rgb = np.ones(m.shape + (3,))
    for k, c in enumerate(PALETTE):
        rgb[m == k] = to_rgb(c)
    return rgb


def stretch(x, valid=None):
    v = x[:, valid] if valid is not None else x.reshape(x.shape[0], -1)
    v = v[:, (v > 0).all(0)]
    if not v.size:
        return np.zeros(x.shape[1:] + (3,))
    lo, hi = np.percentile(v, [1, 99], axis=1)
    return np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None], 0, 1).transpose(1, 2, 0)


def nice(span, n=3):
    for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        if span / s <= n + 1:
            return s
    return 200


def scalebar(ax, px_m, shape):
    import matplotlib.patheffects as pe
    H, W = shape
    km = [x for x in (0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 50) if x * 1000 <= W * px_m / 4][-1:] or [0.05]
    km = km[0]
    L = km * 1000 / px_m
    x0, y0 = W * 0.05, H * 0.93
    ax.plot([x0, x0 + L], [y0, y0], color="white", lw=4, solid_capstyle="butt")
    ax.plot([x0, x0 + L], [y0, y0], color="black", lw=1.6, solid_capstyle="butt")
    ax.text(x0 + L / 2, y0 - H * 0.03, f"{km:g} km", ha="center", va="bottom", fontsize=6.5,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def km_axes(ax, T, shape, labels=True, crs=None):
    """Tick labels in km of the projected coordinates (pixel axes)."""
    H, W = shape
    px = abs(T.a)
    x0, y0 = T.c / 1000, T.f / 1000
    step = nice(W * px / 1000)
    xs = np.arange(np.ceil(x0 / step) * step, x0 + W * px / 1000, step)
    ys = np.arange(np.ceil((y0 - H * px / 1000) / step) * step, y0, step)
    f = (lambda v: f"{v:.0f}") if step >= 1 else (lambda v: f"{v:.1f}")
    ax.set_xticks((xs - x0) * 1000 / px)
    ax.set_xticklabels([f(v) for v in xs])
    ax.set_yticks((y0 - ys) * 1000 / px)
    ax.set_yticklabels([f(v) for v in ys])
    ax.tick_params(length=2, pad=1, labelsize=6)
    if labels:
        zone = ""
        try:
            from pyproj import CRS
            zone = f", {CRS.from_user_input(crs).name.split('/')[-1].strip()}" if crs is not None else ""
        except Exception:
            pass
        ax.set_xlabel(f"Easting (km{zone})", fontsize=6.5)
        ax.set_ylabel("Northing (km)", fontsize=6.5)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def effis_all(ctx):
    f = ctx.out / "scenes" / "effis.gpkg"
    if f.exists():
        import geopandas as gpd
        E = gpd.read_file(f)
    else:
        E = load_effis(ctx.p(ctx.a.effis), ctx.a.year)
    E["fire_id"] = E.fire_id.astype(str)
    E["fire_date"] = pd.to_datetime(E.fire_date)
    return E


# ---- Fig. 1 ----------------------------------------------------------------------------------------------------------
def fig_study_area(ctx, plt):
    import geopandas as gpd
    a = ctx.a
    fpf = ctx.out / "scenes" / "footprints.gpkg"
    if not fpf.exists():
        log("study area: run the scenes stage first")
        return
    fp = gpd.read_file(fpf)
    E = effis_all(ctx)
    F = read_csv(ctx.out / "effis" / "fires.csv")
    pop, D = read_csv(ctx.out / "sample" / "population.csv"), read_csv(ctx.out / "sample" / "design.csv")
    # panel (b), the strata and tiles of the interpreted sample, only once the sample is interpreted (stage reference)
    two = pop is not None and D is not None and (ctx.out / "reference" / "counts.csv").exists()
    fig, axs = plt.subplots(1, 2 if two else 1, figsize=(190 * MM, 105 * MM) if two else (110 * MM, 110 * MM),
                            gridspec_kw=dict(width_ratios=[1.3, 1]) if two else None)
    ax = axs[0] if two else axs
    world = natural_earth(ctx, "countries", a.borders)
    nc = next(c for c in ("ADMIN", "admin", "NAME", "name", "SOVEREIGNT") if c in world)
    world.plot(ax=ax, color="#f0f0f0", edgecolor="#bdbdbd", lw=0.3)
    world[world[nc].astype(str).str.contains("Ital")].plot(ax=ax, color="white", edgecolor="#525252", lw=0.5)
    try:
        prov = natural_earth(ctx, "provinces", a.regions)
        adm = next((c for c in ("admin", "ADMIN") if c in prov), None)
        rc = next((c for c in ("region", "REGION", "DEN_REG", "NAME_1") if c in prov), None)
        if adm and rc:
            it = prov[prov[adm].astype(str).str.contains("Ital")].dissolve(by=rc)
            it.boundary.plot(ax=ax, color="#9e9e9e", lw=0.25)
    except Exception as e:
        log(f"  regions not drawn ({e})")
    use = set(a.use.split(","))
    fp[fp.role.isin(use)].plot(ax=ax, color="#4393c3", alpha=0.25, edgecolor="#2166ac", lw=0.3)
    p = E.representative_point()
    ax.scatter(p.x, p.y, s=1.2, color="#969696", lw=0, label=f"EFFIS fires {a.year}", zorder=3)
    if F is not None and len(F):
        O = F[F.observed.astype(bool)]
        sz = 3 + 25 * np.sqrt(O.area_ha / O.area_ha.max())
        ax.scatter(O.lon, O.lat, s=sz, facecolor=np.where(O.detected.astype(bool), "#d7191c", "white"),
                   edgecolor="#d7191c", lw=0.5, zorder=4, label="fires of Table 5 (open: not detected)")
    try:
        import serco_compare as SC
        for name, ev in SC.EVENTS.items():
            g = E[E.fire_id == str(ev["effis"])]
            if len(g):
                q = g.representative_point().iloc[0]
                ax.annotate(name, (q.x, q.y), xytext=(6, -2), textcoords="offset points", fontsize=6)
    except Exception:
        pass
    ax.set_xlim(6.4, 19.0)
    ax.set_ylim(36.4, 47.3)
    ax.set_aspect(1 / np.cos(np.radians(41.8)))
    lat0 = 37.0
    dx = 100 / (111.32 * np.cos(np.radians(lat0)))
    ax.plot([15.6, 15.6 + dx], [lat0, lat0], color="black", lw=1.5)
    ax.text(15.6 + dx / 2, lat0 + 0.15, "100 km", ha="center", fontsize=6.5)
    ax.set_xticks(range(8, 20, 2))
    ax.set_xticklabels([f"{v}°E" for v in range(8, 20, 2)])
    ax.set_yticks(range(37, 48, 2))
    ax.set_yticklabels([f"{v}°N" for v in range(37, 48, 2)])
    ax.tick_params(labelsize=6, length=2)
    from matplotlib.patches import Patch
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h + [Patch(fc="#4393c3", alpha=0.4, ec="#2166ac", label="HEO scenes of Tables 4-5")],
              lab + ["HEO scenes of Tables 4-5"], loc="lower left", frameon=False, fontsize=6)
    ax.set_title("(a)", loc="left")
    if two:
        b = axs[1]
        key = D[D.stratum == "burnt"].key.value_counts().index[0] if (D.stratum == "burnt").any() else D.key.iloc[0]
        P_, Ds = pop[pop.key == key], D[D.key == key]
        from matplotlib.patches import Rectangle
        for r in P_.itertuples():
            b.add_patch(Rectangle((r.x0 / 1000, r.y0 / 1000 - r.n * r.px / 1000), r.n * r.px / 1000,
                                  r.n * r.px / 1000, fc=STRATUM_COLOURS[r.stratum], alpha=0.35, lw=0))
        for r in Ds.itertuples():
            b.add_patch(Rectangle((r.x0 / 1000, r.y0 / 1000 - r.n * r.px / 1000), r.n * r.px / 1000,
                                  r.n * r.px / 1000, fill=False, ec="black", lw=0.8))
        crs = P_.crs.iloc[0]
        t = pd.Timestamp(P_.time.iloc[0])
        for g in to_crs(E[E.fire_date <= t].geometry, crs):
            if g.is_empty:
                continue
            for poly in getattr(g, "geoms", [g]):
                xx, yy = poly.exterior.xy
                b.plot(np.asarray(xx) / 1000, np.asarray(yy) / 1000, color="black", lw=0.4)
        b.set_xlim(P_.x0.min() / 1000, (P_.x0 + P_.n * P_.px).max() / 1000)
        b.set_ylim((P_.y0 - P_.n * P_.px).min() / 1000, P_.y0.max() / 1000)
        b.set_aspect("equal")
        b.set_xlabel("Easting (km)", fontsize=6.5)
        b.set_ylabel("Northing (km)", fontsize=6.5)
        b.tick_params(labelsize=6, length=2)
        b.legend(handles=[Patch(fc=c, alpha=0.5, label=s) for s, c in STRATUM_COLOURS.items()]
                 + [Patch(fill=False, ec="black", label="tile drawn"), Patch(fill=False, ec="black", lw=0.4,
                                                                             label="EFFIS perimeter")],
                 loc="upper right", fontsize=6, frameon=True, framealpha=0.9)
        b.set_title(f"(b) {key}: strata of the 1 km tiles", loc="left")
    fig.tight_layout()
    fig.savefig(ctx.figure("fig_study_area.pdf"))
    plt.close(fig)
    log("written fig_study_area.pdf")


# ---- image dates -----------------------------------------------------------------------------------------------------
def fig_dates(ctx, plt):
    import matplotlib.dates as mdates
    F = read_csv(ctx.out / "effis" / "fires.csv", "fires of Table 5")
    if F is None:
        return
    F = F[F.observed.astype(bool)].copy()
    F["fire_date"] = pd.to_datetime(F.fire_date)
    F["heo"] = F.fire_date + pd.to_timedelta(F.delay_days, unit="D")
    A = read_csv(ctx.out / "s2" / "areas.csv")
    fig, ax = plt.subplots(figsize=(140 * MM, 85 * MM))
    lo, hi = F.fire_date.min() - pd.Timedelta(days=10), F.heo.max() + pd.Timedelta(days=10)
    xx = pd.date_range(lo, hi, freq="D")
    for d, ls in ((0, "-"), (30, "--"), (60, ":")):
        ax.plot(xx, xx + pd.Timedelta(days=d), color="#bdbdbd", lw=0.6, ls=ls)
        ax.text(xx[-1], xx[-1] + pd.Timedelta(days=d), f" {d} d", fontsize=6, color="#969696", va="center")
    cols = {"5--10": "#fdae61", "10--50": "#f46d43", "50--100": "#d73027", "$>$100": "#67001f", "$<$5": "#bdbdbd"}
    order = {k: i for i, k in enumerate(["$<$5", "5--10", "10--50", "50--100", "$>$100"])}
    for sc, g in sorted(F.groupby("size_class"), key=lambda t: order.get(t[0], 9)):
        ax.scatter(g.fire_date, g.heo, s=10, color=cols.get(sc, "#999999"), lw=0, zorder=3,
                   label=f"HEO, {sc.replace('$>$', '>').replace('$<$', '<').replace('--', '-')} ha")
    if A is not None and len(A):
        A = A[(A.status == "ok") & A.area.astype(str).str.startswith("effis_")].copy()
        A["fire_id"] = A.area.str[6:]
        m = F.assign(fire_id=F.fire_id.astype(str)).merge(A, on="fire_id", how="inner")
        if len(m):
            ax.scatter(m.fire_date_x, pd.to_datetime(m.pre_date), s=9, marker="v", facecolor="none",
                       edgecolor="#2166ac", lw=0.6, label="Sentinel-2 before")
            ax.scatter(m.fire_date_x, pd.to_datetime(m.post_date), s=9, marker="^", facecolor="none",
                       edgecolor="#4393c3", lw=0.6, label="Sentinel-2 after")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_xlabel("Date of the fire (EFFIS)")
    ax.set_ylabel("Date of the image")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ctx.figure("fig_dates.pdf"))
    plt.close(fig)
    log("written fig_dates.pdf")


# ---- Fig. 2 ----------------------------------------------------------------------------------------------------------
def fig_spectra(ctx, plt):
    d = read_csv(ctx.out / "heldout" / "class_spectra.csv", "class spectra of the heldout stage")
    if d is None:
        return
    bands = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
    lab = ["Blue", "Green", "Red", "Red edge 1", "Red edge 2", "Red edge 3", "NIR"]
    fig, ax = plt.subplots(figsize=(90 * MM, 65 * MM))
    x = np.arange(7)
    for c, col in CLS_COLOURS.items():
        g = d[d.cls == c].set_index("band").reindex(bands)
        if g.p50.isna().all():
            continue
        ax.plot(x, g.p50, color=col, lw=1.2, marker="o", ms=2.5, label=f"{c} (n = {int(g.n.iloc[0]):,})")
        ax.fill_between(x, g.p25, g.p75, color=col, alpha=0.15, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, rotation=30, ha="right")
    ax.set_ylabel("TOA reflectance")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ctx.figure("fig_spectra.pdf"))
    plt.close(fig)
    log("written fig_spectra.pdf")


# ---- Fig. 4 ----------------------------------------------------------------------------------------------------------
def pick_examples(D, C):
    """[(title, tile row)]: a large fire, a small fire, a burn missing from EFFIS, a false alarm."""
    out = []
    if C is not None and len(C):
        C = C[C.domain == "all"].assign(ref=lambda c: c.e11 + c.e21)
        net, eff = C[C["map"] == "Network, L1C"], C[C["map"] == "EFFIS"]
        bt = net[net.stratum == "burnt"]
        if len(bt):
            out.append(("Large fire", bt.sort_values("ref").tile_id.iloc[-1]))
            sm = bt[bt.ref > 0].sort_values("ref")
            if len(sm):
                out.append(("Small fire", sm.tile_id.iloc[0]))
        if len(eff):
            out.append(("Burn missing from EFFIS", eff.sort_values("e21").tile_id.iloc[-1]))
        if len(net):
            out.append(("Commission of the network", net.sort_values("e12").tile_id.iloc[-1]))
    else:
        for st, title in (("burnt", "Fire in EFFIS"), ("mapped", "Burn mapped outside EFFIS"), ("near", "Near a fire")):
            g = D[D.stratum == st]
            if len(g):
                out.append((title, g.sort_values("mapped_burn_ha").tile_id.iloc[-1]))
    seen, res = set(), []
    for t, tid in out:
        if tid not in seen:
            seen.add(tid)
            res.append((t, D.set_index("tile_id").loc[tid]))
    return res


def fig_field(ctx, plt):
    import rasterio
    from rasterio.transform import Affine
    from reference import network_on, s2_on, warp_on
    D = read_csv(ctx.out / "sample" / "design.csv", "design of the sample")
    C = read_csv(ctx.out / "reference" / "counts.csv")
    if D is None or C is None:
        log("fig_field (examples against the interpreted reference) left out: no interpreted sample")
        return
    ex = pick_examples(D, C)
    if not ex:
        return
    E = effis_all(ctx)
    fig, ax = plt.subplots(len(ex), 4, figsize=(190 * MM, 47 * MM * len(ex)), squeeze=False)
    for i, (title, r) in enumerate(ex):
        tid = r.name
        T = Affine(r.px, 0, r.x0, 0, -r.px, r.y0)
        shape = (int(r.n), int(r.n))
        f = ctx.out / "sample" / "analysts" / "tiles" / f"{tid}.tif"
        with rasterio.open(f) as d:
            x = d.read().astype(np.float32) / 10000
        mp = (x.shape[1] - shape[0]) // 2
        x = x[:, mp:mp + shape[0], mp:mp + shape[1]]
        img = stretch(x[[6, 2, 1]])
        nb, nv = network_on(ctx, r.key, int(r.r0), int(r.c0), shape)
        from common import read_window
        m, _, _ = read_window(ctx.out / "maps" / f"{r.key}.tif", (int(r.r0), int(r.r0) + shape[0], int(r.c0),
                                                                    int(r.c0) + shape[1]))
        sb, sv = s2_on(ctx, tid, T, shape, r.crs)
        eff = rasterize(to_crs(E[E.fire_date <= pd.Timestamp(r.time)].geometry, r.crs), shape, T)
        rf = ctx.out / "reference" / "rasters" / f"{tid}.tif"
        ref = warp_on(rf, T, shape, r.crs) if rf.exists() else None
        ax[i, 0].imshow(img)
        ax[i, 1].imshow(classes_rgb(m))
        if sb is not None:
            s = np.ones(shape + (3,)) * 0.93
            s[sv & ~sb] = (0.85, 0.85, 0.85)
            s[sb] = (0.90, 0.45, 0.05)
            s[~sv] = (1, 1, 1)
            ax[i, 2].imshow(s)
        else:
            ax[i, 2].text(0.5, 0.5, "no clear Sentinel-2 pair", ha="center", va="center", transform=ax[i, 2].transAxes,
                          fontsize=7)
        ax[i, 3].imshow(img * 0.6 + 0.4)
        if ref is not None:
            ax[i, 3].contour(ref == 1, levels=[0.5], colors="#00b8d4", linewidths=0.9)
            ax[i, 3].contourf(ref == 2, levels=[0.5, 1.5], colors="none", hatches=["////"])
        if eff.any():
            ax[i, 3].contour(eff, levels=[0.5], colors="#ffd400", linewidths=0.9, linestyles="--")
        for j in range(4):
            bare(ax[i, j])
            scalebar(ax[i, j], r.px, shape) if j == 0 else None
        km_axes(ax[i, 0], T, shape, labels=(i == len(ex) - 1), crs=r.crs)
        ax[i, 0].set_ylabel(f"{title}\n" + ax[i, 0].get_ylabel(), fontsize=7)
        if i == 0:
            for j, t in enumerate(["HEO, after the fire (NIR, red, green)", "Network (L1C)", "Sentinel-2 dNBR",
                                   "Reference (blue), EFFIS (yellow)"]):
                ax[i, j].set_title(t, fontsize=7)
    from matplotlib.patches import Patch
    h = [Patch(fc=c, label=n) for n, c in zip(["clear", "fresh burn", "old burn", "cloud", "cloud shadow", "water"],
                                              PALETTE)]
    h += [Patch(fc=(0.90, 0.45, 0.05), label="dNBR burnt"), Patch(fc="white", hatch="////", label="unmapped (reference)")]
    fig.legend(handles=h, loc="lower center", ncol=8, frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ctx.figure("fig_field.pdf"), dpi=300)
    plt.close(fig)
    log("written fig_field.pdf")


# ---- Fig. 4 without an interpreted reference -------------------------------------------------------------------------
def _square(r0, r1, c0, c1, shape, px, margin_m=300.0, frac=0.35, min_m=1500.0, max_px=2000):
    """Square window (row0, col0, n) around a box of pixels: a margin of margin_m or frac of the box, whichever is
    larger, at least min_m wide, inside the image."""
    size = max(r1 - r0, c1 - c0)
    n = int(size + 2 * max(margin_m / px, frac * size))
    n = min(max(n, int(min_m / px)), max_px, shape[0], shape[1])
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    return (int(np.clip(round(rc - n / 2), 0, shape[0] - n)), int(np.clip(round(cc - n / 2), 0, shape[1] - n)), n)


def pick_examples_auto(ctx):
    """[(title, scene key, Sentinel-2 area id, (row0, col0, n))], chosen by rule, not by eye: the largest and the
    smallest EFFIS fire (>= 5 ha) the network detected; the largest burn outside EFFIS that the Sentinel-2 dNBR
    confirms (one with a VIIRS active fire if any, else on natural land cover if any); the largest one it does not
    confirm."""
    import rasterio
    from scipy import ndimage
    from effis import patch_labels
    true = lambda x: x.astype(str).str.lower().eq("true")  # noqa: E731
    out = []
    F = read_csv(ctx.out / "effis" / "fires.csv")
    if F is not None and len(F):
        E = effis_all(ctx).drop_duplicates("fire_id").set_index("fire_id")
        F["fire_id"] = F.fire_id.astype(str)
        det = F[true(F.observed) & true(F.detected) & (F.area_ha >= 5)].sort_values("area_ha")
        picks = [("Large EFFIS fire", det.iloc[-1])] if len(det) else []
        picks += [("Small EFFIS fire", det.iloc[0])] if len(det) > 1 else []
        for title, r in picks:
            with rasterio.open(ctx.out / "maps" / f"{r.key}.tif") as d:
                Tm, crs, shape = d.transform, d.crs, (d.height, d.width)
            win = window_of(to_crs([E.loc[r.fire_id].geometry], crs)[0], Tm, shape)
            if win is not None:
                out.append((f"{title}, {r.area_ha:.0f} ha\nimage {r.delay_days:.0f} d after", r.key,
                            f"effis_{r.fire_id}", _square(*win, shape, abs(Tm.a))))
    P = read_csv(ctx.out / "effis" / "outside_screened.csv")
    if P is not None and len(P):
        lc = P.land_cover.fillna("").astype(str) if "land_cover" in P else pd.Series("", index=P.index)
        conf = P[P.s2 == "confirmed"]
        nat = conf[lc[conf.index].isin(["forest", "shrub", "other natural"])]
        hot = conf[conf.viirs_n.fillna(0) > 0] if "viirs_n" in conf else conf.iloc[:0]
        pool = hot if len(hot) else (nat if len(nat) else conf)        # an active fire first, then natural cover
        picks = [("Outside EFFIS, Sentinel-2\nsees a change", pool.sort_values("area_ha").iloc[-1])] if len(conf) else []
        nc = P[P.s2 == "not confirmed"].sort_values("area_ha")
        picks += [("Outside EFFIS, Sentinel-2\nsees no change", nc.iloc[-1])] if len(nc) else []
        for title, r in picks:
            lab, Tm, crs = patch_labels(ctx, r.key)
            k = int(str(r.patch_id).rsplit("_", 1)[1])
            objs = ndimage.find_objects(lab)
            if k > len(objs) or objs[k - 1] is None:
                continue
            sr, sc = objs[k - 1]
            lcx = (f", {lc[r.name]}" if lc[r.name] else "") + (", VIIRS fire" if getattr(r, "viirs_n", 0) > 0 else "")
            out.append((f"{title}\n{r.area_ha:.0f} ha{lcx}", r.key, f"outside_{r.patch_id}",   # inside the 500 m
                        _square(sr.start, sr.stop, sc.start, sc.stop, lab.shape, abs(Tm.a),  # of its Sentinel-2 area
                                margin_m=450, frac=0, min_m=0)))
    return out


def fig_examples(ctx, plt):
    """Fig. 4 without an interpreted reference: HEO image | network | Sentinel-2 dNBR | outlines of the network's
    burn and of EFFIS, for the examples of pick_examples_auto."""
    from rasterio.windows import Window
    from common import read_window
    from effis import scene_rgb, scenes_table
    from reference import s2_on
    ex = pick_examples_auto(ctx)
    if not ex:
        log("fig_examples: no example (run the effis, s2 and screen stages)")
        return
    S = scenes_table(ctx).drop_duplicates("key").set_index("key")
    E = effis_all(ctx)
    fig, ax = plt.subplots(len(ex), 4, figsize=(190 * MM, 47 * MM * len(ex)), squeeze=False)
    for i, (title, key, aid, (r0, c0, n)) in enumerate(ex):
        win, shape = (r0, r0 + n, c0, c0 + n), (n, n)
        m, T, crs = read_window(ctx.out / "maps" / f"{key}.tif", win)
        b, _, _ = read_window(ctx.out / "maps" / f"{key}_burn_mmu.tif", win)
        with scene_rgb(ctx, S.loc[key]) as read:
            x = read(Window(c0, r0, n, n))
        img = stretch(x, valid=(m != NODATA))
        sb, sv = s2_on(ctx, aid, T, shape, crs)
        eff = rasterize(to_crs(E[E.fire_date <= S.loc[key].time].geometry, crs), shape, T)
        ax[i, 0].imshow(img)
        ax[i, 1].imshow(classes_rgb(m))
        if sb is not None:
            s2 = np.ones(shape + (3,)) * 0.93
            s2[sv & ~sb] = (0.85, 0.85, 0.85)
            s2[sb] = (0.90, 0.45, 0.05)
            s2[~sv] = (1, 1, 1)
            ax[i, 2].imshow(s2)
        else:
            ax[i, 2].text(0.5, 0.5, "no clear Sentinel-2 pair", ha="center", va="center", transform=ax[i, 2].transAxes,
                          fontsize=7)
        ax[i, 3].imshow(img * 0.6 + 0.4)
        if (b == 1).any():
            ax[i, 3].contour(b == 1, levels=[0.5], colors="#d7191c", linewidths=0.8)
        if eff.any():
            ax[i, 3].contour(eff, levels=[0.5], colors="#ffd400", linewidths=0.9, linestyles="--")
        for j in range(4):
            bare(ax[i, j])
        scalebar(ax[i, 0], abs(T.a), shape)
        km_axes(ax[i, 0], T, shape, labels=(i == len(ex) - 1), crs=crs)
        ax[i, 0].set_ylabel(f"{title}\n" + ax[i, 0].get_ylabel(), fontsize=7)
        if i == 0:
            for j, t in enumerate(["HEO, after the fire (NIR, red, green)", "Network (L1C)", "Sentinel-2 dNBR",
                                   "Network burn (red), EFFIS (yellow)"]):
                ax[i, j].set_title(t, fontsize=7)
    from matplotlib.patches import Patch
    h = [Patch(fc=c, label=nm) for nm, c in zip(["clear", "fresh burn", "old burn", "cloud", "cloud shadow", "water"],
                                               PALETTE)]
    h += [Patch(fc=(0.90, 0.45, 0.05), label="dNBR burnt"), Patch(fc=(0.85, 0.85, 0.85), label="dNBR unburnt")]
    fig.legend(handles=h, loc="lower center", ncol=8, frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ctx.figure("fig_examples.pdf"), dpi=300)
    plt.close(fig)
    log("written fig_examples.pdf: " + "; ".join(t.replace("\n", " ") for t, *_ in ex))


# ---- the Acri maps, L1C and L1B --------------------------------------------------------------------------------------
def fig_l1b(ctx, plt):
    import rasterio
    import serco_compare as SC
    ev = SC.EVENTS["Acri"]
    md = ctx.p(ctx.a.l1b_maps)
    fc, fb = md / f"{ev['post']}_map_from_l1c.tif", md / f"{ev['post']}_map_from_l1b_on_l1c_grid.tif"
    if not (fc.exists() and fb.exists()):
        log(f"L1B figure: {fc.name} or {fb.name} not found")
        return
    with rasterio.open(fc) as d:
        mc, T, crs = d.read(1), d.transform, d.crs
    with rasterio.open(fb) as d:
        mb = d.read(1)
    E = effis_all(ctx)
    g = E[E.fire_id == str(ev["effis"])]
    if not len(g):
        log("L1B figure: the Acri perimeter is not in EFFIS")
        return
    box_ = window_of(to_crs(g.geometry, crs)[0], T, mc.shape, 400)
    if box_ is None:
        log(f"L1B figure: the Acri perimeter is not on {fc.name}")
        return
    r0, r1, c0, c1 = box_
    mc, mb = mc[r0:r1, c0:c1], mb[r0:r1, c0:c1]
    from rasterio.windows import Window, transform as wt
    Tw = wt(Window(c0, r0, c1 - c0, r1 - r0), T)
    bc, bb = np.isin(mc, BURN), np.isin(mb, BURN)
    diff = np.ones(mc.shape + (3,)) * 0.92
    from matplotlib.colors import to_rgb
    diff[bc & bb], diff[bc & ~bb], diff[~bc & bb] = to_rgb("#67000d"), to_rgb("#2166ac"), to_rgb("#e66101")
    diff[(mc == NODATA) | (mb == NODATA)] = 1
    fig, ax = plt.subplots(1, 3, figsize=(190 * MM, 72 * MM))
    for q, im, t in zip(ax, [classes_rgb(mc), classes_rgb(mb), diff],
                        ["(a) Map from L1C", "(b) Map from L1B, placed on the L1C grid",
                         "(c) Burn: both, L1C only, L1B only"]):
        q.imshow(im, interpolation="nearest")
        q.set_title(t, loc="left")
        bare(q)
        scalebar(q, abs(T.a), mc.shape)
    km_axes(ax[0], Tw, mc.shape, crs=crs)
    from matplotlib.patches import Patch
    h = [Patch(fc=c, ec="#999999", lw=0.4, label=l) for c, l in
         [("#e6e6e6", "clear"), ("#d7191c", "fresh burn"), ("#7b3f00", "old burn"), ("#67000d", "burn in both"),
          ("#2166ac", "burn only from L1C"), ("#e66101", "burn only from L1B")]]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ctx.figure("fig_l1b_l1c.pdf"), dpi=300)
    plt.close(fig)
    log("written fig_l1b_l1c.pdf")


# ---- the three S4-08 fires -------------------------------------------------------------------------------------------
def l1c_rgb_on(T_l1b, zpath, Tw, shape, crs, tmp):
    """True colour of an L1C product on the grid (Tw, shape, crs)."""
    import rasterio  # noqa: F401
    from rasterio.warp import Resampling, reproject
    bc, xc = T_l1b.unpack(zpath, Path(tmp))
    q = T_l1b.metadata(xc).get("quantification", 4094.0)
    dn, T, c = T_l1b.l1c_stack(bc)
    out = np.zeros((3,) + shape, np.float32)
    for k, b in enumerate((2, 1, 0)):
        reproject(dn[b].astype(np.float32), out[k], src_transform=T, src_crs=c, dst_transform=Tw, dst_crs=crs,
                  src_nodata=0, dst_nodata=0, resampling=Resampling.bilinear)
    return out / q


def fig_svc(ctx, plt):
    import rasterio
    import l1b_l1c_test as TL
    import serco_compare as SC
    from rasterio.windows import Window, transform as wt
    md = ctx.p(ctx.a.l1b_maps)
    P = TL.pairs(ctx.p(ctx.a.l1b_folder))
    pdir = ctx.p(ctx.a.product)
    prod = SC.files([str(pdir / "vector")]) if (pdir / "vector").is_dir() else (SC.files([str(pdir)]) if pdir.exists() else [])
    if not prod:
        log(f"SVC figure: no S4-08 product in {pdir}")
        return
    E = effis_all(ctx)
    rows = []
    for name, ev in SC.EVENTS.items():
        fc, fb = md / f"{ev['post']}_map_from_l1c.tif", md / f"{ev['post']}_map_from_l1b_on_l1c_grid.tif"
        g = E[E.fire_id == str(ev["effis"])]
        if not (fc.exists() and fb.exists() and len(g) and ev["post"] in P and ev["pre"] in P):
            log(f"SVC figure: inputs of {name} missing")
            continue
        with rasterio.open(fc) as d:
            T, crs, shape = d.transform, d.crs, (d.height, d.width)
        box_ = window_of(to_crs(g.geometry, crs)[0], T, shape, 300)
        if box_ is None:
            log(f"SVC figure: the EFFIS perimeter of {name} is not on {fc.name}")
            continue
        r0, r1, c0, c1 = box_
        win = Window(c0, r0, c1 - c0, r1 - r0)
        Tw, sh = wt(win, T), (r1 - r0, c1 - c0)
        with rasterio.open(fb) as d:
            mb = d.read(1, window=win)
        svc = SC.mask_from(prod, (sh[0], sh[1], Tw, crs), [1.0])
        with tempfile.TemporaryDirectory(dir=ctx.out) as tmp:
            post = l1c_rgb_on(TL, P[ev["post"]]["1C"], Tw, sh, crs, Path(tmp) / "post")
            pre = l1c_rgb_on(TL, P[ev["pre"]]["1C"], Tw, sh, crs, Path(tmp) / "pre")
        rows.append((name, ev, Tw, sh, crs, pre, post, svc, np.isin(mb, BURN)))
    if not rows:
        return
    fig, ax = plt.subplots(len(rows), 3, figsize=(150 * MM, 50 * MM * len(rows)), squeeze=False)
    for i, (name, ev, Tw, sh, crs, pre, post, svc, ours) in enumerate(rows):
        a_, b_, c_ = ax[i]
        a_.imshow(stretch(pre))
        pimg = stretch(post)
        b_.imshow(pimg)
        b_.contour(svc, levels=[0.5], colors="#ffd600", linewidths=0.9)
        grey = np.repeat(pimg.mean(2, keepdims=True), 3, 2) * 0.7 + 0.3
        grey[svc & ours], grey[svc & ~ours], grey[~svc & ours] = (1, 0.84, 0), (0, 0.9, 1), (1, 0, 1)
        c_.imshow(grey)
        for q in (a_, b_, c_):
            bare(q)
            scalebar(q, abs(Tw.a), sh)
        km_axes(a_, Tw, sh, labels=(i == len(rows) - 1), crs=crs)
        a_.set_ylabel(f"{name}\n" + a_.get_ylabel(), fontsize=7)
        if i == 0:
            a_.set_title("Before the fire (L1C)")
            b_.set_title("After the fire, S4-08 outline")
            c_.set_title("Our L1B map against S4-08")
    from matplotlib.patches import Patch
    h = [Patch(fc=c, label=l) for c, l in [("#FFD600", "burnt in both"), ("#00E5FF", "S4-08 only"),
                                           ("#FF00FF", "ours only")]]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ctx.figure("fig_svc.pdf"), dpi=300)
    plt.close(fig)
    log("written fig_svc.pdf")


def run(ctx):
    plt = plt_()
    for f in (fig_study_area, fig_dates, fig_spectra, fig_field, fig_examples, fig_l1b, fig_svc):
        try:
            f(ctx, plt)
        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"{f.__name__} not drawn ({e})")


STAGES = {"figures": run}
