"""Stage flatsat (CPU, minutes): where the flatsat maps differ from the ground run of the same chips.

The draft puts the burn IoU of 0.866 (flatsat against ground) down to "differences mostly between fresh and old
burns". But burn = fresh or old, so swaps between the two cannot lower it. Over the four scenes, this stage
counts the full 6 x 6 matrix (rows ground, columns flatsat). It then splits the pixels whose burn status differs
two ways: by the class on the other side, and by the distance to a class boundary of the ground map. The
flatsat run is assembled exactly as in the flatsat report (burnscar.flatsat_report).

  flatsat/confusion.csv          rows ground run, columns flatsat
  flatsat/per_scene.csv          scores per scene and for all four
  flatsat/burn_differences.csv   pixels whose burn status differs: class on the other side, on or near a boundary
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from common import BURN, CLASSES, log, put_numbers, scores


def run(ctx):
    try:
        import burnscar.flatsat_report as FR
    except Exception as e:
        log(f"burnscar.flatsat_report not importable ({e}): run install_flatsat_report.py first")
        return
    try:
        from burnscar import labels as L
    except Exception:
        L = None
    out = ctx.d("flatsat")
    run_dir = ctx.p(ctx.a.flatsat)
    zips = sorted(run_dir.glob("service_argos_*.zip")) or sorted(ctx.root.glob("service_argos_*.zip"))
    if not zips:
        log(f"no service_argos_*.zip in {run_dir}")
        return
    fl = FR.load_run(zips[0], run_dir)
    gdir = next((p for p in (ctx.root / "deliveries/flatsat_dryrun/output/L1C-flatsat", ctx.root / "results/argos_record")
                 if p.exists()), None)
    ground = FR.ground_maps(gdir, fl["summary"].get("version")) if gdir else None
    if not ground or not ground[0]:
        log("no ground run of the same chips found")
        return
    total, rows, diffs = np.zeros((6, 6), np.int64), [], []
    for tag in fl["chips"].tag.unique():
        sc = FR.assemble(fl, tag, str(ctx.root / "data"), ground, L)
        if sc is None or sc.get("ground") is None:
            continue
        g, p = sc["ground"], sc["pred"]
        both = (g < 6) & (p < 6)
        cm = np.bincount(g[both].astype(np.int64) * 6 + p[both], minlength=36).reshape(6, 6)
        total += cm
        rows.append(dict(scene=tag, **scores(cm), fresh_old_swaps=int(cm[1, 2] + cm[2, 1])))
        gb, pb = np.isin(g, BURN), np.isin(p, BURN)
        d = both & (gb != pb)
        gg = np.where(g < 6, g, 0).astype(np.uint8)
        edge = ndimage.maximum_filter(gg, size=3) != ndimage.minimum_filter(gg, size=3)
        dist = ndimage.distance_transform_edt(~edge)
        other = np.where(gb, p, g)[d]
        rec = dict(scene=tag, differing_px=int(d.sum()), burn_union_px=int((both & (gb | pb)).sum()),
                   on_boundary=float((dist[d] <= 0).mean()) if d.any() else np.nan,
                   within_1px=float((dist[d] <= 1).mean()) if d.any() else np.nan,
                   within_2px=float((dist[d] <= 2).mean()) if d.any() else np.nan,
                   burn_only_ground=int((d & gb).sum()), burn_only_flatsat=int((d & pb).sum()))
        for k, c in enumerate(CLASSES):
            if k not in BURN:
                rec[f"other_side_{c}"] = int((other == k).sum())
        diffs.append(rec)
        log(f"{tag}: burn IoU {rows[-1]['burn_iou']:.3f}, {rec['differing_px']} px differ in burn status, "
            f"{rec['within_1px']:.0%} of them within 1 px of a class boundary")
    if not rows:
        log("nothing compared")
        return
    s = scores(total)
    rows.append(dict(scene="all", **s, fresh_old_swaps=int(total[1, 2] + total[2, 1])))
    pd.DataFrame(rows).to_csv(out / "per_scene.csv", index=False)
    pd.DataFrame(total, index=CLASSES, columns=CLASSES).to_csv(out / "confusion.csv")
    D = pd.DataFrame(diffs)
    D.to_csv(out / "burn_differences.csv", index=False)
    n = D.differing_px.sum()
    oth = {c: D[f"other_side_{c}"].sum() / max(n, 1) for c in CLASSES if f"other_side_{c}" in D}
    w1 = float((D.within_1px * D.differing_px).sum() / max(n, 1))
    log("all four scenes, rows ground, columns flatsat:\n"
        + pd.DataFrame(total, index=CLASSES, columns=CLASSES).to_string()
        + f"\nburn IoU {s['burn_iou']:.3f}, fresh IoU {s['fresh_iou']:.3f}, old IoU {s['old_iou']:.3f}; burn status "
          f"differs on {n} px, {w1:.0%} within 1 px of a class boundary; the other side: "
        + ", ".join(f"{c} {v:.0%}" for c, v in oth.items()))
    put_numbers(ctx, "Flat", {"Same": f"{100 * s['same']:.2f}", "BurnIoU": f"{s['burn_iou']:.3f}",
                              "BurnFOne": f"{s['burn_f1']:.3f}", "FreshIoU": f"{s['fresh_iou']:.3f}",
                              "SwapShare": f"{100 * (total[1, 2] + total[2, 1]) / max(total[np.ix_(BURN, BURN)].sum(), 1):.1f}",
                              "EdgeShare": f"{100 * w1:.0f}",
                              "OtherClear": f"{100 * oth.get('clear', 0):.0f}",
                              "OtherShadow": f"{100 * oth.get('shadow', 0):.0f}",
                              "OtherCloud": f"{100 * oth.get('cloud', 0):.0f}"})


STAGES = {"flatsat": run}
