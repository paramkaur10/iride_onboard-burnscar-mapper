"""Stage stats (CPU, seconds): Table 3 and its statistics, from heldout/counts.csv.

  tables/tab_heldout.tex   Table 3: the selected network, the U-Nets, the teacher, BAI and GEMI (mean +- sd over the
                           trainings, pooled over the test windows)
  tables/tab_nas.tex       every network, for the supplement or the Scientific Reports paper
  tables/tab_scene_tests   per-scene comparisons of the selected network (Wilcoxon, Holm-corrected) with the
                           scene-bootstrap intervals of the difference
  tables/tab_confusion     confusion matrix of the selected network on the HEO test windows (old burns)
  tables/tab_sensor        the selected network by HEO satellite
  stats/check_against_seed_spread.csv   the recomputed means against those in the draft (should agree)
"""
import numpy as np
import pandas as pd

from common import CLASSES, CM_COLS, log, num, pm, put_numbers, read_csv, sat_of, scene_key, scores, tex, write_rows

UNETS = {"smp:Unet:efficientnet-b0": "EfficientNet-B0 U-Net$^{a}$",
         "smp:Unet:efficientnet-b0:depth=4:decoder=64-32-16-8": "EfficientNet-B0 U-Net, slim",
         "smp:Unet:mobilenet_v2:depth=4:decoder=64-32-16-8": "MobileNetV2 U-Net, slim"}
# indexes into the 36 counts (reference * 6 + map)
FRESH = dict(tp=[7], ref=list(range(6, 12)), pred=[1, 7, 13, 19, 25, 31])
BURNG = dict(tp=[7, 8, 13, 14], ref=list(range(6, 18)), pred=[i * 6 + j for i in range(6) for j in (1, 2)])


def labels(ctx):
    import paper_prep2 as PP
    base = ctx.p(ctx.a.pynas_out)
    choice = PP.read_json(base / "review_finalists" / "choice.json") or {}
    pick = PP.read_json(base / "final_r2" / "finalists.json") or {}
    flown, ruled = choice.get("label"), pick.get("label")

    def nice(L):
        L = str(L)
        if L == flown:
            return "Selected network"
        if L == "BAI":
            return "Burned Area Index, threshold"
        if L == "GEMI":
            return "GEMI, threshold"
        if L.startswith("teacher"):
            return "Teacher (ResNet-50 U-Net, FP32)"
        if L.startswith("finalist"):
            return f"PyNAS finalist F{L.split()[-1]}"
        if L.startswith("winner, "):
            what = {"no_kd": "without distillation", "fp32": "trained in FP32"}.get(L.split(", ", 1)[1], L)
            return f"F{str(ruled).split()[-1]}, {what}" if ruled else L
        if L == "winner":
            return f"PyNAS finalist F{str(ruled).split()[-1]}" if ruled else L
        return UNETS.get(L, L)
    return nice, flown


def ratio(tot, ix):
    tp = tot[..., ix["tp"]].sum(-1)
    u = tot[..., ix["ref"]].sum(-1) + tot[..., ix["pred"]].sum(-1) - tp
    return np.where(u > 0, tp / np.maximum(u, 1), np.nan)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * q[order]))
    r = np.empty(m)
    r[order] = adj
    out[ok] = r
    return out


def run(ctx):
    out = ctx.d("stats")
    D = read_csv(ctx.out / "heldout" / "counts.csv", "counts of the held-out stage")
    if D is None:
        return
    nice, flown = labels(ctx)
    D["label"] = D.label.astype(str)
    D["name"] = D.label.map(nice)
    D["key"] = D.scene.map(scene_key)
    M = D.groupby(["name", "label", "seed", "set"])[CM_COLS].sum().reset_index()
    for c in ("fresh_iou", "burn_iou", "old_iou"):
        M[c] = [scores(r[CM_COLS].to_numpy(float).reshape(6, 6))[c] for _, r in M.iterrows()]
    M.to_csv(out / "per_training.csv", index=False)

    # ---- Table 3 and the table of every network ----
    sizes = read_csv(ctx.p("results/paper_prep2/seed_spread.csv"), "sizes of the networks")
    sz = sizes.drop_duplicates("label").set_index("label") if sizes is not None and "label" in sizes else None

    def cell(name, set_, col, k=3):
        v = M[(M.name == name) & (M.set == set_)][col].dropna()
        if not len(v):
            return "--", np.nan
        return pm(v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, k), v.mean()

    rows_all, T = [], []
    for name, g in M.groupby("name", sort=False):
        lab = g.label.iloc[0]
        p, mb, lat = ((sz.loc[lab, "params_M"], sz.loc[lab, "ir_mb"], sz.loc[lab, "latency_ms"])
                      if sz is not None and lab in sz.index else (np.nan, np.nan, np.nan))
        c = [cell(name, "heo_test", "fresh_iou"), cell(name, "heo_test", "burn_iou"),
             cell(name, "phisat2_test", "fresh_iou"), cell(name, "s2_test", "fresh_iou", 2)]
        T.append(dict(name=name, label=lab, trainings=g.seed.nunique(), params_M=p, ir_mb=mb, latency_ms=lat,
                      heo_fresh=c[0][1], heo_burn=c[1][1], phisat2_fresh=c[2][1], s2_fresh=c[3][1]))
        rows_all.append((name, f"{tex(name)} & {num(p, 3)} & {num(mb, 2)} & {num(lat, 1)} & "
                               + " & ".join(x[0] for x in c) + " \\\\"))
    T = pd.DataFrame(T)
    T.to_csv(out / "heldout_table.csv", index=False)
    main_order = ["Selected network", "EfficientNet-B0 U-Net$^{a}$", "EfficientNet-B0 U-Net, slim",
                  "MobileNetV2 U-Net, slim", "Teacher (ResNet-50 U-Net, FP32)", None,
                  "Burned Area Index, threshold", "GEMI, threshold"]
    byname = dict(rows_all)
    rows = [("\\midrule" if n is None else byname[n].replace(tex(n), n)) for n in main_order
            if n is None or n in byname]
    while rows and rows[-1] == "\\midrule":
        rows.pop()
    write_rows(ctx.table("tab_heldout.tex"), rows)
    write_rows(ctx.table("tab_nas.tex"), [r.replace(tex(n), n) for n, r in rows_all])
    if sizes is not None and "heo_test_labels_fresh_iou|mean" in sizes:
        chk = sizes[["label", "model", "heo_test_labels_fresh_iou|mean"]].merge(
            T[["label", "heo_fresh"]], on="label", how="inner")
        chk["difference"] = chk.heo_fresh - chk["heo_test_labels_fresh_iou|mean"]
        chk.to_csv(out / "check_against_seed_spread.csv", index=False)
        log("recomputed HEO fresh IoU against seed_spread.csv (largest difference "
            f"{chk.difference.abs().max():.4f}):\n" + chk.round(4).to_string(index=False))

    # ---- scenes of heo_test: bootstrap and paired tests ----
    H = D[D.set == "heo_test"].groupby(["name", "seed", "key"])[CM_COLS].sum()
    scenes = sorted(H.index.get_level_values("key").unique())
    S = {}                                               # name -> (trainings, scenes, 36)
    for name, g in H.groupby(level="name"):
        arr = []
        for seed, gg in g.groupby(level="seed"):
            arr.append(gg.droplevel([0, 1]).reindex(scenes).fillna(0).to_numpy(float))
        S[name] = np.stack(arr)
    flown_name = "Selected network"
    if flown_name not in S:
        log("the selected network is not in the counts: no scene statistics")
        return
    ref_fresh = S[flown_name][0][:, FRESH["ref"]].sum(1)
    keep = ref_fresh >= 500
    log(f"{keep.sum()} of {len(scenes)} HEO test scenes with at least 500 labelled fresh-burn pixels")
    rng = np.random.default_rng(ctx.a.seed)
    n = len(scenes)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(ctx.a.boot)]).astype(float)
    boot = {name: ratio(np.einsum("bs,tsk->tbk", W, A), FRESH).mean(0) for name, A in S.items()}
    per_scene = {name: np.nanmean(np.stack([ratio(a, FRESH) for a in A]), 0) for name, A in S.items()}
    rows, recs = [], []
    for name in S:
        lo, hi = np.nanpercentile(boot[name], [2.5, 97.5])
        rec = dict(name=name, ci_lo=lo, ci_hi=hi)
        if name != flown_name:
            d = boot[flown_name] - boot[name]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            dd = (per_scene[flown_name] - per_scene[name])[keep]
            dd = dd[np.isfinite(dd)]
            p = np.nan
            if len(dd) >= 5 and (dd != 0).any():
                from scipy.stats import wilcoxon
                p = float(wilcoxon(dd).pvalue)
            rec.update(diff=float(np.nanmean(d)), diff_lo=dlo, diff_hi=dhi, scenes=len(dd),
                       flown_better=int((dd > 0).sum()), other_better=int((dd < 0).sum()), wilcoxon_p=p)
        recs.append(rec)
    R = pd.DataFrame(recs)
    R["holm_p"] = holm(R.get("wilcoxon_p", pd.Series(np.nan, index=R.index)))
    R.to_csv(out / "scene_tests.csv", index=False)
    log("scene bootstrap and paired tests (fresh-burn IoU, HEO test):\n" + R.round(4).to_string(index=False))
    for r in R[R.name != flown_name].sort_values("holm_p").itertuples():
        rows.append(f"{r.name} & {int(r.scenes)} & {int(r.flown_better)}/{int(r.other_better)} & {r.diff:+.3f} & "
                    f"[{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] & {num(r.wilcoxon_p, 3)} & {num(r.holm_p, 3)} \\\\")
    write_rows(ctx.table("tab_scene_tests.tex"), rows)
    f0 = R[R.name == flown_name].iloc[0]
    sig = R[(R.name != flown_name) & (R.holm_p < 0.05)]
    put_numbers(ctx, "Hold", {"Scenes": int(keep.sum()), "ScenesAll": n,
                              "FreshCIlo": f"{f0.ci_lo:.3f}", "FreshCIhi": f"{f0.ci_hi:.3f}",
                              "SigBetter": int(((sig["diff"] > 0)).sum()), "Compared": int(len(R) - 1)})

    # ---- old burns: confusion matrix of the selected network ----
    for set_ in ("heo_test", "phisat2_test"):
        g = M[(M.name == flown_name) & (M.set == set_)]
        if not len(g):
            continue
        cm = g[CM_COLS].sum().to_numpy(float).reshape(6, 6)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / f"confusion_{set_}.csv")
        tag = "Heo" if set_ == "heo_test" else "Phi"
        put_numbers(ctx, "Old", {f"{tag}IoU": pm(g.old_iou.mean(), g.old_iou.std(ddof=1)),
                                 f"{tag}Share": f"{100 * cm[2].sum() / cm.sum():.2f}",
                                 f"{tag}AsFresh": f"{100 * cm[2, 1] / max(cm[2].sum(), 1):.0f}",
                                 f"{tag}AsClear": f"{100 * cm[2, 0] / max(cm[2].sum(), 1):.0f}"})
        if set_ == "heo_test":
            rows = []
            for i, c in enumerate(CLASSES):
                tot = cm[i].sum()
                cells = " & ".join(num(100 * cm[i, j] / tot, 1) if tot else "--" for j in range(6))
                rows.append(f"{c.capitalize()} & {100 * tot / cm.sum():.2f} & {cells} & "
                            f"{num(100 * cm[i, i] / max(cm[:, i].sum(), 1), 1)} \\\\")
            write_rows(ctx.table("tab_confusion.tex"), rows)

    # ---- by HEO satellite ----
    rows, recs = [], []
    Hs = D[(D.set == "heo_test") & (D.name == flown_name)].copy()
    Hs["sat"] = Hs.key.map(sat_of)
    for sat, g in Hs.groupby("sat"):
        per = g.groupby("seed")[CM_COLS].sum()
        f = [scores(r.to_numpy(float).reshape(6, 6)) for _, r in per.iterrows()]
        fr, bu = np.array([x["fresh_iou"] for x in f]), np.array([x["burn_iou"] for x in f])
        px = f[0]["fresh_ref_px"]
        recs.append(dict(sat=sat, scenes=g.key.nunique(), fresh_px=px, fresh_iou=np.nanmean(fr), burn_iou=np.nanmean(bu)))
        rows.append(f"{sat} & {g.key.nunique()} & {px / 1e3:.0f} & {pm(np.nanmean(fr), np.nanstd(fr, ddof=1))} & "
                    f"{pm(np.nanmean(bu), np.nanstd(bu, ddof=1))} \\\\")
    pd.DataFrame(recs).to_csv(out / "by_sensor.csv", index=False)
    write_rows(ctx.table("tab_sensor.tex"), rows)

    sel = T[T.name == flown_name]
    if len(sel):
        put_numbers(ctx, "Hold", {"Fresh": f"{sel.heo_fresh.iloc[0]:.3f}", "Burn": f"{sel.heo_burn.iloc[0]:.3f}"})
    for b in ("Burned Area Index, threshold", "GEMI, threshold"):
        r = T[T.name == b]
        if len(r):
            put_numbers(ctx, "Base", {("BAI" if b.startswith("Burned") else "GEMI") + "Fresh": f"{r.heo_fresh.iloc[0]:.3f}",
                                      ("BAI" if b.startswith("Burned") else "GEMI") + "Burn": f"{r.heo_burn.iloc[0]:.3f}"})


STAGES = {"stats": run}
