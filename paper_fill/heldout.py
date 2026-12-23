"""Stage heldout (GPU): every trained network and two index thresholds on the held-out windows, counted per scene.

Every training is scored the way PyNAS scores it: the finalists, the hand-designed U-Nets, the ablations and the
teacher, on the test windows (heo_test, phisat2_test, s2_test). The input comes from D.batch_input, the labels go
through D.class_lut, the networks run as an FP16 deploy copy and the teacher in FP32. For each training the stage
writes one 6 x 6 confusion matrix per scene and resolution to heldout/counts.csv. From these the stats stage gets
the mean and spread over the trainings, the scene bootstrap, the per-scene tests, old burns and the results by
sensor.

Also:
  BAI and GEMI          threshold set on heo_val (best fresh-burn IoU), counted the same way (labels 'BAI', 'GEMI')
  fp16_vs_fp32.csv      the selected network in FP16 against FP32, three trainings, heo_test
  class_spectra.csv     reflectance of each class in the seven bands (HEO training windows); separability.csv
  architecture.txt      the layers of the selected network, with output shapes and parameters
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import CM_COLS, log, put_numbers, scores

TEST_SETS = ["heo_test", "phisat2_test", "s2_test"]
BANDS = ["blue", "green", "red", "re1", "re2", "re3", "nir"]


class T:
    """PyNAS, torch and the device, opened once."""

    def __init__(self, ctx):
        import torch
        import paper_prep2 as PP
        from pynas.train.precision import deploy_copy
        self.torch, self.PP, self.deploy_copy = torch, PP, deploy_copy
        self.PY = PP.Pynas(ctx.root, ctx.a.config)
        self.D, self.spec = self.PY.D, self.PY.spec
        self.dev = PP.pick_device(ctx.a.gpu) or torch.device("cpu")
        self.lut = self.D.class_lut(self.spec, self.dev)
        mv = list(self.spec.mask_values)
        self.lut_np = np.full(256, -1, np.int64)
        self.lut_np[mv] = np.arange(len(mv))
        self.scale = float(self.spec.scale)
        self.quick = ctx.a.quick
        log(f"PyNAS {self.PY.version}, device {self.dev}")

    def open(self, name):
        try:
            return self.D.open_set(self.spec, name, teacher=False)
        except Exception as e:
            log(f"set {name}: not opened ({e})")
            return None

    def n(self, s):
        return min(len(s["refl"]), 64) if self.quick else len(s["refl"])

    @staticmethod
    def keys(s, n):
        w = s["windows"]
        sc = w["scene"].astype(str).to_numpy()[:n] if "scene" in w else np.full(n, s["name"])
        g = pd.to_numeric(w["gsd"], errors="coerce").round(2).to_numpy()[:n] if "gsd" in w else np.zeros(n)
        return sc, g

    def batch(self, s, k, e):
        torch = self.torch
        m = torch.from_numpy(np.ascontiguousarray(s["mask"][k:e])).to(self.dev)
        x = self.D.batch_input(torch.from_numpy(np.ascontiguousarray(s["refl"][k:e])).to(self.dev), m, self.spec)
        return x, m

    def runner(self, net, s, half):
        x, _ = self.batch(s, 0, min(4, len(s["refl"])))
        return self.deploy_copy(net, x, half=True) if half else net.float()


def list_runs(t, ctx):
    """[(label, seed, run folder, precision)] of every finished training in the PyNAS queues (finalists first, so a
    run reused under another label keeps its finalist label)."""
    PY = t.PY
    queues = [PY.fq] + sorted(PY.r2.rglob("queue.json")) + sorted((PY.base / "teacher").rglob("queue.json"))
    runs, seen = [], set()
    for q in queues:
        if not q.exists():
            continue
        teacher = "teacher" in str(q.relative_to(PY.base))
        try:
            res = PY.final.results(q)
            base = Path(PY.runner.read_queue(q)["out"])
        except Exception as e:
            log(f"{q}: not read ({e})")
            continue
        base = base if base.is_absolute() else ctx.root / base
        if res is None or not len(res) or "label" not in res:
            continue
        for r in res.itertuples():
            d = base / str(r.run)
            if not d.exists():
                continue
            k = str(d.resolve())
            if k in seen:
                continue
            seen.add(k)
            lab = str(r.label)
            seed = pd.to_numeric(getattr(r, "seed", 0), errors="coerce")
            runs.append((("teacher" if teacher and not lab.startswith("teacher") else lab),
                         int(seed) if np.isfinite(seed) else 0, d,
                         "fp32" if teacher or lab.startswith("teacher") else "fp16"))
    return runs


def count_net(t, net, s, half):
    """{(scene, gsd): 36 counts} of the network on the stored set s, as PyNAS evaluates it."""
    torch = t.torch
    n = t.n(s)
    sc, g = t.keys(s, n)
    run = t.runner(net, s, half)
    acc = {}
    with torch.no_grad():
        for k in range(0, n, 32):
            e = min(k + 32, n)
            x, m = t.batch(s, k, e)
            pred = run(x.half() if half else x).float().argmax(1)
            y = t.lut[m.long()]
            code = torch.where(y >= 0, y * 6 + pred, torch.full_like(y, 36))
            for i in range(e - k):
                c = torch.bincount(code[i].flatten(), minlength=37)[:36].cpu().numpy()
                key = (sc[k + i], float(g[k + i]))
                acc[key] = acc.get(key, 0) + c
    return acc


def rows_of(acc, set_name, label, seed, run, prec):
    out = []
    for (scene, gsd), c in acc.items():
        r = dict(set=set_name, scene=scene, gsd=gsd, label=label, seed=seed, run=str(run), precision=prec)
        r.update(zip(CM_COLS, np.asarray(c, np.int64).tolist()))
        out.append(r)
    return out


# ---- index thresholds ------------------------------------------------------------------------------------------------
def indices(refl):
    """log10 BAI and -GEMI of reflectance (N, 7, H, W): for both, higher means more likely burnt."""
    R, N = refl[:, 2], refl[:, 6]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        bai = np.log10(1.0 / ((0.1 - R) ** 2 + (0.06 - N) ** 2 + 1e-12))
        eta = (2 * (N ** 2 - R ** 2) + 1.5 * N + 0.5 * R) / (N + R + 0.5)
        gemi = eta * (1 - 0.25 * eta) - (R - 0.125) / (1 - R)
    return {"BAI": bai, "GEMI": -gemi}


def chunks(t, s, size=48):
    n = t.n(s)
    for k in range(0, n, size):
        e = min(k + size, n)
        refl = np.asarray(s["refl"][k:e], np.float32) / t.scale
        y = t.lut_np[np.asarray(s["mask"][k:e], np.int64)]
        yield k, e, refl, y


def best_threshold(pos, neg, edges):
    """Threshold (burnt when value >= it) with the best IoU of the positive class, from histograms."""
    tp = np.cumsum(pos[::-1])[::-1]
    fp = np.cumsum(neg[::-1])[::-1]
    P = pos.sum()
    u = tp + fp + (P - tp)
    i = np.where(u > 0, tp / np.maximum(u, 1), 0)
    j = int(np.argmax(i))
    return float(edges[j]), float(i[j])


def baselines(t, sets, val):
    """BAI and GEMI: thresholds on heo_val, then counts on the test sets."""
    first = next(chunks(t, val, 64))[2]
    lim = {k: np.nanpercentile(v[np.isfinite(v)], [0.05, 99.95]) for k, v in indices(first).items()}
    edges = {k: np.linspace(lo, hi, 4001) for k, (lo, hi) in lim.items()}
    pos = {k: np.zeros(4001) for k in lim}
    neg = {k: np.zeros(4001) for k in lim}
    for _, _, refl, y in chunks(t, val):
        for k, v in indices(refl).items():
            ok = (y >= 0) & np.isfinite(v)
            b = np.clip(np.searchsorted(edges[k], v[ok], side="right") - 1, 0, 4000)
            pos[k] += np.bincount(b[y[ok] == 1], minlength=4001)
            neg[k] += np.bincount(b[y[ok] != 1], minlength=4001)
    thr = {k: best_threshold(pos[k], neg[k], edges[k]) for k in lim}
    for k, (v, i) in thr.items():
        log(f"{k}: threshold {v:.4f} ({'log10 BAI' if k == 'BAI' else '-GEMI'}), fresh-burn IoU on heo_val {i:.3f}")
    rows = []
    for name, s in sets.items():
        n = t.n(s)
        sc, g = t.keys(s, n)
        acc = {k: {} for k in thr}
        for k0, e, refl, y in chunks(t, s):
            for k, v in indices(refl).items():
                pred = (np.nan_to_num(v, nan=-np.inf) >= thr[k][0]).astype(np.int64)
                code = np.where(y >= 0, y * 6 + pred, 36)
                for i in range(e - k0):
                    key = (sc[k0 + i], float(g[k0 + i]))
                    acc[k][key] = acc[k].get(key, 0) + np.bincount(code[i].ravel(), minlength=37)[:36]
        for k in thr:
            rows += rows_of(acc[k], name, k, 0, f"threshold {thr[k][0]:.5f}", "index")
    return rows, thr


# ---- FP16 against FP32, spectra, architecture -------------------------------------------------------------------------
def fp16_vs_fp32(t, net, s):
    torch = t.torch
    n = t.n(s)
    r16, r32 = t.runner(net, s, True), net.float()
    cm = np.zeros(36, np.int64)
    with torch.no_grad():
        for k in range(0, n, 32):
            x, m = t.batch(s, k, min(k + 32, n))
            p16 = r16(x.half()).float().argmax(1)
            p32 = r32(x).float().argmax(1)
            v = m != t.spec.nodata
            cm += torch.bincount((p32 * 6 + p16)[v], minlength=36)[:36].cpu().numpy()
    return cm.reshape(6, 6)


def spectra(t, s, max_windows=2000, per_class=300_000, seed=7):
    w = s["windows"]
    idx = np.arange(len(s["refl"]))
    if "source" in w:
        idx = idx[w["source"].astype(str).str.lower().str.startswith("heo").to_numpy()]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(idx, min(len(idx), 100 if t.quick else max_windows), replace=False))
    names = [str(c) for c in t.spec.class_names]
    vals = {k: [] for k in range(len(names))}
    have = np.zeros(len(names), np.int64)
    for k in range(0, len(idx), 32):
        sel = idx[k:k + 32]
        refl = np.asarray(s["refl"][sel], np.float32) / t.scale
        y = t.lut_np[np.asarray(s["mask"][sel], np.int64)]
        for c in range(len(names)):
            if have[c] >= per_class:
                continue
            nn, rr, cc = np.nonzero(y == c)
            if not len(nn):
                continue
            take = rng.choice(len(nn), min(len(nn), 4000), replace=False)
            v = refl[nn[take], :, rr[take], cc[take]]
            vals[c].append(v)
            have[c] += len(v)
    rows, stats = [], {}
    for c, name in enumerate(names):
        if not vals[c]:
            continue
        v = np.concatenate(vals[c])
        stats[name] = (v.mean(0), v.std(0))
        q = np.percentile(v, [5, 25, 50, 75, 95], axis=0)
        for b, band in enumerate(BANDS):
            rows.append(dict(cls=name, band=band, n=len(v), mean=v[:, b].mean(), sd=v[:, b].std(), p5=q[0, b],
                             p25=q[1, b], p50=q[2, b], p75=q[3, b], p95=q[4, b]))
    sep = []
    for a_, b_ in [("fresh", "clear"), ("old", "clear"), ("fresh", "old"), ("fresh", "shadow"), ("fresh", "water"),
                   ("old", "shadow")]:
        if a_ in stats and b_ in stats:
            (ma, sa), (mb, sb) = stats[a_], stats[b_]
            m = np.abs(ma - mb) / (sa + sb)
            sep.append(dict(pair=f"{a_} - {b_}", **{band: float(m[i]) for i, band in enumerate(BANDS)}))
    return pd.DataFrame(rows), pd.DataFrame(sep)


def architecture(t, net, s, path):
    torch = t.torch
    x, _ = t.batch(s, 0, 1)
    recs, hooks = [], []
    for name, mod in net.named_modules():
        if name and not any(True for _ in mod.children()):
            def hook(m, i, o, name=name):
                o = o[0] if isinstance(o, (tuple, list)) else o
                recs.append((name, type(m).__name__, tuple(o.shape) if hasattr(o, "shape") else "",
                             sum(p.numel() for p in m.parameters(recurse=False))))
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        net.float()(x)
    for h in hooks:
        h.remove()
    lines = [str(net), "", f"input {tuple(x.shape)}", f"{'layer':48s} {'type':22s} {'output':24s} parameters"]
    lines += [f"{n:48s} {ty:22s} {str(sh):24s} {p}" for n, ty, sh, p in recs]
    lines.append(f"total parameters {sum(p.numel() for p in net.parameters()):,}")
    Path(path).write_text("\n".join(lines) + "\n")
    log("written", path)


# ---- stage -----------------------------------------------------------------------------------------------------------
def run(ctx):
    out = ctx.d("heldout")
    t = T(ctx)
    sets = {n: s for n in TEST_SETS if (s := t.open(n)) is not None}
    f = out / "counts.csv"
    old = pd.read_csv(f) if f.exists() and not ctx.a.force else pd.DataFrame()
    done = set(zip(old.label.astype(str), old.seed, old.run.astype(str))) if len(old) else set()
    if len(old) and "BAI" in set(old.label):
        log("BAI and GEMI already counted")
    else:
        val = t.open("heo_val")
        if val is not None:
            rows, thr = baselines(t, sets, val)
            old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
            old.to_csv(f, index=False)
            put_numbers(ctx, "Base", {"BAIthr": f"{10 ** thr['BAI'][0]:.0f}", "GEMIthr": f"{-thr['GEMI'][0]:.3f}",
                                      "BAIvalIoU": f"{thr['BAI'][1]:.2f}", "GEMIvalIoU": f"{thr['GEMI'][1]:.2f}"})
    runs = list_runs(t, ctx)
    log(f"{len(runs)} trainings found: " + ", ".join(sorted({r[0] for r in runs})))
    choice, flown = t.PP.chosen_runs(t.PY)
    for lab, seed, d, prec in runs:
        if (lab, seed, str(d)) in done:
            continue
        log(f"{lab}, seed {seed} ({prec}): {d}")
        try:
            net = t.PY.runner.load_result(d, t.dev).to(t.dev).float().eval()
        except Exception as e:
            log(f"  not loaded ({e})")
            continue
        rows = []
        for name, s in sets.items():
            acc = count_net(t, net, s, prec == "fp16")
            rows += rows_of(acc, name, lab, seed, d, prec)
            cm = sum(acc.values()).reshape(6, 6)
            sc = scores(cm)
            log(f"  {name}: fresh IoU {sc['fresh_iou']:.3f}, burn IoU {sc['burn_iou']:.3f}")
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        old.to_csv(f, index=False)
        del net
        t.torch.cuda.empty_cache() if t.dev.type == "cuda" else None
    # the selected network: FP16 against FP32, architecture
    fp = []
    for seed, d in (flown if "heo_test" in sets else []):
        net = t.PY.runner.load_result(d, t.dev).to(t.dev).float().eval()
        cm = fp16_vs_fp32(t, net, sets["heo_test"])
        sc = scores(cm)
        fp.append(dict(seed=seed, same=sc["same"], burn_iou=sc["burn_iou"], fresh_iou=sc["fresh_iou"],
                       old_iou=sc["old_iou"], **{c: v for c, v in zip(CM_COLS, cm.ravel())}))
        log(f"FP16 against FP32, seed {seed}: same class {sc['same']:.4%}, burn IoU {sc['burn_iou']:.3f}, "
            f"fresh IoU {sc['fresh_iou']:.3f}")
        if seed == flown[0][0]:
            architecture(t, net, sets["heo_test"], out / "architecture.txt")
    if fp:
        F = pd.DataFrame(fp)
        F.to_csv(out / "fp16_vs_fp32.csv", index=False)
        put_numbers(ctx, "Prec", {"Same": f"{100 * F.same.mean():.2f}", "BurnIoU": f"{F.burn_iou.mean():.3f}",
                                  "FreshIoU": f"{F.fresh_iou.mean():.3f}"})
    if not (out / "class_spectra.csv").exists() or ctx.a.force:
        tr = t.open(t.spec.train if hasattr(t.spec, "train") else "train")
        if tr is not None:
            sp, sep = spectra(t, tr)
            sp.to_csv(out / "class_spectra.csv", index=False)
            sep.to_csv(out / "separability.csv", index=False)
            log("written class_spectra.csv, separability.csv")
            print(sep.round(2).to_string(index=False), flush=True)


STAGES = {"heldout": run}
