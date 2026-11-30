#!/usr/bin/env python3
"""Second run for the RSE paper: one tmux line, all day. Run it from the repository root, with l1b_l1c_test.py
(version 3.1, delivered with this script) next to it.

Stages, in this order (all of them by default; --stages to choose):

  preflight  about a minute: checks that the training stage can run (PyNAS, the pool with the teachers' predictions,
             the flown model and its three seeds, one augmented training step on the GPU, the export environment).
             If it fails, the stages that need it are skipped and the others still run.
  seeds      spread over the three trainings (seeds 0, 1, 2) of every network on the test split, from the stored
             scores (no GPU); sizes against the 5 MB limit; per-scene paired comparison of the flown network.
  noise      HEO noise over open sea, L1B and L1C, every acquisition. Replaces the noise pass of paper_prep.py, which
             wrote nothing: noise_diagnostics.csv says per acquisition how much sea was found, and the noise is a
             median over 160 m blocks of sea (robust to boats, wakes and the coast).
  augment    the flown network (finalist 4) fine-tuned from each of its three seeds, with augmentation (noise up to
             3 x the measured L1B noise, band shifts up to 2 px, pixel 2.5-2.9 m, band gains +-10 %, red edge binned
             as in the L1B) and, as the control, the same fine-tuning without it. Validation, a labelled stress test,
             the decision by the rule below, the test split once, and the export of the result (FP16 IR, MYRIAD)
             to models/onboard/burnscar_pynas_r2f4_aug/.
  l1b        the L1B stress test of l1b_l1c_test.py with the measured noise, for the flown and the augmented network.
  summary    results/paper_prep2/summary.md

    tmux new -s prep2
    python paper_prep2.py 2>&1 | tee results/paper_prep2_log.txt

    python paper_prep2.py --stages seeds,summary          # only some stages
    python paper_prep2.py --stages augment --steps 200    # a short training to try the stage

Decision rule, fixed before anything runs: the augmented network replaces the flown one only if (a) its mean
validation score over the three seeds is not lower than the flown network's mean minus one standard error, and (b)
its mean fresh-burn IoU over the perturbations of the labelled stress test (HEO validation windows, 2.5 m) is higher.
Of its seeds, the one with the best validation score is exported. The test split is read after the decision, once.

Every stage keeps what it has finished: started again, it carries on. The test split is read once (test.json);
after --force (training again) add --force-test to score the new networks on it.
"""
import argparse
import copy
import importlib
import json
import math
import queue as queue_mod
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ["preflight", "seeds", "noise", "augment", "l1b", "summary"]
NAMES = ["blue", "green", "red", "re1", "re2", "re3", "nir"]
GREEN, RED, NIR, RE = 1, 2, 6, (3, 4, 5)
CLASSES = ["clear", "fresh", "old", "cloud", "shadow", "water"]
LIMIT_MB = 5.0
LIMITS = ("ArgOS App Developer Guide (ARG-IT-USM-E-AOS-250001, issue 2, 17/02/2026), section 7 'Performance test': "
          "model size limit 5 MB; app size limit 100 KB; RAM at most 512 MB; at most 2 CPU cores (85 %); output at most "
          "100 MB; execution time depends on the application.")
AUG_NAME = "burnscar_pynas_r2f4_aug"
DEFAULT_SIGMA = 0.002   # reflectance, only if no noise could be measured (said in the summary)
RULE = ("The augmented network replaces the flown one only if (a) its mean validation score over the three seeds "
        "([Search] fitness, FP16, mean of the validation sets) is not lower than the flown network's mean minus one "
        "standard error, and (b) its mean fresh-burn IoU over the perturbations of the labelled stress test on the HEO "
        "validation windows (2.5 m) is higher. Of its seeds, the one with the best validation score is exported. The "
        "test split is read after the decision, once.")

# notebook 09 [9]: parameters (M), IR size (MB), predicted latency (ms per 256 x 256 tile) of the hand-designed U-Nets
SIZES_NB09 = {"smp:Unet:efficientnet-b0": (5.820, 12.055, 97.870),
              "smp:Unet:efficientnet-b0:depth=4:decoder=64-32-16-8": (0.604, 1.458, 73.015),
              "smp:Unet:mobilenet_v2:depth=4:decoder=64-32-16-8": (0.696, 1.596, 44.952)}
NICE = {"smp:Unet:efficientnet-b0": "U-Net EfficientNet-B0 (full)",
        "smp:Unet:efficientnet-b0:depth=4:decoder=64-32-16-8": "U-Net EfficientNet-B0, slim",
        "smp:Unet:mobilenet_v2:depth=4:decoder=64-32-16-8": "U-Net MobileNetV2, slim",
        "teacher": "teacher (ResNet-50 U-Net), per seed", "teacher, mean of seeds": "teacher, mean of the seeds"}

# labelled stress test: (name, settings); the same perturbation for every network
STRESS = [("clean", {}),
          ("noise 1 x measured", {"noise": 1}), ("noise 2 x measured", {"noise": 2}),
          ("noise 4 x measured", {"noise": 4}), ("noise 8 x measured", {"noise": 8}),
          ("all bands x 0.8", {"gain": 0.8}), ("all bands x 0.9", {"gain": 0.9}),
          ("all bands x 1.1", {"gain": 1.1}), ("all bands x 1.2", {"gain": 1.2}),
          ("NIR only x 0.9", {"nir": 0.9}), ("NIR only x 1.1", {"nir": 1.1}),
          ("bands shifted 1 px", {"shift": 1.0}), ("bands shifted 2 px", {"shift": 2.0}),
          ("bands shifted 5 px", {"shift": 5.0}),
          ("pixel 2.85 m", {"zoom": 2.5 / 2.85}), ("red edge binned 2 x 2", {"rebin": True}),
          ("L1B-like: 2.85 m, red edge binned, shifts 1 px, gains +-5 %, noise 1 x",
           {"zoom": 2.5 / 2.85, "rebin": True, "shift": 1.0, "gains_random": 0.05, "noise": 1})]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_json(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def short(label):
    s = str(label)
    return f"F{s.split()[-1]}" if s.startswith("finalist") else s


# ==== PyNAS ============================================================================================================
class Pynas:
    """The project's PyNAS (pyqnas/src) with configs/burnscar.ini, as the notebooks use it."""

    def __init__(self, root, config):
        root = Path(root).resolve()
        for p in (root / "pyqnas" / "src", root):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import pynas
        from pynas import config as C, final, runner
        from pynas.train import data as D
        from pynas.train import metrics as M
        self.version = getattr(pynas, "__version__", "?")
        self.C, self.final, self.runner, self.D, self.M = C, final, runner, D, M
        self.cfg = C.with_overrides(C.load(root / config), {"Final.finalists": "8"})
        self.spec = D.DataSpec.from_config(self.cfg)
        self.base = root / self.cfg.get("Run", "out")
        self.r2 = self.base / "final_r2"
        self.fq = self.r2 / "finalists" / "runs" / "queue.json"
        self.teacher_q = self.base / "teacher" / "runs" / "queue.json"

    def options(self, section):
        return dict(self.cfg.items(section)) if self.cfg.has_section(section) else {}


def chosen_runs(P):
    """The flown network (choice.json of notebook 12) and its three runs in the finalist queue: [(seed, run folder)]."""
    choice = read_json(P.base / "review_finalists" / "choice.json")
    if not choice:
        raise RuntimeError(f"no {P.base / 'review_finalists' / 'choice.json'}")
    res = P.final.results(P.fq)
    sel = res[res.label == choice["label"]].copy()
    if not len(sel):
        raise RuntimeError(f"no done run labelled {choice['label']!r} in {P.fq}")
    sel["seed"] = pd.to_numeric(sel.seed).astype(int)
    out = Path(P.runner.read_queue(P.fq)["out"])
    return choice, [(int(r.seed), out / r.run) for r in sel.sort_values("seed").itertuples()]


def pick_device(gpu=None):
    import torch
    if not torch.cuda.is_available():
        return None
    if gpu is not None:
        return torch.device(f"cuda:{int(gpu)}")
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return torch.device(f"cuda:{int(np.argmax(free))}")


def make_deq():
    """The dequantiser of the teachers' stored predictions (burnscar.pool or PyNAS)."""
    for name in ("pynas.train.data", "burnscar.pool"):
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        for fn in ("dequantise_logp", "dequantize_logp"):
            if hasattr(mod, fn):
                f = getattr(mod, fn)

                def deq(a, f=f):
                    a = np.asarray(a)
                    try:
                        out = np.asarray(f(a), np.float32)
                        if out.shape == a.shape:
                            return out
                    except Exception:
                        pass
                    return np.stack([np.asarray(f(x), np.float32) for x in a])
                deq.source = f"{name}.{fn}"
                return deq
    return None


def logp_mode(x):
    """What an array of per-pixel class scores (N, K, H, W) holds: 'logp', 'prob' or 'logits'."""
    x = np.asarray(x, np.float64)
    if np.all(x <= 1e-3) and abs(float(np.exp(x).sum(1).mean()) - 1) < 0.05:
        return "logp"
    if np.all(x >= -1e-6) and np.all(x <= 1 + 1e-6) and abs(float(x.sum(1).mean()) - 1) < 0.05:
        return "prob"
    return "logits"


class Input:
    """D.batch_input (the network's input, normalised, unlabelled pixels set to 0 as in training) on the GPU if it
    runs there, else on the CPU."""

    def __init__(self, P, dev):
        self.D, self.spec, self.dev, self.cpu, self.cast = P.D, P.spec, dev, False, None

    def __call__(self, stored, m):
        if self.cast is not None:      # batch_input wants the stored integer type: rounded, on the CPU
            import torch
            hi = 65535 if self.cast == torch.uint16 else 2 ** 31 - 1
            x = self.D.batch_input(stored.round().clamp(0, hi).cpu().to(self.cast), m.cpu(), self.spec)
            return x.to(self.dev).float()
        if not self.cpu:
            try:
                return self.D.batch_input(stored, m, self.spec).to(self.dev).float()
            except Exception as e:
                log(f"batch_input on the GPU failed ({e}); on the CPU from now on")
                self.cpu = True
        return self.D.batch_input(stored.cpu(), m.cpu(), self.spec).to(self.dev).float()


class Ctx:
    """Everything the training stage needs, opened once."""

    def __init__(self, a, sigma, open_train=True):
        import torch
        import torch.nn.functional as F
        self.torch, self.F, self.a = torch, F, a
        self.P = P = Pynas(a.root, a.config)
        self.spec, self.cfg, self.D, self.M = P.spec, P.cfg, P.D, P.M
        self.dev = pick_device(a.gpu)
        if self.dev is None:
            raise RuntimeError("no CUDA GPU")
        self.choice, self.seed_runs = chosen_runs(P)
        self.scale = float(getattr(self.spec, "scale", 1.0) or 1.0)
        self.nodata = int(self.spec.nodata)
        self.target = int(self.spec.target)
        names = [str(c).lower() for c in getattr(self.spec, "class_names", CLASSES)]
        self.ncls = len(names)
        self.burn = [k for k, c in enumerate(names) if c in ("fresh", "old")] or [1, 2]
        self.inp = Input(P, self.dev)
        t = P.options("Train")

        def opt(keys, cast, default):
            for k in keys:
                if k in t:
                    try:
                        return cast(str(t[k]).split(";")[0].split("#")[0].strip())
                    except Exception:
                        pass
            return default
        self.st = dict(batch=opt(["batch_size", "batch"], int, 16),
                       lr=opt(["lr", "learning_rate", "max_lr"], float, 1e-3) * a.lr_factor,
                       kd=opt(["kd_weight"], float, 1.0), T=opt(["kd_temperature", "temperature"], float, 1.0),
                       dice=opt(["dice_weight"], float, 0.0))
        self.prob = dict(zoom=0.5, shift=0.5, rebin=0.3, gain=0.8, noise=0.8, shift_px=a.shift_px, gain_range=a.gain,
                         noise_max=a.noise_max, gsd_max=a.gsd_max)
        sig = np.asarray(sigma if sigma is not None else np.full(7, DEFAULT_SIGMA), np.float32)
        self.sigma = sig
        self.sigma_t = torch.tensor(sig, device=self.dev).view(1, 7, 1, 1)
        self.sets, self.train, self.tnet = {}, None, None
        if open_train:
            self.open_train(a.train_set)
            self.input_difference = self.check_input()

    def check_input(self):
        """batch_input on the float values the augmentation makes must equal batch_input on the stored values."""
        torch = self.torch
        r0 = np.ascontiguousarray(self.train["refl"][:2])
        m0 = np.ascontiguousarray(self.train["mask"][:2])
        x1 = self.D.batch_input(torch.from_numpy(r0), torch.from_numpy(m0), self.spec).float()
        mm = torch.from_numpy(m0.astype(np.int64)).to(self.dev)
        x2 = self.inp(torch.from_numpy(r0.astype(np.float32)).to(self.dev), mm).cpu()
        d = float((x1 - x2).abs().max())
        if d > 1e-4 and np.issubdtype(r0.dtype, np.integer):
            log(f"batch_input differs for float input ({d:.3g}): the augmented values go in as {r0.dtype}")
            self.inp.cast = torch.from_numpy(r0[:1, :1, :1, :1].copy()).dtype
            d = float((x1 - self.inp(torch.from_numpy(r0.astype(np.float32)).to(self.dev), mm).cpu()).abs().max())
        if d > 1e-4:
            raise RuntimeError(f"the network input from the augmented values differs from PyNAS's by {d:.3g}")
        return d

    # ---- data ----
    def set(self, n):
        if n not in self.sets:
            self.sets[n] = self.D.open_set(self.spec, n, teacher=False)
        return self.sets[n]

    def open_train(self, name):
        try:
            s = self.D.open_set(self.spec, name, teacher=True)
        except Exception as e:
            log(f"open_set({name!r}, teacher=True) failed ({e}); without the teachers' predictions")
            s = self.D.open_set(self.spec, name, teacher=False)
        self.train = s
        w = s.get("windows")
        self.gsd = (pd.to_numeric(w["gsd"], errors="coerce").to_numpy()
                    if isinstance(w, pd.DataFrame) and "gsd" in w else None)
        self.deq, self.tmode = None, None
        if "teacher" in s:
            raw = np.asarray(s["teacher"][:2])
            deq = make_deq()
            lp = deq(raw) if deq is not None else raw.astype(np.float32)
            self.tmode = logp_mode(lp)
            if lp.shape[1] == self.ncls:
                self.deq = deq if deq is not None else (lambda a_: np.asarray(a_, np.float32))
                self.deq_source = getattr(deq, "source", "stored as float")
            else:
                log(f"the stored teacher predictions have {lp.shape[1]} classes, not {self.ncls}: not used")
        if self.deq is None:
            from pynas import teacher as TT
            nets = TT.models(self.P.teacher_q, self.dev)
            self.tnet = self.P.final.Mean(nets).eval()
            self.deq_source = f"teachers run on the fly ({len(nets)} from {self.P.teacher_q})"
        self.cw = self.class_weights()

    def teacher_logp(self, a):
        lp = self.deq(a)
        if self.tmode == "prob":
            return np.log(np.clip(lp, 1e-6, None)).astype(np.float32)
        if self.tmode == "logits":
            lp = lp - lp.max(1, keepdims=True)
            return (lp - np.log(np.exp(lp).sum(1, keepdims=True))).astype(np.float32)
        return lp

    def class_weights(self, n=2000, cap=10.0):
        rng = np.random.default_rng(7)
        N = len(self.train["mask"])
        idx = np.sort(rng.choice(N, min(n, N), replace=False))
        m = np.asarray(self.train["mask"][idx]).ravel()
        m = m[(m != self.nodata) & (m < self.ncls)]
        f = np.bincount(m.astype(np.int64), minlength=self.ncls)[:self.ncls].astype(float)
        f /= max(f.sum(), 1)
        w = 1 / np.sqrt(np.maximum(f, 1e-6))
        w /= (f * w).sum()
        w = np.minimum(w, cap)
        self.class_freq = f
        return self.torch.tensor(w, dtype=self.torch.float32, device=self.dev)

    def load(self, run_dir):
        net = self.P.runner.load_result(Path(run_dir), self.dev)
        return net.to(self.dev).float().eval()


# ==== augmentation (GPU, reflectance) ==================================================================================
def dihedral(x, k):
    import torch
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, k % 4, dims=(-2, -1)) if k % 4 else x


def shift_bands(x, d):
    """x (b, C, H, W); d (b, C, 2) shifts in pixels (dy, dx), bilinear."""
    import torch
    import torch.nn.functional as F
    b, C, H, W = x.shape
    theta = torch.zeros(b * C, 2, 3, device=x.device, dtype=torch.float32)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = (2.0 * d[..., 1] / W).reshape(-1)
    theta[:, 1, 2] = (2.0 * d[..., 0] / H).reshape(-1)
    grid = F.affine_grid(theta, (b * C, 1, H, W), align_corners=False)
    y = F.grid_sample(x.reshape(b * C, 1, H, W).float(), grid, mode="bilinear", padding_mode="border",
                      align_corners=False)
    return y.reshape(b, C, H, W)


def up2(c):
    """(b, k, h, w) -> (b, k, 2h, 2w): l1b_l1c_test.upsample2 (bilinear x 2, top-left aligned, as the L1B red edge)."""
    import torch

    def one(t, dim):
        n = t.shape[dim]
        prev = torch.cat([t.narrow(dim, 0, 1), t.narrow(dim, 0, n - 1)], dim)
        nxt = torch.cat([t.narrow(dim, 1, n - 1), t.narrow(dim, n - 1, 1)], dim)
        return torch.stack([0.75 * t + 0.25 * prev, 0.75 * t + 0.25 * nxt], dim + 1).flatten(dim, dim + 1)
    return one(one(c, 2), 3)


def rebin_re(x):
    """The red-edge bands averaged 2 x 2 and brought back to the full grid, as in the L1B on the ground."""
    import torch.nn.functional as F
    y = x.clone()
    H, W = x.shape[-2:]
    c = F.avg_pool2d(x[:, list(RE)], 2)
    y[:, list(RE)] = up2(c)[..., :H, :W]
    return y


def zoom_shrink(x, m, lp, z, nodata):
    """Content shrunk by z (< 1: a coarser pixel, 2.5 m -> 2.5 / z m); outside the window: no data."""
    import torch
    import torch.nn.functional as F
    b, C, H, W = x.shape
    theta = torch.zeros(b, 2, 3, device=x.device, dtype=torch.float32)
    theta[:, 0, 0] = 1.0 / z
    theta[:, 1, 1] = 1.0 / z
    grid = F.affine_grid(theta, (b, C, H, W), align_corners=False)
    inside = (grid.abs() <= 1).all(-1)
    valid = (x != 0).any(1, keepdim=True).float()
    x2 = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    v2 = F.grid_sample(valid, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5
    x2 = x2 * v2
    m2 = F.grid_sample(m[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                       align_corners=False)[:, 0].round().long()
    m2 = torch.where(inside, m2, torch.full_like(m2, nodata))
    lp2 = None
    if lp is not None:
        p = F.grid_sample(lp.exp(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        lp2 = torch.log(p.clamp(min=1e-6))
    return x2, m2, lp2


def augment_batch(rho, m, lp, gsd, gen, ctx, on):
    """Flips and quarter turns always (as the PyNAS trainer); with on, the sensor's perturbations. Returns the input,
    the labels, the teacher's log-probabilities and the clean input (only flipped and resampled) for a teacher run on
    the fly."""
    import torch
    B, dev, pr = len(rho), rho.device, ctx.prob
    ks = torch.randint(0, 8, (B,), generator=gen, device=dev)
    for k in ks.unique().tolist():
        i = (ks == k).nonzero().flatten()
        rho[i] = dihedral(rho[i], k)
        m[i] = dihedral(m[i], k)
        if lp is not None:
            lp[i] = dihedral(lp[i], k)
    if not on:
        return rho, m, lp, rho

    def pick(p, extra=None):
        sel = torch.rand(B, generator=gen, device=dev) < p
        if extra is not None:
            sel &= extra
        return sel.nonzero().flatten()
    coarse_ok = torch.as_tensor(gsd <= 3.0, device=dev) if gsd is not None else None
    i = pick(pr["zoom"], coarse_ok)
    if len(i):
        z = 2.5 / (2.5 + (pr["gsd_max"] - 2.5) * torch.rand(len(i), generator=gen, device=dev))
        x2, m2, lp2 = zoom_shrink(rho[i], m[i], lp[i] if lp is not None else None, z, ctx.nodata)
        rho[i], m[i] = x2, m2
        if lp is not None:
            lp[i] = lp2
    clean = rho.clone()
    valid = (rho != 0).any(1, keepdim=True)
    i = pick(pr["shift"])
    if len(i):
        d = (torch.rand(len(i), 7, 2, generator=gen, device=dev) * 2 - 1) * pr["shift_px"]
        d[:, RED] = 0.0
        rho[i] = shift_bands(rho[i], d)
    i = pick(pr["rebin"])
    if len(i):
        rho[i] = rebin_re(rho[i])
    i = pick(pr["gain"])
    if len(i):
        rho[i] = rho[i] * (1 + (torch.rand(len(i), 7, 1, 1, generator=gen, device=dev) * 2 - 1) * pr["gain_range"])
    i = pick(pr["noise"])
    if len(i):
        k = torch.rand(len(i), 1, 1, 1, generator=gen, device=dev) * pr["noise_max"]
        rho[i] = rho[i] + k * ctx.sigma_t * torch.randn(rho[i].shape, generator=gen, device=dev)
    rho = torch.where(valid, rho.clamp(min=1e-4), torch.zeros_like(rho))
    return rho, m, lp, clean


def perturb(rho, m, v, gen, ctx, dirs=None):
    """One variant of the labelled stress test (deterministic for a given generator)."""
    import torch
    x = rho.clone()
    if v.get("zoom"):
        x, m, _ = zoom_shrink(x, m, None, torch.full((len(x),), float(v["zoom"]), device=x.device), ctx.nodata)
    valid = (x != 0).any(1, keepdim=True)
    if v.get("rebin"):
        x = rebin_re(x)
    if v.get("shift"):
        x = shift_bands(x, dirs.expand(len(x), -1, -1))
    if v.get("gain"):
        x = x * float(v["gain"])
    if v.get("nir"):
        x[:, NIR] = x[:, NIR] * float(v["nir"])
    if v.get("gains_random"):
        x = x * (1 + (torch.rand(1, 7, 1, 1, generator=gen, device=x.device) * 2 - 1) * float(v["gains_random"]))
    if v.get("noise"):
        x = x + float(v["noise"]) * ctx.sigma_t * torch.randn(x.shape, generator=gen, device=x.device)
    x = torch.where(valid, x.clamp(min=1e-4), torch.zeros_like(x))
    return x, m


def labelled_stress(ctx, nets, set_name, max_windows=None):
    """Fresh-burn and burn IoU of every network against the labels, on the 2.5 m windows of a set, for every variant
    of STRESS (FP16). Returns rows."""
    import torch
    s = ctx.set(set_name)
    w = s.get("windows")
    idx = np.arange(len(s["refl"]))
    if isinstance(w, pd.DataFrame) and "gsd" in w:
        g = pd.to_numeric(w["gsd"], errors="coerce").to_numpy()
        idx = np.where(np.isclose(g, 2.5))[0]
    if max_windows:
        idx = idx[:max_windows]
    if not len(idx):
        return []
    refl = np.asarray(s["refl"][idx]).astype(np.float32)
    mask = np.asarray(s["mask"][idx]).astype(np.int64)
    burn = torch.tensor(ctx.burn, device=ctx.dev)
    rows = []
    for vi, (vname, v) in enumerate(STRESS):
        gen = torch.Generator(device=ctx.dev)
        gen.manual_seed(12345 + vi)
        dirs = None
        if v.get("shift"):
            ang = torch.rand(7, generator=gen, device=ctx.dev) * 2 * math.pi
            dirs = torch.stack([torch.sin(ang), torch.cos(ang)], -1) * float(v["shift"])
            dirs[RED] = 0.0
            dirs = dirs[None]
        acc = {n: np.zeros(4) for n in nets}
        for b0 in range(0, len(idx), 32):
            rho = torch.from_numpy(refl[b0:b0 + 32]).to(ctx.dev).float() / ctx.scale
            m = torch.from_numpy(mask[b0:b0 + 32]).to(ctx.dev)
            x_, m_ = perturb(rho, m, v, gen, ctx, dirs)
            x = ctx.inp(x_ * ctx.scale, m_)
            valid = m_ != ctx.nodata
            gf, gb = (m_ == ctx.target) & valid, torch.isin(m_, burn) & valid
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for n, net in nets.items():
                    pred = net(x).argmax(1)
                    pf, pb = (pred == ctx.target) & valid, torch.isin(pred, burn) & valid
                    acc[n] += [float((pf & gf).sum()), float((pf | gf).sum()), float((pb & gb).sum()),
                               float((pb | gb).sum())]
        for n, a_ in acc.items():
            rows.append(dict(set=set_name, variant=vname, model=n, windows=len(idx),
                             fresh_iou=a_[0] / a_[1] if a_[1] else np.nan, burn_iou=a_[2] / a_[3] if a_[3] else np.nan))
    return rows


# ==== training =========================================================================================================
class Batches:
    """Random batches of the training pool (uniform over its windows, as drawn in 06a), read by a thread."""

    def __init__(self, ctx, steps, rng):
        self.ctx, self.steps, self.rng = ctx, steps, rng
        self.q = queue_mod.Queue(maxsize=6)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        s, c = self.ctx.train, self.ctx
        n = len(s["refl"])
        try:
            for _ in range(self.steps):
                idx = np.sort(self.rng.choice(n, c.st["batch"], replace=False))
                refl = np.ascontiguousarray(s["refl"][idx]).astype(np.float32)
                mask = np.ascontiguousarray(s["mask"][idx]).astype(np.int64)
                lp = c.teacher_logp(s["teacher"][idx]) if c.deq is not None else None
                self.q.put((idx, refl, mask, lp))
            self.q.put(None)
        except Exception as e:
            self.q.put(e)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item


def loss_fn(ctx, logits, m, lp):
    """Cross-entropy with class weights on the labelled pixels, distillation (KL to the teachers) and, if [Train]
    dice_weight is set, soft Dice of the target class."""
    import torch
    import torch.nn.functional as F
    valid = m != ctx.nodata
    tgt = torch.where(valid, m, torch.zeros_like(m)).clamp(max=ctx.ncls - 1)
    ce = F.cross_entropy(logits, tgt, weight=ctx.cw, reduction="none")
    wsum = (ctx.cw[tgt] * valid).sum().clamp(min=1.0)
    ce = (ce * valid).sum() / wsum
    total, parts = ce, {"ce": float(ce.detach())}
    if lp is not None and ctx.st["kd"] > 0:
        T = ctx.st["T"]
        ls = F.log_softmax(logits / T, 1)
        lt = F.log_softmax(lp / T, 1) if T != 1 else lp
        kl = (lt.exp() * (lt - ls)).sum(1)
        kd = (kl * valid).sum() / valid.sum().clamp(min=1) * T * T
        total = total + ctx.st["kd"] * kd
        parts["kd"] = float(kd.detach())
    if ctx.st["dice"] > 0:
        p = logits.softmax(1)[:, ctx.target] * valid
        g = ((m == ctx.target) & valid).float()
        dice = 1 - (2 * (p * g).sum() + 1) / (p.sum() + g.sum() + 1)
        total = total + ctx.st["dice"] * dice
        parts["dice"] = float(dice.detach())
    return total, parts


def finetune(ctx, net, aug_on, seed, steps, tag):
    """steps batches from the trained weights; weights averaged over the last quarter (as the PyNAS trainer averages
    over its last phase); FP16 mixed precision; BatchNorm, if any, kept frozen."""
    import torch
    dev = ctx.dev
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1000 + seed)
    rng = np.random.default_rng(seed)
    params = [p for p in net.parameters() if p.is_floating_point()]
    for p in params:
        p.requires_grad_(True)
    net.train()
    for mod in net.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
    opt = torch.optim.AdamW(params, lr=ctx.st["lr"], weight_decay=1e-4)
    warm = max(1, min(200, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    avg, n_avg, avg_from, skipped, hist = None, 0, int(0.75 * steps), 0, []
    t0 = time.time()
    for i, (idx, refl, mask, lpn) in enumerate(Batches(ctx, steps, rng)):
        rho = torch.from_numpy(refl).to(dev, non_blocking=True).float() / ctx.scale
        m = torch.from_numpy(mask).to(dev)
        lp = torch.from_numpy(lpn).to(dev) if lpn is not None else None
        rho, m, lp, clean = augment_batch(rho, m, lp, ctx.gsd[idx] if ctx.gsd is not None else None, gen, ctx, aug_on)
        if lp is None and ctx.tnet is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                lp = ctx.tnet(ctx.inp(clean * ctx.scale, m)).float()
        x = ctx.inp(rho * ctx.scale, m)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(x)
        loss, parts = loss_fn(ctx, logits.float(), m, lp)
        if not torch.isfinite(loss):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i >= avg_from:
            sd = {k: v.detach().float().clone() for k, v in net.state_dict().items() if v.is_floating_point()}
            if avg is None:
                avg, n_avg = sd, 1
            else:
                n_avg += 1
                for k in avg:
                    avg[k] += (sd[k] - avg[k]) / n_avg
        if i == 0 or (i + 1) % 250 == 0:
            el = time.time() - t0
            hist.append(dict(step=i + 1, loss=float(loss.detach()), lr=sched.get_last_lr()[0], seconds=el, **parts))
            if i == 0 or (i + 1) % 1000 == 0:
                log(f"  {tag}: step {i + 1}/{steps}, loss {float(loss.detach()):.4f} "
                    + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                    + f", {el / (i + 1) * 1000:.0f} ms/step, {el / (i + 1) * (steps - i - 1) / 60:.0f} min to go")
    if avg is not None:
        cur = net.state_dict()
        net.load_state_dict({**cur, **{k: v.to(cur[k].dtype) for k, v in avg.items()}})
    if skipped:
        log(f"  {tag}: {skipped} steps with a non-finite loss skipped")
    net.eval()
    return net, hist


def pynas_scores(ctx, net, sets):
    """The PyNAS scores (metrics.evaluate + summary, FP16), as in test_scores.csv."""
    row = {}
    for n in sets:
        e = ctx.M.evaluate(copy.deepcopy(net), ctx.set(n), ctx.spec, ctx.dev, "fp16")
        row.update(ctx.M.summary(e, ctx.spec, prefix=f"{n}_"))
    return row


def cfg_get(cfg, section, key, default):
    try:
        return str(cfg.get(section, key)).strip()
    except Exception:
        return default


def fitness_key(ctx, n):
    t = ctx.spec.target_name
    f = cfg_get(ctx.cfg, "Search", "fitness", "scene_mean")
    return f"{n}_labels_{t}_iou" + ("_scene_mean" if f == "scene_mean" else "")


def val_score(ctx, row):
    from pynas import config as C
    vals = [row.get(fitness_key(ctx, n), np.nan) for n in C.get_list(ctx.cfg, "Data", "val")]
    return float(np.nanmean(vals)) if len(vals) else np.nan


# ==== stage: preflight =================================================================================================
def stage_preflight(a, out, sigma):
    rep = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), ok=False)
    try:
        import torch
        rep["torch"] = torch.__version__
        ctx = Ctx(a, sigma)
        P = ctx.P
        rep.update(pynas=P.version, device=str(ctx.dev), gpu=torch.cuda.get_device_name(ctx.dev),
                   train_options=P.options("Train"), data_options=P.options("Data"),
                   fitness=cfg_get(P.cfg, "Search", "fitness", "?"), val_sets=list(ctx.spec.val),
                   test_sets=list(ctx.spec.test), scale=ctx.scale, nodata=ctx.nodata, target=ctx.target,
                   burn_classes=ctx.burn, settings=ctx.st, augmentation=ctx.prob,
                   sigma=dict(zip(NAMES, map(float, ctx.sigma))))
        rep["chosen"] = dict(label=ctx.choice["label"], spec=ctx.choice["spec"], flown_seed=ctx.choice.get("seed"),
                             ir_mb=ctx.choice.get("ir_mb"), runs={s: str(d) for s, d in ctx.seed_runs})
        log(f"PyNAS {P.version}, {rep['gpu']} ({ctx.dev}); flown: {ctx.choice['label']} "
            f"({ctx.choice['spec']}), seeds {[s for s, _ in ctx.seed_runs]}")
        log(f"[Train] {P.options('Train')}")
        log(f"fine-tuning: {ctx.st}; augmentation: {ctx.prob}")
        s = ctx.train
        w = s.get("windows")
        rep["train"] = dict(windows=int(len(s["refl"])), keys=sorted(s.keys()), refl_dtype=str(np.asarray(s["refl"][:1]).dtype),
                            refl_shape=list(np.asarray(s["refl"][:1]).shape), teacher=ctx.deq_source,
                            teacher_mode=ctx.tmode, class_freq=ctx.class_freq.round(4).tolist(),
                            class_weights=[round(float(v), 3) for v in ctx.cw])
        if ctx.gsd is not None:
            g = ctx.gsd
            rep["train"]["gsd"] = dict(min=float(np.nanmin(g)), max=float(np.nanmax(g)),
                                       share_2p5_to_2p9=float(np.mean((g >= 2.5) & (g <= 2.9))),
                                       share_at_2p5=float(np.mean(np.isclose(g, 2.5))))
        if isinstance(w, pd.DataFrame) and "source" in w:
            rep["train"]["sources"] = w.source.value_counts().to_dict()
        smp = np.asarray(s["refl"][:16]).astype(np.float32) / ctx.scale
        rep["train"]["median_reflectance"] = [round(float(np.median(smp[:, k][smp[:, k] > 0])), 4) if (smp[:, k] > 0).any()
                                              else None for k in range(smp.shape[1])]
        log(f"pool: {rep['train']}")
        rep["input_check"] = dict(largest_difference=ctx.input_difference, cast=str(ctx.inp.cast),
                                  on_cpu=ctx.inp.cpu)
        # one augmented step on a copy of the flown seed
        seed, rd = ctx.seed_runs[0]
        net = ctx.load(rd)
        rep["params_trainable"] = int(sum(p.numel() for p in net.parameters() if p.is_floating_point()))
        st, ctx.st = ctx.st, dict(ctx.st, batch=4)
        t0 = time.time()
        net, hist = finetune(ctx, net, True, 0, 3, "preflight")
        ctx.st = st
        rep["three_steps_s"] = round(time.time() - t0, 2)
        rep["loss"] = hist[0] if hist else None
        assert hist and math.isfinite(hist[0]["loss"]), "non-finite loss"
        # labelled stress on a few validation windows
        heo_val = [n for n in ctx.spec.val if str(n).startswith("heo")] or list(ctx.spec.val)[:1]
        rows = labelled_stress(ctx, {"preflight": net}, heo_val[0], max_windows=8)
        rep["stress_check"] = rows[:2]
        assert rows, f"no 2.5 m windows in {heo_val[0]}"
        try:
            from pynas.hardware import myriad
            rep["myriad"] = myriad.status(ctx.cfg)
        except Exception as e:
            rep["myriad"] = f"not available ({e})"
        try:
            import openvino
            rep["openvino"] = openvino.__version__
        except Exception:
            rep["openvino"] = None
        rep["ok"] = True
        log("preflight OK: the training stage can run")
    except Exception as e:
        rep["error"] = repr(e)
        rep["traceback"] = traceback.format_exc()
        print(rep["traceback"], flush=True)
        log(f"preflight FAILED ({e}): the augment stage will be skipped; send me {out / 'preflight.json'}")
    json.dump(rep, open(out / "preflight.json", "w"), indent=1, default=str)
    return rep["ok"]


# ==== stage: seeds =====================================================================================================
def stage_seeds(a, out):
    base = Path(a.root) / a.pynas_out
    r2 = base / "final_r2"
    choice = read_json(base / "review_finalists" / "choice.json") or {}
    pick = read_json(r2 / "finalists.json") or {}
    frames = []
    for f, src in ((r2 / "finalists" / "test_scores.csv", "finalist stage"), (r2 / "test_scores.csv", "final stage")):
        if f.exists():
            frames.append(pd.read_csv(f).assign(source=src))
            log(f"read {f}")
        else:
            log(f"missing {f}")
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    d["label"] = d.label.astype(str)
    teacher = d.label.str.startswith("teacher")
    d = d[((d.precision == "fp16") & ~teacher) | ((d.precision == "fp32") & teacher)]
    d = d.drop_duplicates(subset=["label", "seed", "run", "precision"])
    if pick.get("label") in set(d.label):      # the round-2 "winner" runs are the rule pick's finalist runs, reused
        d = d[d.label != "winner"]
    ft = pd.DataFrame(pick.get("table", []))
    ft = ft.set_index("label") if "label" in ft else pd.DataFrame()
    flown, ruled = choice.get("label"), pick.get("label")

    def nice(L):
        if L == flown:
            return f"PyNAS {short(L)} (flown)"
        if L == ruled:
            return f"PyNAS {short(L)} (rule pick of round 2)"
        if L.startswith("finalist"):
            return f"PyNAS {short(L)}"
        if L == "winner":
            return f"PyNAS {short(ruled)} (rule pick of round 2)" if ruled else "PyNAS round-2 winner"
        if L.startswith("winner, "):
            what = {"no_kd": "without distillation", "fp32": "trained in FP32"}.get(L.split(", ", 1)[1], L)
            return f"PyNAS {short(ruled)}, {what}"
        return NICE.get(L, L)

    def sizes(L):
        key = ruled if (L == "winner" or L.startswith("winner,")) else L
        if key in ft.index:
            r = ft.loc[key]
            return float(r.params) / 1e6, float(r.ir_mb), float(r.latency_ms)
        if L in SIZES_NB09:
            return SIZES_NB09[L]
        return np.nan, np.nan, np.nan

    keys = [c for c in d.columns if "_labels_" in c and (c.endswith("_iou") or c.endswith("_iou_scene_mean")
                                                        or c.endswith("_iou_worst_gsd"))
            and ("_fresh_" in c or "_burn_" in c or f"_{getattr(a, 'target', 'fresh')}_" in c)]
    rows = []
    for L, g in d.groupby("label", sort=False):
        p, mb, lat = sizes(L)
        r = dict(model=nice(L), label=L, seeds=int(len(g)), params_M=p, ir_mb=mb,
                 fits_5mb=(bool(mb <= LIMIT_MB) if np.isfinite(mb) else None), latency_ms=lat)
        for c in keys:
            v = pd.to_numeric(g[c], errors="coerce").dropna()
            r[f"{c}|mean"], r[f"{c}|sd"] = float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else np.nan
            r[f"{c}|min"], r[f"{c}|max"] = (float(v.min()), float(v.max())) if len(v) else (np.nan, np.nan)
        rows.append(r)
    T = pd.DataFrame(rows)
    rank = lambda m: (0 if "(flown)" in m else 1 if "rule pick" in m else 2 if m.startswith("U-Net") else
                      3 if ", " in m and m.startswith("PyNAS") else 4 if m.startswith("PyNAS") else 5)
    T = T.iloc[sorted(range(len(T)), key=lambda i: (rank(T.model.iloc[i]), T.model.iloc[i]))].reset_index(drop=True)
    T.to_csv(out / "seed_spread.csv", index=False)
    d[["label", "seed", "run", "precision", "source"] + keys].to_csv(out / "seed_scores.csv", index=False)

    def cell(r, c):
        m, s, lo, hi = (r.get(f"{c}|{k}", np.nan) for k in ("mean", "sd", "min", "max"))
        if not np.isfinite(m):
            return ""
        return f"{m:.3f} ± {s:.3f} ({lo:.3f}-{hi:.3f})" if np.isfinite(s) else f"{m:.3f}"
    show = [(c, lab) for c, lab in (("heo_test_labels_fresh_iou", "HEO fresh IoU"),
                                    ("heo_test_labels_fresh_iou_scene_mean", "HEO fresh IoU, scene mean"),
                                    ("heo_test_labels_burn_iou", "HEO burn IoU"),
                                    ("heo_test_labels_fresh_iou_worst_gsd", "HEO fresh IoU, worst resolution"),
                                    ("phisat2_test_labels_fresh_iou", "PhiSat-2 (sim.) fresh IoU"),
                                    ("s2_test_labels_fresh_iou", "Sentinel-2 fresh IoU")) if f"{c}|mean" in T]
    md = ["| network | seeds | parameters (M) | IR (MB) | within 5 MB | latency (ms/tile) | "
          + " | ".join(lab for _, lab in show) + " |",
          "|" + "---|" * (6 + len(show))]
    for _, r in T.iterrows():
        f = lambda v, k=2: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{k}f}"
        md.append(f"| {r.model} | {r.seeds} | {f(r.params_M, 3)} | {f(r.ir_mb)} | "
                  f"{'' if r.fits_5mb is None else ('yes' if r.fits_5mb else 'no')} | {f(r.latency_ms, 1)} | "
                  + " | ".join(cell(r, c) for c, _ in show) + " |")
    md += ["", "mean ± standard deviation over the seeds (lowest-highest); test split, FP16 (teacher FP32). "
           "Sizes: finalists.json (finalists) and notebook 09 (hand-designed U-Nets). Limit: " + LIMITS]
    (out / "seed_spread.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    # per-scene paired comparison of the flown network (notebook 12, one seed per network: the best on validation)
    f = base / "review_finalists" / "scene_metrics.csv"
    if f.exists() and choice.get("model"):
        S = pd.read_csv(f)
        need = {"scene", "gsd", "model", "iou"}
        if need <= set(S.columns):
            if "labelled_px" in S:
                S = S[S.labelled_px >= 500]
            role = "test" if "role" in S and (S.role == "test").any() else "val"
            S = S[S.role == role] if "role" in S else S
            keycols = [c for c in ("set", "scene", "gsd") if c in S]
            piv = S.pivot_table(index=keycols, columns="model", values="iou")
            ref = next((c for c in piv.columns if str(c).split(" (")[0] == choice["model"]), None)
            out_rows = []
            if ref is not None:
                try:
                    from scipy.stats import wilcoxon
                except Exception:
                    wilcoxon = None
                for c in piv.columns:
                    if c == ref:
                        continue
                    dd = (piv[ref] - piv[c]).dropna()
                    p = np.nan
                    if wilcoxon is not None and len(dd) >= 5 and (dd != 0).any():
                        try:
                            p = float(wilcoxon(dd).pvalue)
                        except Exception:
                            pass
                    out_rows.append(dict(other=str(c).replace(" (chosen)", " (rule pick)"), scenes=len(dd), flown_mean=float(piv.loc[dd.index, ref].mean()),
                                         other_mean=float(piv.loc[dd.index, c].mean()), mean_difference=float(dd.mean()),
                                         flown_better=int((dd > 0).sum()), other_better=int((dd < 0).sum()),
                                         wilcoxon_p=p))
                P_ = pd.DataFrame(out_rows)
                P_.to_csv(out / "scene_paired.csv", index=False)
                log(f"per-scene fresh-burn IoU, {role} scenes (>= 500 labelled px), {choice['model']} against the others:\n"
                    + P_.round(3).to_string(index=False))
    return T


# ==== stage: noise =====================================================================================================
def reduce_mask(mask, f, shape):
    """The mask on a grid f times coarser: a coarse pixel is in it when all its fine pixels are."""
    h, w = shape
    mm = np.zeros((f * h, f * w), bool)
    hh, ww = min(f * h, mask.shape[0]), min(f * w, mask.shape[1])
    mm[:hh, :ww] = mask[:hh, :ww]
    if f == 1:
        return mm
    m = np.ones((h, w), bool)
    for i in range(f):
        for j in range(f):
            m &= mm[i::f, j::f]
    return m


def block_noise(x, m, B, step):
    """Noise of every B x B block entirely inside m: standard deviation of the differences between neighbours / sqrt 2
    (along rows and columns, outliers beyond 4 robust sigma left out, at least one quantisation step), and the mean."""
    H, W = x.shape
    Hb, Wb = H // B, W // B
    if not Hb or not Wb:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    M = m[:Hb * B, :Wb * B].reshape(Hb, B, Wb, B).all(axis=(1, 3))
    if not M.any():
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    X = x[:Hb * B, :Wb * B].reshape(Hb, B, Wb, B).transpose(0, 2, 1, 3)[M].astype(np.float32)

    def rsd(dd):
        med = np.median(dd, 1, keepdims=True)
        mad = 1.4826 * np.median(np.abs(dd - med), 1, keepdims=True)
        keep = np.abs(dd - med) <= 4.0 * np.maximum(mad, step)
        return np.sqrt(np.sum(np.where(keep, (dd - med) ** 2, 0.0), 1) / np.maximum(keep.sum(1) - 1, 1))
    sc = rsd((X[:, :, 1:] - X[:, :, :-1]).reshape(len(X), -1))
    sr = rsd((X[:, 1:, :] - X[:, :-1, :]).reshape(len(X), -1))
    return (0.5 * (sc + sr) / math.sqrt(2)).astype(np.float32), X.reshape(len(X), -1).mean(1)


def sea_mask(classes, green, nir, erode, min_px=200_000):
    """Open sea: mapped as water or shadow, NDWI > 0.1, NIR < 0.12 (no sun glint); if that is too little, NDWI > 0.3
    and NIR < 0.08 without the network; eroded (away from the coast and boats). Returns (mask, diagnostics)."""
    from scipy import ndimage
    valid = (green > 0) & (nir > 0)
    ndwi = np.zeros(green.shape, np.float32)
    np.divide(green - nir, green + nir, out=ndwi, where=valid)
    cls = np.isin(classes, (4, 5)) & valid
    d = dict(valid_px=int(valid.sum()), water_or_shadow_px=int(cls.sum()), water_px=int((np.asarray(classes) == 5).sum()),
             ndwi_gt_0p2_px=int(((ndwi > 0.2) & valid).sum()), nir_lt_0p08_px=int(((nir < 0.08) & valid).sum()),
             nir_median_of_water=float(np.median(nir[cls])) if cls.any() else np.nan)
    m = cls & (ndwi > 0.1) & (nir < 0.12)
    src = "network water/shadow, NDWI > 0.1, NIR < 0.12"
    if m.sum() < min_px:
        m2 = valid & (ndwi > 0.3) & (nir < 0.08)
        if m2.sum() > m.sum():
            m, src = m2, "NDWI > 0.3 and NIR < 0.08 (without the network)"
    d["mask_px_before_erosion"] = int(m.sum())
    if m.any() and erode:
        m = ndimage.binary_erosion(m, iterations=erode)
    d.update(mask_source=src, mask_px=int(m.sum()))
    return m, d


def band_noise(T, bands, to_refl, mask, block=64, min_blocks=10):
    """Per band on its own grid (the red edge at half resolution where stored so): median over the sea blocks; if there
    are too few, the 10th percentile of the darker blocks of the whole image (an upper bound, labelled)."""
    import rasterio
    out = {}
    for k, b in enumerate(T.BANDS):
        with rasterio.open(bands[b]) as ds:
            dn = ds.read(1)
        h, w = dn.shape
        f = max(1, int(round(mask.shape[1] / w)))
        m = reduce_mask(mask, f, (h, w))
        rho = to_refl(b, dn)
        valid = dn > 0
        step = float(abs(to_refl(b, np.array([2], np.float32))[0] - to_refl(b, np.array([1], np.float32))[0]))
        B = max(8, block // f)
        s, lev = block_noise(rho, m & valid, B, step)
        if len(s) >= min_blocks:
            r = dict(sigma=float(np.median(s)), sigma_p25=float(np.percentile(s, 25)),
                     sigma_p75=float(np.percentile(s, 75)), signal=float(np.median(lev)), blocks=int(len(s)),
                     method="sea, median of the blocks")
        else:
            s2, l2 = block_noise(rho, valid, B, step)
            keep = l2 < 0.3
            s2, l2 = s2[keep], l2[keep]
            if len(s2) >= 50:
                p10 = float(np.percentile(s2, 10))
                r = dict(sigma=p10, sigma_p25=float(np.percentile(s2, 5)), sigma_p75=float(np.percentile(s2, 25)),
                         signal=float(np.median(l2[s2 <= p10])), blocks=int(len(s2)),
                         method="no sea: 10th percentile of the image's blocks (upper bound)")
            else:
                r = dict(sigma=np.nan, sigma_p25=np.nan, sigma_p75=np.nan, signal=np.nan, blocks=int(len(s)),
                         method="not measured")
        sea_px = m & valid
        r.update(snr=r["signal"] / r["sigma"] if r["sigma"] else np.nan, grid=f"{h}x{w}", block_px=B,
                 quantisation_step=step, sea_blocks=int(len(s)),
                 share_at_lowest_value=float((dn[sea_px] <= 1).mean()) if sea_px.any() else np.nan)
        out[NAMES[k]] = r
    return out


def stage_noise(a, out):
    import l1b_l1c_test as T
    od = out / "noise"
    od.mkdir(parents=True, exist_ok=True)
    net = T.load_network(a.root, None, a.settings)
    pairs = T.pairs(a.folder, a.only)
    log(f"{len(pairs)} acquisitions with L1B and L1C in {a.folder}: {', '.join(pairs)}")
    rows, diag = [], []
    for key, z in pairs.items():
        log(f"==== noise: {key}")
        try:
            with tempfile.TemporaryDirectory(dir=od) as tmp:
                bc, xc = T.unpack(z["1C"], Path(tmp, "1C"))
                bb, xb = T.unpack(z["1B"], Path(tmp, "1B"))
                mc, mb = T.metadata(xc), T.metadata(xb)
                esun, q = mc["esun"], float(mc.get("quantification", 4094.0))
                dn, _, _ = T.l1c_stack(bc)
                cls = net.classify(T.Lazy(dn, 1.0 / q))
                mask_c, dc = sea_mask(cls, dn[GREEN].astype(np.float32) / q, dn[NIR].astype(np.float32) / q, a.erode)
                del dn, cls
                refl_b, info = T.l1b_reflectance(bb, mb, esun)
                cls = net.classify(T.Lazy(refl_b, 1.0))
                mask_b, db = sea_mask(cls, refl_b[GREEN], refl_b[NIR], a.erode)
                del refl_b, cls
                u = info["u"]

                def conv_b(b, d_, u=u, mb=mb, esun=esun):
                    k = np.pi * u / esun[b]
                    return (np.float32(k * mb["gain"][b]) * (np.asarray(d_, np.float32) - 1.0)
                            + np.float32(k * mb["offset"][b]))

                def conv_c(b, d_, q=q):
                    return np.asarray(d_, np.float32) / np.float32(q)
                for level, mask, bands, f, d in (("L1B", mask_b, bb, conv_b, db), ("L1C", mask_c, bc, conv_c, dc)):
                    res = band_noise(T, bands, f, mask, a.block)
                    for band, r in res.items():
                        rows.append(dict(scene=key, level=level, band=band, **r))
                    diag.append(dict(scene=key, level=level, **d,
                                     sea_blocks_per_band=",".join(str(r["sea_blocks"]) for r in res.values()),
                                     method=next(iter(res.values()))["method"]))
                    log(f"  {level}: valid {d['valid_px']:,} px; water/shadow {d['water_or_shadow_px']:,} "
                        f"(NIR median {d['nir_median_of_water']:.3f}); NDWI > 0.2 {d['ndwi_gt_0p2_px']:,}; "
                        f"NIR < 0.08 {d['nir_lt_0p08_px']:,}; sea mask ({d['mask_source']}) {d['mask_px']:,} px after "
                        f"erosion; sea blocks per band {diag[-1]['sea_blocks_per_band']}")
                    log("    noise (reflectance): " + ", ".join(f"{b} {r['sigma']:.5f}" for b, r in res.items())
                        + f"  [{diag[-1]['method']}]")
        except Exception as e:
            traceback.print_exc()
            diag.append(dict(scene=key, level="both", error=repr(e)))
            log(f"  {key}: noise not measured ({e})")
        pd.DataFrame(diag).to_csv(out / "noise_diagnostics.csv", index=False)
        if rows:
            pd.DataFrame(rows).to_csv(out / "noise.csv", index=False)
    if not rows:
        log("no noise measured: see noise_diagnostics.csv")
        return None
    d = pd.DataFrame(rows)
    b = d[d.level == "L1B"]
    sea = b[b.method.str.startswith("sea")]
    use = sea if sea.band.nunique() == 7 else b
    sig = use.groupby("band").sigma.median().reindex(NAMES)
    if sig.isna().any():
        sig = sig.fillna(b.groupby("band").sigma.median().reindex(NAMES))
    if sig.isna().any():
        log("L1B noise missing for some bands")
        return None
    # a band whose sea is flat (values at the floor of the product, or no noise left) would get no noise in the
    # stress test and the augmentation: it takes the larger noise of its neighbouring bands, and this is said
    replaced = {}
    v = sig.to_numpy(float).copy()
    for k in np.where(v < 1e-4)[0]:
        nb = [v[j] for j in (k - 1, k + 1) if 0 <= j < len(v) and v[j] >= 1e-4]
        if nb:
            replaced[NAMES[k]] = dict(measured=float(v[k]), used=float(max(nb)))
            v[k] = max(nb)
    if replaced:
        log(f"flat sea in {list(replaced)} (values at the floor?): the neighbouring bands' noise used: {replaced}")
    sig = pd.Series(v, index=NAMES)
    rec = dict(sigma=dict(zip(NAMES, map(float, sig))), method=("sea" if use is sea else "mixed (some acquisitions "
               "without sea: upper bound)"), acquisitions=sorted(use.scene.unique().tolist()), replaced=replaced,
               note="L1B, reflectance, median over the acquisitions of the median over 160 m blocks of open sea")
    json.dump(rec, open(out / "noise_sigma_l1b.json", "w"), indent=1)
    t = d.pivot_table(index="band", columns="level", values=["sigma", "signal", "snr"], aggfunc="median").reindex(NAMES)
    log("noise over open sea, median of the acquisitions (reflectance):\n" + t.round(5).to_string())
    return sig.to_numpy(np.float32)


def load_sigma(a, out):
    for p in ([Path(a.sigma)] if a.sigma else []) + [out / "noise_sigma_l1b.json",
                                                      Path(a.root) / "results/paper_prep/stress_noise_sigma.json"]:
        r = read_json(p)
        if r:
            s = r.get("sigma", r)
            try:
                v = np.asarray([float(s[n]) for n in NAMES], np.float32)
                if np.all(np.isfinite(v)) and np.all(v > 0):
                    return v, str(p)
            except Exception:
                pass
    return None, None


# ==== stage: augment ===================================================================================================
def stage_augment(a, out, sigma, sigma_src):
    import torch
    od = out / "augment"
    (od / "runs").mkdir(parents=True, exist_ok=True)
    if sigma is None:
        log(f"no measured noise: augmentation and stress with {DEFAULT_SIGMA} reflectance in every band")
    ctx = Ctx(a, sigma)
    json.dump(dict(rule=RULE, settings=ctx.st, augmentation=ctx.prob, sigma=dict(zip(NAMES, map(float, ctx.sigma))),
                   sigma_source=sigma_src or f"default {DEFAULT_SIGMA}", steps=a.steps, teacher=ctx.deq_source,
                   chosen=ctx.choice, class_weights=[float(v) for v in ctx.cw]),
              open(od / "settings.json", "w"), indent=1, default=str)
    nets = {}
    for seed, rd in ctx.seed_runs:
        nets[f"flown architecture as trained, seed {seed}"] = ("original", seed, ctx.load(rd))
    for cond in ("control", "augmented"):
        for seed, rd in ctx.seed_runs:
            d = od / "runs" / f"{cond}_seed{seed}"
            net = ctx.load(rd)
            if (d / "model.pt").exists() and not a.force:
                net.load_state_dict(torch.load(d / "model.pt", map_location=ctx.dev))
                log(f"{cond}, seed {seed}: done before, read back")
            else:
                log(f"==== fine-tuning {cond}, seed {seed}: {a.steps} batches of {ctx.st['batch']}")
                net, hist = finetune(ctx, net, cond == "augmented", seed, a.steps, f"{cond} s{seed}")
                d.mkdir(parents=True, exist_ok=True)
                torch.save(net.state_dict(), d / "model.pt")
                pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
            nets[f"{cond}, seed {seed}"] = (cond, seed, net.eval())
    # validation
    f_val = od / "val_scores.csv"
    if f_val.exists() and not a.force:
        V = pd.read_csv(f_val)
    else:
        rows = []
        for n, (cond, seed, net) in nets.items():
            log(f"validation: {n}")
            r = pynas_scores(ctx, net, ctx.spec.val)
            rows.append(dict(model=n, condition=cond, seed=seed, val_score=val_score(ctx, r), **r))
        V = pd.DataFrame(rows)
        V.to_csv(f_val, index=False)
    heo_val = [n for n in ctx.spec.val if str(n).startswith("heo")] or list(ctx.spec.val)[:1]
    f_sv = od / "stress_val.csv"
    if f_sv.exists() and not a.force:
        SV = pd.read_csv(f_sv)
    else:
        log("labelled stress test on the validation windows")
        SV = pd.DataFrame([r for n in heo_val for r in labelled_stress(ctx, {k: v[2] for k, v in nets.items()}, n)])
        SV.to_csv(f_sv, index=False)
    # decision
    cond_of = {k: v[0] for k, v in nets.items()}
    SV["condition"] = SV.model.map(cond_of)
    st_model = SV[SV.variant != "clean"].groupby("model").fresh_iou.mean()
    V["stress_score"] = V.model.map(st_model)
    agg = V.groupby("condition").agg(val_mean=("val_score", "mean"), val_sd=("val_score", "std"),
                                     seeds=("val_score", "size"), stress_mean=("stress_score", "mean"))
    agg["val_se"] = agg.val_sd / np.sqrt(agg.seeds)
    o, g = agg.loc["original"], agg.loc["augmented"]
    accept = bool(g.val_mean >= o.val_mean - o.val_se and g.stress_mean > o.stress_mean)
    best = V[V.condition == "augmented"].sort_values("val_score", ascending=False).iloc[0]
    dec = dict(rule=RULE, accepted=accept, exported_seed=int(best.seed), exported_model=best.model,
               conditions=agg.reset_index().to_dict("records"), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(dec, open(od / "decision.json", "w"), indent=1, default=str)
    log("decision: " + ("the augmented network replaces the flown one" if accept else
                        "the flown network stays (the augmented one is reported, not flown)")
        + "\n" + agg.round(4).to_string())
    # test split, once
    lock = od / "test.json"
    if lock.exists() and not a.force_test:
        log(f"test split already read ({lock}): read back")
    else:
        rows = []
        for n, (cond, seed, net) in nets.items():
            log(f"test: {n}")
            rows.append(dict(model=n, condition=cond, seed=seed, **pynas_scores(ctx, net, ctx.spec.test)))
        TS = pd.DataFrame(rows)
        TS.to_csv(od / "test_scores.csv", index=False)
        heo_test = [n for n in ctx.spec.test if str(n).startswith("heo")] or list(ctx.spec.test)[:1]
        ST = pd.DataFrame([r for n in heo_test for r in labelled_stress(ctx, {k: v[2] for k, v in nets.items()}, n)])
        ST["condition"] = ST.model.map(cond_of)
        ST.to_csv(od / "stress_test.csv", index=False)
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), sets=list(ctx.spec.test), models=list(nets),
                       decision_written_before=True), open(lock, "w"), indent=1)
    TS = pd.read_csv(od / "test_scores.csv")
    cols = [c for c in TS.columns if c.endswith("_labels_fresh_iou") or c.endswith("_labels_burn_iou")
            or c.endswith("_labels_fresh_iou_scene_mean")]
    tt = TS.groupby("condition")[cols].agg(["mean", "std"]).round(4)
    tt.to_csv(od / "test_table.csv")
    log("test split, mean and sd over the three seeds:\n" + tt.to_string())
    # freeze: the best augmented seed exported as ArgOS takes it
    export(ctx, nets[best.model][2], best, dec, od, a)
    return dec


def export(ctx, net, best, dec, od, a):
    import torch
    root = Path(a.root)
    dst = root / "models" / "onboard"
    d = dst / AUG_NAME
    d.mkdir(parents=True, exist_ok=True)
    rec = dict(name=AUG_NAME, base=ctx.choice["label"], spec=ctx.choice["spec"], seed=int(best.seed),
               val_score=float(best.val_score), accepted_for_flight=dec["accepted"], rule=RULE,
               fine_tuning=dict(steps=a.steps, settings=ctx.st, augmentation=ctx.prob,
                                sigma=dict(zip(NAMES, map(float, ctx.sigma)))),
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    cpu = copy.deepcopy(net).float().cpu().eval()
    shape = tuple(ctx.D.input_shape(ctx.spec))
    try:
        from pynas.hardware import myriad
        ok = myriad.status(ctx.cfg).get("model_optimizer")
    except Exception as e:
        ok, myriad = False, None
        rec["myriad_error"] = repr(e)
    xml = d / f"{AUG_NAME}.xml"
    if ok:
        chk = myriad.export_ir(cpu, str(dst), AUG_NAME, shape, ctx.cfg)
        rec.update({k: chk.get(k) for k in ("ir_mb", "compiled", "mapping", "files", "argos_unlisted", "error")})
        if xml.exists():
            out = []
            for n in ctx.spec.val:
                s = ctx.set(n)
                idx = np.unique(np.linspace(0, len(s["refl"]) - 1, 8).astype(int))
                x = ctx.D.batch_input(torch.from_numpy(np.ascontiguousarray(s["refl"][idx])),
                                      torch.from_numpy(np.ascontiguousarray(s["mask"][idx])), ctx.spec)
                with torch.no_grad():
                    y_pt = cpu(x).numpy()
                y_ir = myriad.run_ir(xml, x.numpy(), ctx.cfg)
                v = np.asarray(s["mask"][idx]) != ctx.nodata
                out.append(dict(set=n, largest_difference=float(np.abs(y_ir - y_pt).max()),
                                same_class=float((y_ir.argmax(1) == y_pt.argmax(1))[v].mean())))
            rec["ir_vs_pytorch"] = out
    else:
        try:
            import openvino as ov
            m = ov.convert_model(cpu, example_input=torch.zeros(shape))
            ov.save_model(m, str(xml), compress_to_fp16=True)
            rec["ir_mb"] = round((xml.stat().st_size + xml.with_suffix(".bin").stat().st_size) / 1e6, 3)
            rec["note"] = ("exported with openvino.convert_model for the CPU (L1B test) only: the MYRIAD environment "
                           "(OpenVINO 2022.3.1) was not found, so this IR is not checked for the Myriad X")
        except Exception as e:
            rec["error"] = f"no IR written ({e})"
    if rec.get("ir_mb") is not None:
        rec["within_5mb"] = bool(float(rec["ir_mb"]) <= LIMIT_MB)
    torch.save(dict(state=cpu.state_dict(), model=ctx.choice["spec"], seed=int(best.seed), base=ctx.choice["label"]),
               d / f"{AUG_NAME}.pt")
    json.dump(rec, open(d / "deploy.json", "w"), indent=1, default=str)
    log(f"exported {d}: IR {rec.get('ir_mb')} MB, compiled {rec.get('compiled')}, "
        f"{'for flight' if dec['accepted'] else 'reported only (the decision keeps the flown network)'}")
    return rec


# ==== stage: l1b =======================================================================================================
def stage_l1b(a, out, sigma):
    import l1b_l1c_test as T
    models = [("flown", T.delivered_model(Path(a.root)))]
    aug = Path(a.root) / "models" / "onboard" / AUG_NAME / f"{AUG_NAME}.xml"
    if aug.exists():
        models.append(("augmented", aug))
    else:
        log(f"no {aug}: the L1B stress test only for the flown network")
    if sigma is None:
        log("no measured noise: the L1B stress test without the variants in multiples of the measured noise")
    for tag, xml in models:
        o = out / f"l1b_{tag}"
        if (o / "stress.csv").exists() and not a.force:
            log(f"{o / 'stress.csv'} exists: kept")
            continue
        log(f"==== L1B test, {tag} network ({xml})")
        net = T.load_network(a.root, str(xml), a.settings)
        T.run(a.folder, o, net, a.root, a.only, do_stress=True, sigma=sigma)
    rows = []
    for tag, _ in models:
        f = out / f"l1b_{tag}" / "stress.csv"
        if f.exists():
            d = pd.read_csv(f)
            g = d.groupby(["group", "variant"], sort=False).agg(i=("burn_inter_px", "sum"), u=("burn_union_px", "sum"),
                                                                 worst=("burn_iou", "min")).reset_index()
            g["pooled_burn_iou"] = g.i / g.u.where(g.u > 0)
            rows.append(g.assign(network=tag)[["network", "group", "variant", "pooled_burn_iou", "worst"]])
    if rows:
        C = pd.concat(rows).pivot_table(index=["group", "variant"], columns="network",
                                        values=["pooled_burn_iou", "worst"], sort=False)
        C.to_csv(out / "l1b_stress_compare.csv")
        log("L1B stress test, burn IoU against the properly converted L1B (pooled / worst acquisition):\n"
            + C.round(3).to_string())


# ==== stage: summary ===================================================================================================
def stage_summary(a, out):
    parts = [f"# Paper preparation, second run ({time.strftime('%Y-%m-%d %H:%M')})", ""]

    def table(title, f, fn=None, note=None):
        if not Path(f).exists():
            parts.extend([f"## {title}", "", f"(not produced: {Path(f).name})", ""])
            return
        try:
            body = fn(f) if fn else pd.read_csv(f).to_string(index=False)
        except Exception as e:
            body = f"(could not read {f}: {e})"
        parts.extend([f"## {title}", "", "```", body, "```", ""] + ([note, ""] if note else []))
    pf = read_json(out / "preflight.json")
    if pf:
        parts += ["## Preflight", "", "OK" if pf.get("ok") else f"FAILED: {pf.get('error')}", ""]
        if pf.get("train"):
            parts += ["```", json.dumps(pf["train"], indent=1, default=str), "```", ""]
    if (out / "seed_spread.md").exists():
        parts += ["## Spread over the three trainings (test split)", "", (out / "seed_spread.md").read_text(), ""]
    table("Per-scene paired comparison of the flown network (notebook 12 scenes)", out / "scene_paired.csv",
          lambda f: pd.read_csv(f).round(3).to_string(index=False))
    table("Noise over open sea (reflectance, median over the acquisitions)", out / "noise.csv",
          lambda f: pd.read_csv(f).pivot_table(index="band", columns="level", values=["sigma", "signal", "snr"],
                                               aggfunc="median").reindex(NAMES).round(5).to_string())
    table("Noise per acquisition", out / "noise.csv",
          lambda f: pd.read_csv(f)[["scene", "level", "band", "sigma", "sigma_p25", "sigma_p75", "signal", "snr",
                                    "blocks", "method"]].round(5).to_string(index=False))
    table("Sea found per acquisition (diagnostics)", out / "noise_diagnostics.csv")
    s = read_json(out / "noise_sigma_l1b.json")
    if s:
        parts += ["Noise used for the augmentation and the stress tests: " + json.dumps(s), ""]
    od = out / "augment"
    st = read_json(od / "settings.json")
    if st:
        parts += ["## Fine-tuning with augmentation", "", "```", json.dumps({k: st[k] for k in st if k != "chosen"},
                                                                           indent=1, default=str), "```", ""]
    table("Validation (FP16)", od / "val_scores.csv",
          lambda f: pd.read_csv(f)[["model", "val_score"] + [c for c in pd.read_csv(f).columns
                                                             if c.endswith("_labels_fresh_iou")]].round(4).to_string(index=False))
    for nm, f in (("validation", od / "stress_val.csv"), ("test", od / "stress_test.csv")):
        table(f"Labelled stress test, {nm} windows at 2.5 m (fresh-burn IoU, mean of the seeds per condition)", f,
              lambda f: pd.read_csv(f).assign(condition=lambda d: d.model.str.split(",").str[0].str.replace(
                  "flown architecture as trained", "original")).pivot_table(
                  index="variant", columns="condition", values="fresh_iou", aggfunc="mean", sort=False)
              .round(3).to_string())
    dec = read_json(od / "decision.json")
    if dec:
        parts += ["## Decision", "", dec["rule"], "", f"accepted: **{dec['accepted']}**; exported seed "
                  f"{dec['exported_seed']}", ""]
    table("Test split (mean and sd over the seeds)", od / "test_table.csv",
          lambda f: open(f).read())
    dep = read_json(Path(a.root) / "models" / "onboard" / AUG_NAME / "deploy.json")
    if dep:
        parts += ["## Export", "", "```", json.dumps({k: dep.get(k) for k in ("name", "seed", "ir_mb", "within_5mb",
                                                                              "compiled", "ir_vs_pytorch", "note",
                                                                              "error", "accepted_for_flight")},
                                                    indent=1, default=str), "```", ""]
    table("L1B stress test with the measured noise, flown against augmented (burn IoU, pooled / worst)",
          out / "l1b_stress_compare.csv", lambda f: open(f).read())
    for tag in ("flown", "augmented"):
        table(f"L1B against L1C, {tag} network", out / f"l1b_{tag}" / "l1b_variants.csv",
              lambda f: pd.read_csv(f).set_index("variant").round(3).T.to_string())
    parts += ["Model size limit: " + LIMITS, ""]
    (out / "summary.md").write_text("\n".join(parts))
    log(f"written {out / 'summary.md'}")


# ==== main =============================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco", help="the L1B and L1C zips")
    ap.add_argument("--out", default="results/paper_prep2")
    ap.add_argument("--root", default=".", help="the repository")
    ap.add_argument("--config", default="configs/burnscar.ini")
    ap.add_argument("--pynas-out", default="models/pynas", help="[Run] out of the configuration")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--only", help="only the acquisitions whose name contains this")
    ap.add_argument("--settings", help="model_input.json; default: the one of the L1C delivery")
    ap.add_argument("--gpu", type=int, help="GPU index; default: the one with the most free memory")
    ap.add_argument("--steps", type=int, default=8000, help="fine-tuning batches per run (the trainings had 40,000)")
    ap.add_argument("--lr-factor", type=float, default=0.1, help="fine-tuning learning rate / [Train] lr")
    ap.add_argument("--train-set", default="train", help="the training pool set (data/pool/train)")
    ap.add_argument("--noise-max", type=float, default=3.0, help="augmentation noise: up to this x the measured noise")
    ap.add_argument("--shift-px", type=float, default=2.0, help="augmentation band shifts: up to this many pixels")
    ap.add_argument("--gain", type=float, default=0.10, help="augmentation band gains: 1 +- this")
    ap.add_argument("--gsd-max", type=float, default=2.9, help="augmentation pixel: 2.5 m to this")
    ap.add_argument("--erode", type=int, default=10, help="sea mask erosion, pixels")
    ap.add_argument("--block", type=int, default=64, help="noise block size at the full resolution, pixels")
    ap.add_argument("--sigma", help="a JSON with the noise per band (reflectance) instead of the noise stage's")
    ap.add_argument("--force", action="store_true", help="redo finished parts (never the test split)")
    ap.add_argument("--force-test", action="store_true", help="read the test split again")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    for p in (Path.cwd(), root, Path(__file__).resolve().parent):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stages {bad}; known: {STAGES}")
    log(f"stages {stages}; results in {out}")
    t0 = time.time()
    sigma, sigma_src = load_sigma(a, out)
    ok = True

    def run(name, fn, *args):
        log(f"======== {name}")
        t = time.time()
        try:
            r = fn(*args)
        except Exception as e:
            traceback.print_exc()
            log(f"{name} stopped ({e}); going on with the next stage")
            r = None
        log(f"======== {name} done in {(time.time() - t) / 60:.1f} min")
        return r
    if "preflight" in stages:
        ok = bool(run("preflight", stage_preflight, a, out, sigma))
    if "seeds" in stages:
        run("seeds", stage_seeds, a, out)
    if "noise" in stages:
        s = run("noise", stage_noise, a, out)
        if s is not None:
            sigma, sigma_src = s, str(out / "noise_sigma_l1b.json")
    if "augment" in stages:
        if ok:
            run("augment", stage_augment, a, out, sigma, sigma_src)
        else:
            log("augment skipped: the preflight failed (preflight.json)")
    if "l1b" in stages:
        run("l1b", stage_l1b, a, out, sigma)
    if "summary" in stages:
        run("summary", stage_summary, a, out)
    log(f"all done in {(time.time() - t0) / 3600:.1f} h; {out / 'summary.md'}")


if __name__ == "__main__":
    main()
