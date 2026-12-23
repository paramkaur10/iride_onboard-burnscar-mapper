"""Train burnscar_pynas_r2f4_scaleinv_v4_toa via privileged-information L1C->L1B TOA distillation.

Builds on scaleinv_v3 (exact Otsu+IQR normalization + L1C teacher KL distillation) by adding:
  1. Spatially-varying Rayleigh/Mie atmospheric haze & thin cirrus veil (targets IMH06 haze FPs)
  2. Realistic IRIDE TOA radiance -> 12-bit raw DN forward model (Esun tilt, sun zenith, gain drift,
     positive detector dark pedestal, bright-cloud saturation at 4094 without crushing dark burn scars)
  3. Half-resolution top-left-aligned red-edge (B03-B05) upsampling + 2x unbinned red-edge noise
  4. Optical PSF blur (2.85 m L1B vs 2.5 m L1C) + shot/read noise + +-2px band registration jitter
  5. 3-way validation (clean IoU, L1B-TOA stressed IoU, and hazy L1B-TOA IoU + FP rate)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

from burnscar import labels as L
from burnscar import pool as P
from burnscar.train import Confusion, SegLoss, warmup_cosine
from pynas import config as C
from pynas import runner
from pynas.hardware import myriad

Z_CLIP = 5.0
P_LO, P_HI = 10.0, 90.0

# Real IRIDE OPT8 solar irradiance across B1..B7 (relative tilt preserved in TOA radiance)
ESUN_NOM = np.array([2081.0, 1815.0, 1555.0, 1424.0, 1286.0, 1181.0, 1027.0], dtype=np.float32)
ESUN_REL = (ESUN_NOM / ESUN_NOM.mean()).astype(np.float32)
# Spectral decay of Rayleigh/haze path reflectance across B1..B7
HAZE_SPEC_BASE = np.array([1.00, 0.86, 0.74, 0.64, 0.55, 0.49, 0.40], dtype=np.float32)


def upsample2_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact GPU equivalent of l1b_l1c_test.upsample2 (top-left aligned bilinear x2)."""
    def one_dim(t: torch.Tensor, dim: int) -> torch.Tensor:
        n = t.shape[dim]
        prev = torch.cat([t.narrow(dim, 0, 1), t.narrow(dim, 0, n - 1)], dim=dim)
        nxt = torch.cat([t.narrow(dim, 1, n - 1), t.narrow(dim, n - 1, 1)], dim=dim)
        even = 0.75 * t + 0.25 * prev
        odd = 0.75 * t + 0.25 * nxt
        stacked = torch.stack([even, odd], dim=dim + 1)
        shape = list(t.shape)
        shape[dim] *= 2
        return stacked.reshape(shape)
    return one_dim(one_dim(x, 2), 3)


def upsample2_np(a: np.ndarray) -> np.ndarray:
    def one(x, axis):
        x = np.moveaxis(x, axis, 0)
        prev = np.concatenate([x[:1], x[:-1]], 0)
        nxt = np.concatenate([x[1:], x[-1:]], 0)
        out = np.empty((2 * x.shape[0],) + x.shape[1:], np.float32)
        out[0::2] = 0.75 * x + 0.25 * prev
        out[1::2] = 0.75 * x + 0.25 * nxt
        return np.moveaxis(out, 0, axis)
    return one(one(a.astype(np.float32), 0), 1)


def make_smooth_field(b: int, h: int, w: int, device: torch.device, grid: int = 6) -> torch.Tensor:
    low = torch.rand(b, 1, grid, grid, device=device)
    return F.interpolate(low, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)


def load_scene_stats(cache_path: Path) -> dict:
    raw = json.loads(cache_path.read_text())
    return {k: (np.array(v["mu"], np.float32), np.array(v["sd"], np.float32)) for k, v in raw.items()}


class TrainPoolDataset(Dataset):
    def __init__(self, prefix: str, scene_stats: dict):
        s = P.open_set(prefix, teacher=Path(f"{prefix}_teacher.npy").exists())
        self.refl = s["refl"]
        self.mask = s["mask"]
        self.teacher = s.get("teacher")
        self.win = s["windows"]

        all_mu = np.median([v[0] for v in scene_stats.values()], axis=0)
        all_sd = np.median([v[1] for v in scene_stats.values()], axis=0)
        self.mu = np.stack([scene_stats.get(sc, (all_mu, all_sd))[0] for sc in self.win["scene"]]).astype(np.float32)
        self.sd = np.stack([scene_stats.get(sc, (all_mu, all_sd))[1] for sc in self.win["scene"]]).astype(np.float32)

    def __len__(self):
        return len(self.win)

    def __getitem__(self, i):
        r = np.array(self.refl[i], copy=True)
        m = np.array(self.mask[i], copy=True)
        t = np.array(self.teacher[i], copy=True) if self.teacher is not None else np.empty(0, np.uint8)
        return r, m, t, self.mu[i], self.sd[i]


class TriValDataset(Dataset):
    """3-way validation: clean Otsu+IQR, realistic L1B-TOA stressed, and hazy L1B-TOA (FP stress)."""
    def __init__(self, prefix: str, scene_stats: dict, max_windows: int = 600, seed: int = 123):
        s = P.open_set(prefix, teacher=False)
        self.refl = s["refl"]
        self.mask = s["mask"]
        self.win = s["windows"]
        n = len(self.win)
        self.indices = np.linspace(0, n - 1, min(n, max_windows)).astype(int)
        all_mu = np.median([v[0] for v in scene_stats.values()], axis=0)
        all_sd = np.median([v[1] for v in scene_stats.values()], axis=0)
        self.scene_stats = scene_stats
        self.fallback = (all_mu, all_sd)
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def _l1b_degrade(self, refl, mu_sc, sd_sc, valid, rng, add_haze: bool):
        H, W = refl.shape[1:]
        x = refl.copy()
        mu_eff = mu_sc.copy()
        sd_eff = sd_sc.copy()

        # Optional spatially varying Rayleigh/Mie haze veil (matches onboard hazy-chip p10/p90)
        if add_haze:
            yy, xx = np.meshgrid(np.linspace(0, 1, H, dtype=np.float32),
                                 np.linspace(0, 1, W, dtype=np.float32), indexing="ij")
            ang = float(rng.uniform(0, 2 * math.pi))
            grad = 0.5 + 0.5 * np.sin(2.5 * (xx * math.cos(ang) + yy * math.sin(ang)) + float(rng.uniform(0, 6.28)))
            alpha = float(rng.uniform(0.10, 0.34)) * (0.35 + 0.65 * grad)
            a_haze = float(rng.uniform(0.20, 0.45)) * (HAZE_SPEC_BASE ** float(rng.uniform(0.5, 1.3)))
            x = (1.0 - alpha[None]) * x + alpha[None] * a_haze[:, None, None]
            am = float(alpha.mean())
            mu_eff = (1.0 - am) * mu_eff + am * a_haze
            sd_eff = np.maximum((1.0 - am) * sd_eff, 1e-4)

        # Half-resolution red-edge (B03-B05 -> channels 3, 4, 5) with exact top-left upsample2
        for ch in (3, 4, 5):
            coarse = x[ch].reshape(H // 2, 2, W // 2, 2).mean((1, 3))
            x[ch] = upsample2_np(coarse)

        # Inter-band registration jitter (+-2 px)
        for b in range(7):
            dy, dx = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if dy or dx:
                x[b] = np.roll(x[b], shift=(dy, dx), axis=(0, 1))

        # Reflectance -> TOA radiance -> 12-bit sensor DN (positive dark pedestal, no burn crushing)
        cos_s = float(rng.uniform(0.35, 0.95))
        g_jit = rng.uniform(0.65, 1.45, size=7).astype(np.float32)
        scale = (3200.0 * cos_s * ESUN_REL * g_jit).astype(np.float32)
        pedestal = rng.uniform(20.0, 140.0, size=7).astype(np.float32)
        dn = x * scale[:, None, None] + pedestal[:, None, None]

        # Realistic detector noise (~0.4% reflectance, 2x on unbinned red-edge B03-B05)
        re_mult = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0], dtype=np.float32)[:, None, None]
        noise_dn = rng.standard_normal(dn.shape).astype(np.float32) * (0.004 * scale[:, None, None]) * re_mult
        dn = np.clip(np.rint(dn + noise_dn), 1.0, 4094.0)

        # Scene stats in DN space + chip composition drift
        mu_s = mu_eff * scale + pedestal
        sd_s = np.maximum(sd_eff * scale, 1e-4)
        sd_mult = rng.uniform(0.80, 1.35, size=7).astype(np.float32)
        mu_shift = rng.uniform(-0.22, 0.38, size=7).astype(np.float32)
        mu_s = mu_s + mu_shift * sd_s
        sd_s = np.maximum(sd_s * sd_mult, 1e-4)

        z = np.clip((dn - mu_s[:, None, None]) / sd_s[:, None, None], -Z_CLIP, Z_CLIP).astype(np.float32)
        z[:, ~valid] = 0.0
        return z

    def __getitem__(self, i):
        j = int(self.indices[i])
        refl = P.decode_refl(np.array(self.refl[j], copy=True))
        msk = np.array(self.mask[j], copy=True)
        y = L.to_train_ids(msk).astype(np.int64)
        valid = (msk != L.NODATA) & (refl[0] > 0)
        sc = self.win.iloc[j]["scene"]
        mu_sc, sd_sc = self.scene_stats.get(sc, self.fallback)

        z_clean = np.clip((refl - mu_sc[:, None, None]) / sd_sc[:, None, None], -Z_CLIP, Z_CLIP).astype(np.float32)
        z_clean[:, ~valid] = 0.0

        rng1 = np.random.default_rng(self.seed + j)
        z_l1b = self._l1b_degrade(refl, mu_sc, sd_sc, valid, rng1, add_haze=False)

        rng2 = np.random.default_rng(self.seed + 100000 + j)
        z_haze = self._l1b_degrade(refl, mu_sc, sd_sc, valid, rng2, add_haze=True)

        return z_clean, z_l1b, z_haze, y


@torch.no_grad()
def prepare_l1b_toa_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, lut, q_levels, consts):
    """Fully-vectorized GPU L1C -> L1B TOA radiance -> 12-bit DN -> Otsu+IQR batch generator."""
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    esun_rel, haze_spec = consts

    x = refl_i16.float() / P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == L.NODATA
    valid = (~nodata) & (x[:, 0] > 0)
    has_t = teacher_u8.ndim == 4

    # 1. Geometric flips / 90-deg rotations
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x = torch.rot90(x, k, (2, 3))
        y = torch.rot90(y, k, (1, 2))
        nodata = torch.rot90(nodata, k, (1, 2))
        valid = torch.rot90(valid, k, (1, 2))
        if has_t:
            teacher_u8 = torch.rot90(teacher_u8, k, (2, 3))
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-1), y.flip(-1), nodata.flip(-1), valid.flip(-1)
        if has_t:
            teacher_u8 = teacher_u8.flip(-1)
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-2), y.flip(-2), nodata.flip(-2), valid.flip(-2)
        if has_t:
            teacher_u8 = teacher_u8.flip(-2)

    # 2. Spatially-varying atmospheric Rayleigh/Mie haze & thin cirrus veil (60% of samples)
    # Teacher & GT labels stay UNCHANGED so model learns diffuse haze over vegetation != burn
    haze_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.60).float()
    smooth = make_smooth_field(B, H, W, dev, grid=int(torch.randint(3, 8, (1,)).item()))
    alpha_max = (0.05 + torch.rand(B, 1, 1, 1, device=dev) * 0.33) * haze_mask
    alpha_map = alpha_max * (0.25 + 0.75 * smooth)
    exp_s = 0.35 + torch.rand(B, 1, device=dev) * 1.15
    spec = (haze_spec.view(1, C) ** exp_s).view(B, C, 1, 1)
    a_haze = (0.18 + torch.rand(B, 1, 1, 1, device=dev) * 0.34) * spec
    x = (1.0 - alpha_map) * x + alpha_map * a_haze
    alpha_mean = alpha_map.mean(dim=(2, 3))  # (B, 1)
    mu_eff = (1.0 - alpha_mean) * mu_sc + alpha_mean * a_haze.view(B, C)
    sd_eff = ((1.0 - alpha_mean) * sd_sc).clamp_min(1e-4)

    # 3. Half-resolution red-edge (B03-B05 -> channels 3, 4, 5) with exact top-left upsample2 (75% of batches)
    if torch.rand(1).item() < 0.75:
        re_coarse = F.avg_pool2d(x[:, 3:6], kernel_size=2, stride=2)
        x[:, 3:6] = upsample2_torch(re_coarse)

    # 4. Mild optical PSF / GSD mismatch blur (2.85 m L1B vs 2.5 m L1C, 35% of batches)
    if torch.rand(1).item() < 0.35:
        x_blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        mix = torch.rand(B, 1, 1, 1, device=dev) * 0.50
        x = (1.0 - mix) * x + mix * x_blur

    # 5. Inter-band strip-registration residual jitter (+-2 px)
    if torch.rand(1).item() < 0.70:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item())
            dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

    # 6. Physical TOA Radiance -> 12-bit Sensor DNs (positive dark bias, realistic bright-cloud saturation)
    cos_s = 0.30 + torch.rand(B, 1, device=dev) * 0.67
    log_g = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.65
    if torch.rand(1).item() < 0.30:
        drop_b = int(torch.randint(0, C, (1,)).item())
        log_g[:, drop_b] -= torch.rand(B, device=dev) * 0.45
    base_scale = (2600.0 + torch.rand(B, 1, device=dev) * 1400.0) * cos_s
    scale = base_scale * esun_rel.view(1, C) * log_g.exp()
    pedestal = 15.0 + torch.rand(B, C, device=dev) * 160.0

    dn = x * scale.view(B, C, 1, 1) + pedestal.view(B, C, 1, 1)
    mu_sc_dn = mu_eff * scale + pedestal
    sd_sc_dn = (sd_eff * scale).clamp_min(1e-4)

    # 7. Shot + detector read noise (2x on unbinned red-edge B03-B05) + 12-bit quantization
    re_mult = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0], device=dev).view(1, C, 1, 1)
    refl_noise = (0.001 + torch.rand(B, 1, 1, 1, device=dev) * 0.006) * scale.view(B, C, 1, 1)
    shot_noise = (torch.rand(B, 1, 1, 1, device=dev) * 0.015) * dn.clamp_min(1.0).sqrt()
    dn = dn + torch.randn_like(dn) * (refl_noise + shot_noise) * re_mult
    if torch.rand(1).item() < 0.75:
        dn = torch.round(dn).clamp(1.0, 4094.0)
    else:
        dn = dn.clamp_min(1.0)

    # 8. Vectorized tile-level IQR stats blended with scene stats (exact burnscar_app.py formula)
    sub = dn[:, :, ::8, ::8].reshape(B, C, -1)
    vsub = valid[:, ::8, ::8].reshape(B, 1, -1)
    sub_masked = sub.masked_fill(~vsub, float("nan"))
    qs = torch.nanquantile(sub_masked, q_levels, dim=2)  # (2, B, C)
    lo_tl, hi_tl = qs[0], qs[1]
    bad = torch.isnan(lo_tl) | torch.isnan(hi_tl) | ((hi_tl - lo_tl) < 1e-3)
    mu_tl = torch.where(bad, mu_sc_dn, 0.5 * (lo_tl + hi_tl))
    sd_tl = torch.where(bad, sd_sc_dn, ((hi_tl - lo_tl) / 2.563).clamp_min(1e-4))

    alpha_blend = torch.rand(B, 1, device=dev) * 0.45
    mu = (1.0 - alpha_blend) * mu_sc_dn + alpha_blend * mu_tl
    sd = ((1.0 - alpha_blend) * sd_sc_dn + alpha_blend * sd_tl).clamp_min(1e-4)

    # 9. Chip-composition shift augmentation (60-80% cloud or coastal Otsu shift)
    if torch.rand(1).item() < 0.75:
        glob_sd = torch.exp((torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 0.35)
        band_sd = torch.exp((torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.12)
        glob_mu = (torch.rand(B, 1, device=dev) * 0.85 - 0.30)
        band_mu = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.15
        mu = mu + (glob_mu + band_mu) * sd
        sd = (sd * glob_sd * band_sd).clamp_min(1e-4)

    z = ((dn - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)).clamp(-Z_CLIP, Z_CLIP)
    z = z.masked_fill(nodata.unsqueeze(1), 0.0)

    logp_t = (teacher_u8.float() * (-P.LOGP_MIN / 255.0) + P.LOGP_MIN) if has_t else None
    return z, y, logp_t


@torch.no_grad()
def update_ema(ema_model, model, decay=0.995):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.mul_(decay).add_(p, alpha=1.0 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(b)


@torch.no_grad()
def evaluate_tri(model, loader, device, amp_dtype):
    model.eval()
    cm_c, cm_l, cm_h = Confusion(), Confusion(), Confusion()
    haze_fp = 0
    haze_nonburn = 0
    for z_c, z_l, z_h, y in loader:
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pc = model(z_c.to(device, non_blocking=True)).float().argmax(1)
            pl = model(z_l.to(device, non_blocking=True)).float().argmax(1)
            ph = model(z_h.to(device, non_blocking=True)).float().argmax(1)
        cm_c.add(pc, y)
        cm_l.add(pl, y)
        cm_h.add(ph, y)
        nonburn = (y >= 0) & (y != 1) & (y != 2)
        pred_burn_h = (ph == 1) | (ph == 2)
        haze_fp += int((pred_burn_h & nonburn).sum().item())
        haze_nonburn += int(nonburn.sum().item())
    fpr_pct = 100.0 * haze_fp / max(1, haze_nonburn)
    return cm_c.fresh(), cm_l.fresh(), cm_h.fresh(), fpr_pct


def export_myriad_ir(state_dict, ckpt_meta, cfg_path, out_dir: Path, name: str, meta: dict):
    model_dir = out_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu().float() for k, v in state_dict.items()}
    pt_path = model_dir / f"{name}.pt"
    torch.save({
        "state": cpu_state,
        "model": ckpt_meta["model"],
        "run": ckpt_meta["run"],
        "seed": ckpt_meta["seed"],
        **meta,
    }, pt_path)

    hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
    net_cpu = runner.load_result(hits[0], device="cpu")
    net_cpu.load_state_dict(cpu_state, strict=True)
    net_cpu.eval()

    cfg = C.load(cfg_path)
    rec = myriad.export_ir(net_cpu, out_dir, name, (7, 256, 256), cfg)
    return pt_path, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt")
    ap.add_argument("--cfg", default="models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini")
    ap.add_argument("--pool", default="data/pool_v2/train")
    ap.add_argument("--val-prefix", default="data/pool_v2/heo_val")
    ap.add_argument("--stats", default="models/onboard_tier2/scene_stats_otsu_iqr.json")
    ap.add_argument("--out", default="models/onboard_tier2")
    ap.add_argument("--name", default="burnscar_pynas_r2f4_scaleinv_v4_toa")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kd-weight", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_stats = load_scene_stats(Path(args.stats))

    train_ds = TrainPoolDataset(args.pool, scene_stats)
    val_ds = TriValDataset(args.val_prefix, scene_stats, max_windows=600)
    print(f"Physical GPU(s): CUDA_VISIBLE_DEVICES={vis} -> {gpu_name} (amp={amp_dtype}) | Train: {len(train_ds):,} | Val: {len(val_ds):,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    ckpt_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
    model = runner.load_result(hits[0], device="cpu")
    model.load_state_dict(ckpt_meta["state"], strict=True)
    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()

    lut = torch.as_tensor(L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
    q_levels = torch.tensor([P_LO / 100.0, P_HI / 100.0], device=device, dtype=torch.float32)
    consts = (
        torch.tensor(ESUN_REL, device=device),
        torch.tensor(HAZE_SPEC_BASE, device=device),
    )

    # Epoch 0 baseline (scaleinv_v3 before L1B-TOA distillation)
    c0, l0, h0, fp0 = evaluate_tri(model, val_loader, device, amp_dtype)
    base_score = 0.30 * c0["iou"] + 0.35 * l0["iou"] + 0.35 * h0["iou"]
    print(
        f"ep 00 (v3 base) | clean {c0['iou']:.4f} | l1b_toa {l0['iou']:.4f} | "
        f"haze_toa {h0['iou']:.4f} | haze_FP {fp0:.3f}% | score {base_score:.4f}",
        flush=True,
    )

    loss_fn = SegLoss(dice_weight=1.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = warmup_cosine(opt, warmup_steps=len(train_loader), total_steps=args.epochs * len(train_loader), floor=0.02)

    best_score = base_score
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_info = dict(best_epoch=0, best_tag="v3_base", norm="otsu_iqr",
                     val_clean_iou=round(float(c0["iou"]), 4),
                     val_l1b_iou=round(float(l0["iou"]), 4),
                     val_haze_iou=round(float(h0["iou"]), 4),
                     val_haze_fp_pct=round(float(fp0), 4),
                     combined_score=round(float(base_score), 4))
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_b, t0 = 0.0, 0, time.time()
        for refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc in train_loader:
            refl_i16 = refl_i16.to(device, non_blocking=True)
            msk_u8 = msk_u8.to(device, non_blocking=True)
            teacher_u8 = teacher_u8.to(device, non_blocking=True)
            mu_sc = mu_sc.to(device, non_blocking=True)
            sd_sc = sd_sc.to(device, non_blocking=True)

            z, y, logp_t = prepare_l1b_toa_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, lut, q_levels, consts)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(z)
            loss = loss_fn(logits, y)
            valid = y >= 0
            if logp_t is not None and args.kd_weight > 0 and valid.any():
                kl_t = F.kl_div(F.log_softmax(logits.float(), dim=1), logp_t, log_target=True, reduction="none").sum(1)
                loss = loss + args.kd_weight * kl_t[valid].mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_model, model, 0.995)
            tot_loss += float(loss.detach())
            n_b += 1

        cl_l, lb_l, hz_l, fp_l = evaluate_tri(model, val_loader, device, amp_dtype)
        cl_e, lb_e, hz_e, fp_e = evaluate_tri(ema_model, val_loader, device, amp_dtype)

        mark = ""
        for tag, m_obj, cl, lb, hz, fp in (
            ("live", model, cl_l, lb_l, hz_l, fp_l),
            ("ema", ema_model, cl_e, lb_e, hz_e, fp_e),
        ):
            score = 0.30 * cl["iou"] + 0.35 * lb["iou"] + 0.35 * hz["iou"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in m_obj.state_dict().items()}
                best_info = dict(
                    best_epoch=ep,
                    best_tag=tag,
                    norm="otsu_iqr",
                    val_clean_iou=round(float(cl["iou"]), 4),
                    val_l1b_iou=round(float(lb["iou"]), 4),
                    val_haze_iou=round(float(hz["iou"]), 4),
                    val_haze_fp_pct=round(float(fp), 4),
                    combined_score=round(float(score), 4),
                )
                mark = f" *BEST({tag})*"

        print(
            f"ep {ep:02d}/{args.epochs} | loss {tot_loss/n_b:.4f} | "
            f"clean {cl_l['iou']:.4f}/{cl_e['iou']:.4f} | "
            f"l1b {lb_l['iou']:.4f}/{lb_e['iou']:.4f} | "
            f"haze {hz_l['iou']:.4f}/{hz_e['iou']:.4f} | "
            f"hazeFP {fp_l:.3f}%/{fp_e:.3f}% | {time.time()-t0:.1f}s{mark}",
            flush=True,
        )

    print(f"\nTraining finished in {(time.time() - t_start)/60:.1f} min. Best: {best_info}", flush=True)
    print("Exporting OpenVINO 2022.3.1 FP16 IR and compiling Myriad X blob...", flush=True)
    pt_path, rec = export_myriad_ir(best_state, ckpt_meta, args.cfg, out_dir, args.name, best_info)
    print(f"Saved checkpoint: {pt_path}")
    print(f"Myriad X IR check: ir={rec.get('ir')} compiled={rec.get('compiled')} ir_mb={rec.get('ir_mb')} within_size={rec.get('within_size')} files={rec.get('files')}")
    if rec.get("error"):
        print("Export error:", rec["error"])


if __name__ == "__main__":
    main()
