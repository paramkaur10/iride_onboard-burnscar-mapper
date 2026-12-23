"""Train robust calibration-free burn-scar model (burnscar_pynas_r2f4_scaleinv_v2)
with exact runtime C_otsu_joint normalization, scene-to-chip stat blending,
pre-normalization DN=1 clipping & band-gain corruptions, dual clean+stressed
FP16 validation, and OpenVINO 2022.3.1 Myriad X FP16 IR + blob export.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

from burnscar import dataset as D
from burnscar import labels as L
from burnscar import pool as P
from burnscar.train import Confusion, SegLoss, warmup_cosine
from pynas import config as C
from pynas import runner
from pynas.hardware import myriad

Z_MIN, Z_MAX = -5.0, 6.0
P_LO, P_HI = 10.0, 90.0
ETA_THRESH = 0.75


def otsu_land_mask_1d(nir_1d: np.ndarray, eta_thresh: float = ETA_THRESH):
    if nir_1d.size < 16:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    v = nir_1d[::max(1, nir_1d.size // 4096)]
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=128, range=(float(lo), float(hi)))
    tot = hist.sum()
    if tot <= 0:
        return np.ones(nir_1d.shape, dtype=bool), 0.0
    p = hist.astype(np.float64) / tot
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    mu_t = np.sum(p * centers)
    mu0 = np.cumsum(p * centers) / np.maximum(w0, 1e-12)
    mu1 = (mu_t - np.cumsum(p * centers)) / np.maximum(w1, 1e-12)
    var_b = w0 * w1 * (mu0 - mu1) ** 2
    var_t = np.sum(p * (centers - mu_t) ** 2)
    idx = int(np.argmax(var_b))
    eta = float(var_b[idx] / max(var_t, 1e-12))
    if eta >= eta_thresh:
        keep = nir_1d >= float(centers[idx])
        if float(keep.mean()) >= 0.05:
            return keep, eta
    return np.ones(nir_1d.shape, dtype=bool), eta


def compute_otsu_joint_stats(arr: np.ndarray, valid: np.ndarray, stride: int = 1):
    """Exact C_otsu_joint matching burnscar_app.py (norm_mode='interior')."""
    sub = arr[:, ::stride, ::stride]
    vsub = valid[::stride, ::stride]
    vals = sub[:, vsub].astype(np.float32)
    if vals.shape[1] < 64:
        return np.zeros(7, np.float32), np.ones(7, np.float32)
    keep, _ = otsu_land_mask_1d(vals[-1], eta_thresh=ETA_THRESH)
    land = vals[:, keep] if keep.any() else vals
    lo = np.percentile(land, P_LO, axis=1)
    hi = np.percentile(land, P_HI, axis=1)
    joint = np.ones(land.shape[1], dtype=bool)
    for b in range(7):
        joint &= (land[b] > lo[b]) & (land[b] < hi[b])
    use_joint = int(joint.sum()) >= 256
    mu = np.zeros(7, np.float32)
    sd = np.ones(7, np.float32)
    for b in range(7):
        t = land[b, joint] if use_joint else land[b, (land[b] > lo[b]) & (land[b] < hi[b])]
        if t.size < 32:
            t = land[b]
        mu[b] = float(t.mean())
        sd[b] = max(float(t.std()), 1e-4)
    return mu, sd


def compute_scene_stats_otsu(scenes_csv: str, cache_path: Path, dec: int = 4):
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
        return {k: (np.array(v["mu"], np.float32), np.array(v["sd"], np.float32)) for k, v in raw.items()}

    import rasterio
    from rasterio.enums import Resampling

    df = pd.read_csv(scenes_csv)
    stats = {}
    t0 = time.time()
    print(f"Computing C_otsu_joint scene stats for {len(df)} scenes (dec={dec})...", flush=True)
    for idx, r in enumerate(df.itertuples(), 1):
        img_p, msk_p = Path(r.img), Path(r.mask)
        if not img_p.exists() or not msk_p.exists():
            continue
        with rasterio.open(img_p) as isrc, rasterio.open(msk_p) as msrc:
            h, w = max(isrc.height // dec, 1), max(isrc.width // dec, 1)
            bands = D.band_indexes(isrc.descriptions, isrc.count)
            img = isrc.read(bands, out_shape=(7, h, w), resampling=Resampling.nearest).astype(np.float32) / np.float32(r.scale)
            msk = msrc.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        valid = (msk != L.NODATA) & (img[0] > 0)
        mu, sd = compute_otsu_joint_stats(img, valid, stride=1)
        stats[r.scene] = {"mu": mu.tolist(), "sd": sd.tolist()}
        if idx % 100 == 0 or idx == len(df):
            print(f"  {idx}/{len(df)} scenes ({time.time() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(stats, indent=1))
    return {k: (np.array(v["mu"], np.float32), np.array(v["sd"], np.float32)) for k, v in stats.items()}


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


class DualValDataset(Dataset):
    """Produces both clean and L1B-stressed (clipped + band-dropped + shifted) normalized tiles."""
    def __init__(self, prefix: str, scene_stats: dict, max_windows: int = 800, seed: int = 123):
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

    def __getitem__(self, i):
        j = int(self.indices[i])
        refl = P.decode_refl(np.array(self.refl[j], copy=True))
        msk = np.array(self.mask[j], copy=True)
        y = L.to_train_ids(msk).astype(np.int64)
        valid = (msk != L.NODATA) & (refl[0] > 0)
        sc = self.win.iloc[j]["scene"]
        mu_sc, sd_sc = self.scene_stats.get(sc, self.fallback)

        # Clean: blend 50% scene + 50% tile Otsu stats
        mu_tl, sd_tl = compute_otsu_joint_stats(refl, valid, stride=2)
        mu_c = 0.5 * mu_sc + 0.5 * mu_tl
        sd_c = 0.5 * sd_sc + 0.5 * sd_tl
        z_clean = np.clip((refl - mu_c[:, None, None]) / sd_c[:, None, None], Z_MIN, Z_MAX).astype(np.float32)
        z_clean[:, ~valid] = 0.0

        # Stressed: deterministic L1B anomaly (Stretch-A floor clipping + Band-1 0.47x drop + 2px shift)
        rng = np.random.default_rng(self.seed + j)
        g = np.array([0.47, 1.0, 1.35, 0.85, 0.90, 0.95, 1.85], dtype=np.float32)
        g *= rng.uniform(0.85, 1.15, size=7).astype(np.float32)
        # Negative floor offset that clips ~15-35% of dark pixels to DN=1 before normalization
        p15 = np.percentile(refl[:, valid], 18.0, axis=1) if valid.any() else np.zeros(7, np.float32)
        v_raw = refl * g[:, None, None] - (p15 * g * rng.uniform(0.4, 1.1, size=7))[:, None, None]
        v_dn = np.maximum(v_raw, 1e-4)  # simulated DN=1 floor
        for b in range(7):
            dy, dx = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if dy or dx:
                v_dn[b] = np.roll(v_dn[b], shift=(dy, dx), axis=(0, 1))
        mu_st_tl, sd_st_tl = compute_otsu_joint_stats(v_dn, valid, stride=2)
        # Simulate scene stats under same corruption
        mu_st_sc = np.maximum(mu_sc * g - p15 * g * 0.7, 1e-4)
        sd_st_sc = np.maximum(sd_sc * g * 0.85, 1e-4)
        mu_s = 0.5 * mu_st_sc + 0.5 * mu_st_tl
        sd_s = 0.5 * sd_st_sc + 0.5 * sd_st_tl
        z_stress = np.clip((v_dn - mu_s[:, None, None]) / sd_s[:, None, None], Z_MIN, Z_MAX).astype(np.float32)
        z_stress[:, ~valid] = 0.0

        return z_clean, z_stress, y


@torch.no_grad()
def batch_otsu_joint_gpu(x: torch.Tensor, valid: torch.Tensor):
    """Fast GPU tile-level C_otsu_joint stats (B, C) for scene-to-chip blending."""
    B, C, H, W = x.shape
    sub = x[:, :, ::4, ::4].reshape(B, C, -1)
    vsub = valid[:, ::4, ::4].reshape(B, -1)
    mu_out = torch.zeros((B, C), device=x.device, dtype=torch.float32)
    sd_out = torch.ones((B, C), device=x.device, dtype=torch.float32)
    for i in range(B):
        vi = vsub[i]
        if vi.sum() < 32:
            continue
        vals = sub[i][:, vi]  # (C, N)
        nir = vals[-1]
        q_lo, q_hi = torch.quantile(nir, torch.tensor([0.01, 0.99], device=x.device))
        if q_hi > q_lo:
            nir_c = nir.clamp(q_lo, q_hi)
            hist = torch.histc(nir_c, bins=64, min=float(q_lo), max=float(q_hi))
            p = hist / hist.sum().clamp_min(1.0)
            edges = torch.linspace(q_lo, q_hi, 65, device=x.device)
            centers = 0.5 * (edges[:-1] + edges[1:])
            w0 = torch.cumsum(p, 0)
            w1 = 1.0 - w0
            mu_t = (p * centers).sum()
            mu0 = torch.cumsum(p * centers, 0) / w0.clamp_min(1e-12)
            mu1 = (mu_t - torch.cumsum(p * centers, 0)) / w1.clamp_min(1e-12)
            var_b = w0 * w1 * (mu0 - mu1) ** 2
            var_t = (p * (centers - mu_t) ** 2).sum()
            idx = int(torch.argmax(var_b).item())
            eta = float((var_b[idx] / var_t.clamp_min(1e-12)).item())
            if eta >= ETA_THRESH:
                keep = nir >= centers[idx]
                if keep.float().mean() >= 0.05:
                    vals = vals[:, keep]
        lo = torch.quantile(vals, P_LO / 100.0, dim=1, keepdim=True)
        hi = torch.quantile(vals, P_HI / 100.0, dim=1, keepdim=True)
        joint = ((vals > lo) & (vals < hi)).all(dim=0)
        if joint.sum() >= 64:
            sel = vals[:, joint]
            mu_out[i] = sel.mean(dim=1)
            sd_out[i] = sel.std(dim=1).clamp_min(1e-4)
        else:
            mu_out[i] = 0.5 * (lo.squeeze(1) + hi.squeeze(1))
            sd_out[i] = ((hi.squeeze(1) - lo.squeeze(1)) / 2.563).clamp_min(1e-4)
    return mu_out, sd_out


def prepare_physics_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, lut):
    """Physics-realistic L1B domain randomization BEFORE normalization + scene/chip stat blending."""
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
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

    # 2. Inter-band strip-registration residual jitter (±2 px)
    if torch.rand(1).item() < 0.7:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item())
            dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

    # 3. Pre-normalization L1B radiometric & sensor corruptions (before C_otsu_joint!)
    # Wide per-band gain (covers 0.45x Blue drop + 2x ZA01/AU01 mode shifts + Esun tilt)
    log_g = (torch.rand(B, C, 1, 1, device=dev) * 2.0 - 1.0) * 0.75  # [0.47x, 2.12x]
    # Extra single-band drop simulation (e.g. IMH08 Band 1 at 0.47x)
    if torch.rand(1).item() < 0.35:
        drop_b = int(torch.randint(0, C, (1,)).item())
        log_g[:, drop_b] -= torch.rand(B, 1, 1, device=dev) * 0.5
    gain = log_g.exp()
    x_raw = x * gain
    mu_sc_g = mu_sc * gain.view(B, C)
    sd_sc_g = sd_sc * gain.view(B, C)

    # Additive dark-floor offset + hard DN=1 floor clipping (45% of batches)
    if torch.rand(1).item() < 0.45:
        # Floor between 0 and up to 1.1 * p10 of each band so dark pixels clip at floor
        floor_frac = torch.rand(B, C, 1, 1, device=dev) * 1.15
        floor_val = torch.maximum((mu_sc_g - 1.28 * sd_sc_g).clamp_min(0.0).view(B, C, 1, 1) * floor_frac, torch.tensor(1e-4, device=dev))
        x_raw = torch.maximum(x_raw, floor_val)

    # 4. Compute tile-level C_otsu_joint stats and blend with scene-level stats (alpha ~ U(0, 1))
    mu_tl, sd_tl = batch_otsu_joint_gpu(x_raw, valid)
    alpha = torch.rand(B, 1, device=dev)
    mu = (1.0 - alpha) * mu_sc_g + alpha * mu_tl
    sd = ((1.0 - alpha) * sd_sc_g + alpha * sd_tl).clamp_min(1e-4)

    z = (x_raw - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)

    # Residual post-norm drift + sensor read noise
    z = z * (1.0 + (torch.rand(B, C, 1, 1, device=dev) * 2.0 - 1.0) * 0.12) + (torch.rand(B, C, 1, 1, device=dev) * 2.0 - 1.0) * 0.15
    noise_sd = torch.rand(B, 1, 1, 1, device=dev) * 0.04
    z = (z + torch.randn_like(z) * noise_sd).clamp(Z_MIN, Z_MAX)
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
def evaluate_dual(model, loader, device, amp_dtype):
    model.eval()
    cm_clean = Confusion()
    cm_stress = Confusion()
    for z_c, z_s, y in loader:
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            lc = model(z_c.to(device, non_blocking=True))
            ls = model(z_s.to(device, non_blocking=True))
        cm_clean.add(lc.float().argmax(1), y)
        cm_stress.add(ls.float().argmax(1), y)
    return cm_clean.fresh(), cm_stress.fresh()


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
    ap.add_argument("--ckpt", default="models/onboard/burnscar_pynas_r2f4/burnscar_pynas_r2f4.pt")
    ap.add_argument("--cfg", default="models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini")
    ap.add_argument("--pool", default="data/pool_v2/train")
    ap.add_argument("--val-prefix", default="data/pool_v2/heo_val")
    ap.add_argument("--scenes", default="data/tables/scenes.csv")
    ap.add_argument("--out", default="models/onboard_tier2")
    ap.add_argument("--name", default="burnscar_pynas_r2f4_scaleinv_v2")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kd-weight", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_stats = compute_scene_stats_otsu(args.scenes, out_dir / "scene_stats_otsu_interior.json", dec=4)

    train_ds = TrainPoolDataset(args.pool, scene_stats)
    val_ds = DualValDataset(args.val_prefix, scene_stats, max_windows=600)
    print(f"Device: {device} (amp={amp_dtype}) | Train: {len(train_ds):,} | Val: {len(val_ds):,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    ckpt_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
    model = runner.load_result(hits[0], device="cpu")
    model.load_state_dict(ckpt_meta["state"], strict=True)
    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()

    lut = torch.as_tensor(L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
    loss_fn = SegLoss(dice_weight=1.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = warmup_cosine(opt, warmup_steps=len(train_loader), total_steps=args.epochs * len(train_loader), floor=0.02)

    best_score = -1.0
    best_state = None
    best_info = {}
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

            z, y, logp_t = prepare_physics_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, lut)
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

        cl_live, st_live = evaluate_dual(model, val_loader, device, amp_dtype)
        cl_ema, st_ema = evaluate_dual(ema_model, val_loader, device, amp_dtype)

        mark = ""
        for tag, m_obj, cl, st in (("live", model, cl_live, st_live), ("ema", ema_model, cl_ema, st_ema)):
            score = 0.4 * cl["iou"] + 0.6 * st["iou"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in m_obj.state_dict().items()}
                best_info = dict(
                    best_epoch=ep,
                    best_tag=tag,
                    val_clean_iou=round(float(cl["iou"]), 4),
                    val_stress_iou=round(float(st["iou"]), 4),
                    combined_score=round(float(score), 4),
                )
                mark = f" *BEST({tag})*"

        print(
            f"ep {ep:02d}/{args.epochs} | loss {tot_loss/n_b:.4f} | "
            f"clean {cl_live['iou']:.4f}/{cl_ema['iou']:.4f} | "
            f"stress {st_live['iou']:.4f}/{st_ema['iou']:.4f} | "
            f"lr {opt.param_groups[0]['lr']:.2e} | {time.time()-t0:.1f}s{mark}",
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
