"""Train burnscar_pynas_r2f4_scaleinv_v3 natively on burnscar_app.py's exact
Otsu (eta>=0.75) + IQR normalization (mu=0.5*(p10+p90), sd=(p90-p10)/2.563, z in [-5, 5]),
with chip-composition shift augmentation (cloudy/coastal), wide per-band gain/shift
randomization, fast vectorized GPU batch prep, and OpenVINO 2022.3.1 Myriad X export.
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

Z_CLIP = 5.0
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


def compute_otsu_iqr_stats(arr: np.ndarray, valid: np.ndarray, stride: int = 1):
    """Exact match to burnscar_app.py (_compute_joint_p10_p90_otsu default IQR mode)."""
    sub = arr[:, ::stride, ::stride]
    vsub = valid[::stride, ::stride]
    vals = sub[:, vsub].astype(np.float32)
    if vals.shape[1] < 64:
        return np.zeros(7, np.float32), np.ones(7, np.float32)
    keep, _ = otsu_land_mask_1d(vals[-1], eta_thresh=ETA_THRESH)
    land = vals[:, keep] if keep.any() else vals
    lo = np.percentile(land, P_LO, axis=1)
    hi = np.percentile(land, P_HI, axis=1)
    mu = (0.5 * (lo + hi)).astype(np.float32)
    sd = np.maximum((hi - lo) / 2.563, 1e-4).astype(np.float32)
    return mu, sd


def compute_scene_stats_iqr(scenes_csv: str, cache_path: Path, dec: int = 4):
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
        return {k: (np.array(v["mu"], np.float32), np.array(v["sd"], np.float32)) for k, v in raw.items()}

    import rasterio
    from rasterio.enums import Resampling

    df = pd.read_csv(scenes_csv)
    stats = {}
    t0 = time.time()
    print(f"Computing Otsu+IQR scene stats for {len(df)} scenes (dec={dec})...", flush=True)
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
        mu, sd = compute_otsu_iqr_stats(img, valid, stride=1)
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
    """Scene-level Otsu+IQR validation: clean + realistic L1B/cloud-shift stressed."""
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

        # Clean: exact scene Otsu+IQR
        z_clean = np.clip((refl - mu_sc[:, None, None]) / sd_sc[:, None, None], -Z_CLIP, Z_CLIP).astype(np.float32)
        z_clean[:, ~valid] = 0.0

        # Stressed: per-band gain drop + ±2px jitter + chip composition shift (cloudy/coastal mu/sd drift)
        rng = np.random.default_rng(self.seed + j)
        g = np.array([0.47, 1.0, 1.35, 0.85, 0.90, 0.95, 1.85], dtype=np.float32)
        g *= rng.uniform(0.85, 1.15, size=7).astype(np.float32)
        v = refl * g[:, None, None]
        for b in range(7):
            dy, dx = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if dy or dx:
                v[b] = np.roll(v[b], shift=(dy, dx), axis=(0, 1))
        # Simulate chip-vs-scene composition drift (e.g. 60% cloud shifts mu up and widens sd)
        sd_mult = rng.uniform(0.75, 1.45, size=7).astype(np.float32)
        mu_shift = rng.uniform(-0.25, 0.45, size=7).astype(np.float32)
        mu_s = mu_sc * g + mu_shift * (sd_sc * g)
        sd_s = np.maximum(sd_sc * g * sd_mult, 1e-4)
        z_stress = np.clip((v - mu_s[:, None, None]) / sd_s[:, None, None], -Z_CLIP, Z_CLIP).astype(np.float32)
        z_stress[:, ~valid] = 0.0

        return z_clean, z_stress, y


@torch.no_grad()
def prepare_iqr_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, lut, q_levels):
    """Fast fully-vectorized GPU batch prep aligned with burnscar_app.py Otsu+IQR."""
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
    if torch.rand(1).item() < 0.65:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item())
            dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

    # 3. Wide per-band radiometric gain (invariance to Esun, TDI, Band-1 drop)
    log_g = (torch.rand(B, C, 1, 1, device=dev) * 2.0 - 1.0) * 0.75
    if torch.rand(1).item() < 0.35:
        drop_b = int(torch.randint(0, C, (1,)).item())
        log_g[:, drop_b] -= torch.rand(B, 1, 1, device=dev) * 0.5
    gain = log_g.exp()
    x_raw = x * gain
    mu_sc_g = mu_sc * gain.view(B, C)
    sd_sc_g = sd_sc * gain.view(B, C)

    # Mild floor clipping only (10% of batches, shallow floor — avoids water->burn collapse)
    if torch.rand(1).item() < 0.10:
        floor_frac = torch.rand(B, C, 1, 1, device=dev) * 0.35
        floor_val = ((mu_sc_g - 1.28 * sd_sc_g).clamp_min(0.0).view(B, C, 1, 1) * floor_frac).clamp_min(1e-4)
        x_raw = torch.maximum(x_raw, floor_val)

    # 4. Vectorized tile-level IQR stats blended with scene stats (alpha in [0, 0.4])
    sub = x_raw[:, :, ::8, ::8].reshape(B, C, -1)
    vsub = valid[:, ::8, ::8].reshape(B, 1, -1)
    sub_masked = sub.masked_fill(~vsub, float("nan"))
    qs = torch.nanquantile(sub_masked, q_levels, dim=2)  # (2, B, C)
    lo_tl, hi_tl = qs[0], qs[1]
    bad = torch.isnan(lo_tl) | torch.isnan(hi_tl) | ((hi_tl - lo_tl) < 1e-4)
    mu_tl = torch.where(bad, mu_sc_g, 0.5 * (lo_tl + hi_tl))
    sd_tl = torch.where(bad, sd_sc_g, ((hi_tl - lo_tl) / 2.563).clamp_min(1e-4))

    alpha = torch.rand(B, 1, device=dev) * 0.40
    mu = (1.0 - alpha) * mu_sc_g + alpha * mu_tl
    sd = ((1.0 - alpha) * sd_sc_g + alpha * sd_tl).clamp_min(1e-4)

    # 5. Chip-composition shift augmentation (simulates 60-75% cloud or coastal Otsu shift)
    # Correlated across bands (like clouds shifting all bands up & widening sd) + small per-band jitter
    if torch.rand(1).item() < 0.75:
        glob_sd = torch.exp((torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 0.35)          # [0.70x, 1.42x]
        band_sd = torch.exp((torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.12)
        glob_mu = (torch.rand(B, 1, device=dev) * 0.85 - 0.30)                          # [-0.30, +0.55] sd
        band_mu = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.15
        mu = mu + (glob_mu + band_mu) * sd
        sd = (sd * glob_sd * band_sd).clamp_min(1e-4)

    z = (x_raw - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)
    noise_sd = torch.rand(B, 1, 1, 1, device=dev) * 0.03
    z = (z + torch.randn_like(z) * noise_sd).clamp(-Z_CLIP, Z_CLIP)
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
    ap.add_argument("--name", default="burnscar_pynas_r2f4_scaleinv_v3")
    ap.add_argument("--epochs", type=int, default=20)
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
    scene_stats = compute_scene_stats_iqr(args.scenes, out_dir / "scene_stats_otsu_iqr.json", dec=4)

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
    q_levels = torch.tensor([P_LO / 100.0, P_HI / 100.0], device=device, dtype=torch.float32)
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

            z, y, logp_t = prepare_iqr_batch(refl_i16, msk_u8, teacher_u8, mu_sc, sd_sc, lut, q_levels)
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
            score = 0.45 * cl["iou"] + 0.55 * st["iou"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in m_obj.state_dict().items()}
                best_info = dict(
                    best_epoch=ep,
                    best_tag=tag,
                    norm="otsu_iqr",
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
