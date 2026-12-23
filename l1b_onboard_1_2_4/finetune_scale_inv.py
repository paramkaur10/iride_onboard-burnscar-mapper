"""Tier 2 v4 (2-GPU + best-epoch live saving): joint-pixel p10-p90 standardisation
for burnscar_pynas_r2f4, with calibrated teacher distillation, balanced chip-composition
drift, DN=1 clipping simulation, EMA weights, true FP16 validation, best-epoch saving,
and Myriad X FP16 IR export.

Run from repository root:
    python l1b_onboard_1_2_4/finetune_scale_inv.py --epochs 35 --batch 128
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
if (ROOT / "pyqnas/src").exists():
    sys.path.insert(0, str(ROOT / "pyqnas/src"))

from burnscar import dataset as D  # noqa: E402
from burnscar import labels as L  # noqa: E402
from burnscar import pool as P  # noqa: E402
from burnscar.train import Confusion, SegLoss, amp_settings, autocast, warmup_cosine  # noqa: E402

Z_MIN, Z_MAX = -5.0, 8.0
P_LO, P_HI = 10.0, 90.0


def joint_p10_p90(arr, valid):
    """arr: (7, H, W) float32, valid: (H, W) bool -> (mu[7], sd[7]).
    Strict '>' drops any DN=1 clipped pileup; shared mask preserves inter-band ratios."""
    lo = np.zeros(7, dtype=np.float32)
    hi = np.zeros(7, dtype=np.float32)
    for b in range(7):
        v = arr[b][valid]
        v = v[np.isfinite(v)]
        if v.size < 64:
            return np.zeros(7, np.float32), np.ones(7, np.float32)
        lo[b], hi[b] = np.percentile(v, [P_LO, P_HI])

    joint = valid.copy()
    for b in range(7):
        joint &= (arr[b] > lo[b]) & (arr[b] < hi[b])

    use_joint = int(joint.sum()) >= 512
    mu = np.zeros(7, dtype=np.float32)
    sd = np.ones(7, dtype=np.float32)
    for b in range(7):
        m = joint if use_joint else (valid & (arr[b] > lo[b]) & (arr[b] < hi[b]))
        t = arr[b][m]
        if t.size < 32:
            t = arr[b][valid]
        t = t[np.isfinite(t)]
        if t.size >= 16:
            mu[b] = float(t.mean())
            sd[b] = max(float(t.std()), 1e-4)
    return mu, sd


def compute_scene_stats(scenes_csv, cache_path, dec=4):
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
        return {k: (np.array(v["mu"], np.float32), np.array(v["sd"], np.float32)) for k, v in raw.items()}

    import rasterio
    from rasterio.enums import Resampling

    df = pd.read_csv(scenes_csv)
    stats = {}
    t0 = time.time()
    print(f"Computing full-scene joint p{int(P_LO)}-p{int(P_HI)} stats for {len(df)} scenes (dec={dec})...", flush=True)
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
        mu, sd = joint_p10_p90(img, valid)
        stats[r.scene] = {"mu": mu.tolist(), "sd": sd.tolist()}
        if idx % 50 == 0 or idx == len(df):
            print(f"  {idx}/{len(df)} scenes ({time.time() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(stats, indent=1))
    return {k: (np.array(v["mu"], np.float32), np.array(v["sd"], np.float32)) for k, v in stats.items()}


class PoolTrainDataset(Dataset):
    def __init__(self, prefix, scene_stats):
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


class ValDataset(Dataset):
    def __init__(self, scenes_df, windows_df, scene_stats, pool_val_prefix=None, max_windows=None):
        self.scene_stats = scene_stats
        self.use_pool = pool_val_prefix is not None and Path(f"{pool_val_prefix}_refl.npy").exists()
        if self.use_pool:
            s = P.open_set(pool_val_prefix, teacher=False)
            self.refl, self.mask, self.win = s["refl"], s["mask"], s["windows"]
            self.indices = (
                np.linspace(0, len(self.win) - 1, max_windows).astype(int)
                if (max_windows and len(self.win) > max_windows)
                else np.arange(len(self.win))
            )
        else:
            if max_windows and len(windows_df) > max_windows:
                windows_df = windows_df.iloc[np.linspace(0, len(windows_df) - 1, max_windows).astype(int)].reset_index(drop=True)
            dummy_norm = {"mean": [0.0] * 7, "std": [1.0] * 7, "clip": 10.0}
            self.fw = D.FixedWindows(windows_df, scenes_df, dummy_norm, size=256)
            self.win = windows_df

        all_mu = np.median([v[0] for v in scene_stats.values()], axis=0)
        all_sd = np.median([v[1] for v in scene_stats.values()], axis=0)
        self.fallback = (all_mu, all_sd)

    def __len__(self):
        return len(self.indices) if self.use_pool else len(self.fw)

    def __getitem__(self, i):
        if self.use_pool:
            j = int(self.indices[i])
            refl = P.decode_refl(np.array(self.refl[j], copy=True))
            msk = np.array(self.mask[j], copy=True)
            sc = self.win.iloc[j]["scene"]
            y = L.to_train_ids(msk).astype(np.int64)
        else:
            _, y, refl, msk = self.fw.get(i, with_refl=True)
            sc = self.fw.info(i)["scene"]
        mu, sd = self.scene_stats.get(sc, self.fallback)
        z = np.clip((refl - mu[:, None, None]) / sd[:, None, None], Z_MIN, Z_MAX).astype(np.float32)
        z[:, msk == L.NODATA] = 0.0
        return z, y


def gpu_prepare_batch(refl_i16, msk_u8, teacher_u8, mu, sd, lut):
    """Balanced composition-drift + DN=1 clipping simulation + L1B residual shift on GPU."""
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    x = refl_i16.float() / P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == L.NODATA
    has_t = teacher_u8.ndim == 4

    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x, y, nodata = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2)), torch.rot90(nodata, k, (1, 2))
        if has_t:
            teacher_u8 = torch.rot90(teacher_u8, k, (2, 3))
    if torch.rand(1).item() < 0.5:
        x, y, nodata = x.flip(-1), y.flip(-1), nodata.flip(-1)
        if has_t:
            teacher_u8 = teacher_u8.flip(-1)
    if torch.rand(1).item() < 0.5:
        x, y, nodata = x.flip(-2), y.flip(-2), nodata.flip(-2)
        if has_t:
            teacher_u8 = teacher_u8.flip(-2)

    if torch.rand(1).item() < 0.5:
        for b in range(C):
            dy = int(torch.randint(-1, 2, (1,)).item())
            dx = int(torch.randint(-1, 2, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))

    z = (x - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)

    log_s = (torch.rand(B, C, 1, 1, device=dev) * 2.0 - 1.0) * 0.35
    shift = (torch.rand(B, C, 1, 1, device=dev) * 2.0 - 1.0) * 0.45
    z = z * log_s.exp() + shift

    clip_mask = torch.rand(B, 1, 1, 1, device=dev) < 0.25
    if clip_mask.any():
        floor = -1.8 + 0.8 * torch.rand(B, C, 1, 1, device=dev)
        z = torch.where(clip_mask, torch.maximum(z, floor), z)

    noise_sd = torch.rand(B, 1, 1, 1, device=dev) * 0.05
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


def load_base_model(ckpt_path, device):
    from pynas import runner

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hits = sorted(Path("models/pynas").rglob(ckpt["run"]))
    if not hits:
        raise FileNotFoundError(f"Could not find pynas run folder {ckpt['run']!r} under models/pynas")
    net = runner.load_result(hits[0], device="cpu")
    net.load_state_dict(ckpt["state"], strict=True)
    print(f"Loaded base model {ckpt['model']} from {ckpt_path} (run {hits[0]})", flush=True)
    return net.to(device), ckpt


@torch.no_grad()
def evaluate_fp16(model, loader, device):
    m16 = copy.deepcopy(model).to(device).half().eval()
    cm = Confusion()
    for x, y in loader:
        x = x.to(device, non_blocking=True).half()
        y = y.to(device, non_blocking=True)
        cm.add(m16(x).float().argmax(1), y)
    return cm


def save_checkpoint_and_ir(state_dict, ckpt_meta, out_dir, name, epoch, tag, iou, export_ir=True):
    model_dir = Path(out_dir) / name
    model_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu().float() for k, v in state_dict.items()}

    pt_path = model_dir / f"{name}.pt"
    torch.save(
        dict(
            state=cpu_state,
            model=ckpt_meta["model"],
            run=ckpt_meta["run"],
            seed=ckpt_meta["seed"],
            best_epoch=epoch,
            best_tag=tag,
            best_val_fp16_iou=float(iou),
        ),
        pt_path,
    )
    mi = {
        "version": "tier2_v4_joint_p10_p90",
        "standardisation": "joint_p10_p90",
        "z_clip": [Z_MIN, Z_MAX],
        "p_lo": P_LO,
        "p_hi": P_HI,
        "best_epoch": epoch,
        "best_tag": tag,
        "best_val_fp16_iou": round(float(iou), 4),
    }
    (model_dir / "model_input_tier2.json").write_text(json.dumps(mi, indent=2))

    if export_ir:
        from pynas import runner

        hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
        net_cpu = runner.load_result(hits[0], device="cpu")
        net_cpu.load_state_dict(cpu_state, strict=True)
        net_cpu.eval()

        x = torch.randn(1, 7, 256, 256, dtype=torch.float32)
        onnx_path = model_dir / f"{name}.onnx"
        xml_path = model_dir / f"{name}.xml"
        torch.onnx.export(
            net_cpu, x, str(onnx_path),
            dynamo=False,
            input_names=["input"], output_names=["output"],
            opset_version=13, do_constant_folding=True,
        )
        ov_model = ov.convert_model(str(onnx_path), input=[("input", [1, 7, 256, 256])])
        ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="models/onboard/burnscar_pynas_r2f4/burnscar_pynas_r2f4.pt")
    ap.add_argument("--pool", default="data/pool_v2/train")
    ap.add_argument("--pool-val", default=None)
    ap.add_argument("--scenes", default="data/tables/scenes.csv")
    ap.add_argument("--val-windows", default="data/tables/windows_val.csv")
    ap.add_argument("--out", default="models/onboard_tier2")
    ap.add_argument("--name", default="burnscar_pynas_r2f4_scaleinv")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--kd-weight", type=float, default=0.7)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--val-max", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    n_gpus = torch.cuda.device_count()
    device = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_stats = compute_scene_stats(a.scenes, out_dir / "scene_stats_joint_p10_p90.json", dec=4)

    val_prefix = a.pool_val
    if val_prefix is None:
        for cand in ("data/pool_v2/heo_val", "data/pool_v2/val"):
            if Path(f"{cand}_refl.npy").exists():
                val_prefix = cand
                break

    train_ds = PoolTrainDataset(a.pool, scene_stats)
    val_ds = ValDataset(pd.read_csv(a.scenes), pd.read_csv(a.val_windows), scene_stats, val_prefix, a.val_max)
    print(f"GPUs: {n_gpus} | Train windows: {len(train_ds):,} | Val windows: {len(val_ds):,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)

    base_model, ckpt_meta = load_base_model(a.ckpt, device)
    model = nn.DataParallel(base_model) if n_gpus > 1 else base_model
    ema_model = copy.deepcopy(base_model).eval()
    lut = torch.as_tensor(L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)

    loss_fn = SegLoss(dice_weight=1.0).to(device)
    opt = torch.optim.AdamW(base_model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = warmup_cosine(opt, warmup_steps=len(train_loader), total_steps=a.epochs * len(train_loader), floor=0.02)
    amp_dtype, scaler = amp_settings(device)

    best_iou = -1.0
    t_start = time.time()

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_loss, n_b, t0 = 0.0, 0, time.time()
        for refl_i16, msk_u8, teacher_u8, mu, sd in train_loader:
            refl_i16 = refl_i16.to(device, non_blocking=True)
            msk_u8 = msk_u8.to(device, non_blocking=True)
            teacher_u8 = teacher_u8.to(device, non_blocking=True)
            mu = mu.to(device, non_blocking=True)
            sd = sd.to(device, non_blocking=True)

            z, y, logp_t = gpu_prepare_batch(refl_i16, msk_u8, teacher_u8, mu, sd, lut)
            with autocast(device, amp_dtype):
                logits = model(z)
            loss = loss_fn(logits, y)
            valid = y >= 0
            if logp_t is not None and a.kd_weight > 0 and valid.any():
                kl_t = F.kl_div(F.log_softmax(logits.float(), dim=1), logp_t, log_target=True, reduction="none").sum(1)
                loss = loss + a.kd_weight * kl_t[valid].mean()

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                opt.step()
            sched.step()
            update_ema(ema_model, base_model, a.ema_decay)
            tot_loss += float(loss.detach())
            n_b += 1

        fr_live = evaluate_fp16(base_model, val_loader, device).fresh()
        fr_ema = evaluate_fp16(ema_model, val_loader, device).fresh()
        mark = ""
        for tag, m_obj, fr in (("live", base_model, fr_live), ("ema", ema_model, fr_ema)):
            if fr["iou"] > best_iou:
                best_iou = fr["iou"]
                save_checkpoint_and_ir(m_obj.state_dict(), ckpt_meta, out_dir, a.name, ep, tag, best_iou, export_ir=True)
                mark = f" *SAVED_BEST({tag})*"
        print(
            f"ep {ep:02d}/{a.epochs} | loss {tot_loss/n_b:.4f} | "
            f"live_fp16 {fr_live['iou']:.4f} (P {fr_live['precision']:.3f} R {fr_live['recall']:.3f}) | "
            f"ema_fp16 {fr_ema['iou']:.4f} | lr {opt.param_groups[0]['lr']:.2e} | {time.time()-t0:.1f}s{mark}",
            flush=True,
        )

    print(f"\nDone in {(time.time() - t_start)/60:.1f} min. Best val_fp16 fresh IoU: {best_iou:.4f}", flush=True)


if __name__ == "__main__":
    main()
