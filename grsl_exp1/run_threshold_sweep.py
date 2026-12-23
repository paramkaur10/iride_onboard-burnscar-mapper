#!/usr/bin/env python3
import argparse, json, re
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, shift as ndi_shift
import tifffile

try:
    from openvino.runtime import Core
except ImportError:
    from openvino import Core

THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]


def discover_loom_chips(root: Path):
    by_group = {}
    for p in sorted(root.rglob("chip-*_band-*.tif")):
        m = re.search(r"(chip-\d+)_band-(\d+)\.tif$", p.name)
        if not m:
            continue
        cid, b = m.group(1), int(m.group(2))
        if 1 <= b <= 7:
            rel = str(p.parent.relative_to(root))
            key = f"{rel}/{cid}" if rel != "." else cid
            by_group.setdefault(key, {})[b] = p
    chips = []
    for key, bmap in sorted(by_group.items()):
        if len(bmap) == 7:
            arr = np.stack([tifffile.imread(bmap[b]).astype(np.float32) for b in range(1, 8)], axis=0)
            chips.append((key, arr))
    return chips


def fft_register(stack: np.ndarray, ref_idx: int = 2, max_shift: int = 35):
    ref = stack[ref_idx]
    h, w = ref.shape
    cy, cx = h // 2, w // 2
    s = min(512, h // 2, w // 2)
    r_win = ref[cy - s:cy + s, cx - s:cx + s]
    r_win = r_win - r_win.mean()
    F_ref = np.fft.fft2(r_win)
    out = stack.copy()
    shifts = {}
    for b in range(stack.shape[0]):
        if b == ref_idx:
            shifts[b] = (0.0, 0.0)
            continue
        mov = stack[b, cy - s:cy + s, cx - s:cx + s]
        mov = mov - mov.mean()
        R = F_ref * np.conj(np.fft.fft2(mov))
        R /= (np.abs(R) + 1e-8)
        cc = np.abs(np.fft.ifft2(R))
        py, px = np.unravel_index(np.argmax(cc), cc.shape)
        dy = py if py < cc.shape[0] // 2 else py - cc.shape[0]
        dx = px if px < cc.shape[1] // 2 else px - cc.shape[1]
        if abs(dy) <= max_shift and abs(dx) <= max_shift and (dy != 0 or dx != 0):
            out[b] = ndi_shift(stack[b], shift=(dy, dx), order=1, mode="nearest")
            shifts[b] = (float(dy), float(dx))
        else:
            shifts[b] = (0.0, 0.0)
    return out, shifts


def otsu_iqr_normalize(stack: np.ndarray, nir_idx: int = 6):
    valid = np.all(stack > 0, axis=0)
    nir = stack[nir_idx][valid]
    land_mask = valid.copy()
    eta = 0.0
    if nir.size > 1000:
        lo, hi = np.percentile(nir, [1, 99])
        if hi > lo:
            hist, edges = np.histogram(np.clip(nir, lo, hi), bins=256, range=(lo, hi))
            p = hist.astype(np.float64) / hist.sum()
            centers = 0.5 * (edges[:-1] + edges[1:])
            w0 = np.cumsum(p)
            w1 = 1.0 - w0
            mu_t = np.sum(p * centers)
            mu0 = np.cumsum(p * centers) / np.maximum(w0, 1e-12)
            mu1 = (mu_t - np.cumsum(p * centers)) / np.maximum(w1, 1e-12)
            var_b = w0 * w1 * (mu0 - mu1) ** 2
            var_t = np.sum(p * (centers - mu_t) ** 2)
            best_i = int(np.argmax(var_b))
            eta = float(var_b[best_i] / (var_t + 1e-12))
            if eta >= 0.70:
                cand = valid & (stack[nir_idx] >= centers[best_i])
                if cand.sum() > 1000:
                    land_mask = cand

    norm = np.zeros_like(stack, dtype=np.float32)
    for c in range(stack.shape[0]):
        vals = stack[c][land_mask]
        if vals.size < 10:
            vals = stack[c][valid]
        p10, p90 = np.percentile(vals, [10, 90])
        mu = 0.5 * (p10 + p90)
        sigma = max((p90 - p10) / 2.563, 1e-6)
        norm[c] = np.clip((stack[c] - mu) / sigma, -5.0, 5.0)
    return norm, valid, eta


def infer_probabilities(compiled_model, norm: np.ndarray, valid: np.ndarray, stride: int = 224):
    _, H, W = norm.shape
    out_layer = compiled_model.output(0)
    C = out_layer.shape[1]
    prob_sum = np.zeros((C, H, W), dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)
    h1d = np.hanning(256).astype(np.float32)
    w2d = np.outer(h1d, h1d) + 1e-4

    ys = list(range(0, max(1, H - 256 + 1), stride))
    if ys[-1] != H - 256:
        ys.append(H - 256)
    xs = list(range(0, max(1, W - 256 + 1), stride))
    if xs[-1] != W - 256:
        xs.append(W - 256)

    for y in ys:
        for x in xs:
            if not valid[y:y + 256, x:x + 256].any():
                continue
            patch = norm[None, :, y:y + 256, x:x + 256]
            logits = compiled_model([patch])[out_layer][0]
            if logits.min() < -1e-4 or logits.max() > 1.0001:
                e = np.exp(logits - logits.max(axis=0, keepdims=True))
                probs = e / (e.sum(axis=0, keepdims=True) + 1e-8)
            else:
                probs = logits
            prob_sum[:, y:y + 256, x:x + 256] += probs * w2d
            weight_sum[y:y + 256, x:x + 256] += w2d

    return prob_sum / np.maximum(weight_sum[None, :, :], 1e-6)


def disk_kernel(radius: int):
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def score_thresholds(probs: np.ndarray, valid: np.ndarray, fresh_idx=1, old_idx=2, cloud_idx=3, halo_px=10):
    argmax_cls = np.argmax(probs, axis=0)
    cloud_mask = (argmax_cls == cloud_idx) & valid
    halo = binary_dilation(cloud_mask, structure=disk_kernel(halo_px)) if halo_px > 0 else cloud_mask
    p_fresh = probs[fresh_idx]
    p_old = probs[old_idx]
    p_burn = p_fresh + p_old
    n_valid = int(valid.sum())

    out = {
        "valid_px": n_valid,
        "cloud_pct": round(100.0 * float(cloud_mask.sum()) / max(n_valid, 1), 4),
        "argmax_fresh_pct": round(100.0 * float(((argmax_cls == fresh_idx) & valid & (~halo)).sum()) / max(n_valid, 1), 4),
        "argmax_total_burn_pct": round(100.0 * float((((argmax_cls == fresh_idx) | (argmax_cls == old_idx)) & valid & (~halo)).sum()) / max(n_valid, 1), 4),
        "sweep": {}
    }
    for tau in THRESHOLDS:
        pred_burn = (p_burn >= tau) & valid & (~halo)
        pred_fresh = pred_burn & (p_fresh >= p_old)
        out["sweep"][f"{tau:.2f}"] = {
            "total_burn_px": int(pred_burn.sum()),
            "total_burn_pct": round(100.0 * float(pred_burn.sum()) / max(n_valid, 1), 4),
            "fresh_burn_pct": round(100.0 * float(pred_fresh.sum()) / max(n_valid, 1), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-xml", required=True)
    ap.add_argument("--loom-dir", required=True)
    ap.add_argument("--out-json", default="grsl_exp1/exp1_threshold_sweep.json")
    args = ap.parse_args()

    core = Core()
    compiled = core.compile_model(args.model_xml, "CPU")
    results = {"model_xml": args.model_xml, "loom_chips": {}}

    chips = discover_loom_chips(Path(args.loom_dir))
    print(f"Discovered {len(chips)} Loom v1 chips")
    for cid, stack in chips:
        reg, shifts = fft_register(stack)
        norm, valid, eta = otsu_iqr_normalize(reg)
        probs = infer_probabilities(compiled, norm, valid)
        res = score_thresholds(probs, valid)
        res["otsu_eta"] = round(eta, 4)
        res["shifts"] = {str(k): v for k, v in shifts.items()}
        results["loom_chips"][cid] = res
        cld = res["cloud_pct"]
        amx = res["argmax_total_burn_pct"]
        s50 = res["sweep"]["0.50"]["total_burn_pct"]
        s70 = res["sweep"]["0.70"]["total_burn_pct"]
        s90 = res["sweep"]["0.90"]["total_burn_pct"]
        print(f"  {cid}: cloud={cld}% | argmax={amx}% | tau=0.50:{s50}% | tau=0.70:{s70}% | tau=0.90:{s90}%")

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
