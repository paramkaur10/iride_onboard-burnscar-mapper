"""GRSL Reviewer 2 Quantitative Audit (Part 1 — Read-Only):
  1. Unified Tier 1 Table I: score v3, v4_toa, and v4.1 on BOTH Severe & Gentle Rayleigh suites
     (reporting fresh-only IoU, total burn IoU, cloud IoU, and haze FPR).
  2. Tier 2 Spatial Block Bootstrap (256x256 blocks, B=2000): 95% CIs, paired p-values vs v3,
     valid scene megapixels, and pre-fire FP % of valid area across all 6 Serco L1B scenes.
  3. Collision-free Tier 3 Loom v1 audit across ALL chips + v3 -> v4_toa cloud-loss confusion matrix.
"""
import glob, importlib.util, inspect, math, os, sys
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

import l1b_l1c_test as lt
from pynas import runner

def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m_strong = load_mod("m_strong", "tools/train_scaleinv_v4_l1b_toa.py")
m_gentle = load_mod("m_gentle", "tools/train_scaleinv_v4_1_ablation.py")

def find_val_cls(mod):
    if hasattr(mod, "TriValDataset"):
        return mod.TriValDataset
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if issubclass(obj, Dataset) and obj is not Dataset and "val" in obj.__name__.lower():
            return obj
    raise RuntimeError(f"No Val Dataset class found in {mod.__name__}")

def load_ckpt_model(folder: str, device: torch.device):
    pts = sorted(Path(folder).glob("*.pt"))
    assert pts, f"No .pt in {folder}"
    ckpt = torch.load(pts[0], map_location="cpu", weights_only=False)
    hits = sorted(Path("models/pynas").rglob(ckpt["run"]))
    net = runner.load_result(hits[0], device="cpu")
    net.load_state_dict(ckpt["state"], strict=True)
    return net.to(device).eval()

@torch.no_grad()
def eval_suite(model, loader, device, amp_dtype):
    # Track fresh-only IoU (class 1) AND total burn IoU (classes 1|2) for clean, l1b, haze
    stats = {k: {"fi": 0, "fu": 0, "bi": 0, "bu": 0} for k in ("clean", "l1b", "haze")}
    haze_fp = haze_nb = 0
    for batch in loader:
        z_c, z_l, z_h, y = batch[0], batch[1], batch[2], batch[3]
        y = y.to(device, non_blocking=True)
        valid = y >= 0
        gt_f = valid & (y == 1)
        gt_b = valid & ((y == 1) | (y == 2))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = {
                "clean": model(z_c.to(device, non_blocking=True)).float().argmax(1),
                "l1b":   model(z_l.to(device, non_blocking=True)).float().argmax(1),
                "haze":  model(z_h.to(device, non_blocking=True)).float().argmax(1),
            }
        for k, pr in preds.items():
            pr_f = valid & (pr == 1)
            pr_b = valid & ((pr == 1) | (pr == 2))
            stats[k]["fi"] += int((gt_f & pr_f).sum().item())
            stats[k]["fu"] += int((gt_f | pr_f).sum().item())
            stats[k]["bi"] += int((gt_b & pr_b).sum().item())
            stats[k]["bu"] += int((gt_b | pr_b).sum().item())
        nonburn = valid & ~gt_b
        pr_bh = valid & ((preds["haze"] == 1) | (preds["haze"] == 2))
        haze_fp += int((pr_bh & nonburn).sum().item())
        haze_nb += int(nonburn.sum().item())
    out = {}
    for k in ("clean", "l1b", "haze"):
        out[f"{k}_f"] = stats[k]["fi"] / max(1, stats[k]["fu"])
        out[f"{k}_b"] = stats[k]["bi"] / max(1, stats[k]["bu"])
    out["fpr"] = 100.0 * haze_fp / max(1, haze_nb)
    return out

# ==============================================================================
# 1. UNIFIED TIER 1 EVALUATION (ALL 3 MODELS x BOTH SUITES)
# ==============================================================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))

models = {
    "M-Base (v3)":           load_ckpt_model("models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3", device),
    "M-Phys-Strong (v4toa)": load_ckpt_model("models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v4_toa", device),
    "M-Phys-Gentle (v4.1)":  load_ckpt_model("models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v4_1", device),
}

suites = [
    ("Severe",          find_val_cls(m_strong)("data/pool_v2/heo_val", scene_stats, max_windows=600)),
    ("Gentle-Rayleigh", find_val_cls(m_gentle)("data/pool_v2/heo_val", scene_stats, max_windows=600)),
]

print("=== 1. UNIFIED TIER 1 BENCHMARK (ALL 3 MODELS ON BOTH SUITES, N=473) ===")
print(f"{'Suite':16s} {'Model':22s} | {'Cln(f)':>7s} {'L1B(f)':>7s} {'Haz(f)':>7s} | {'Cln(tot)':>8s} {'L1B(tot)':>8s} {'Haz(tot)':>8s} | {'HazeFP%':>7s}")
print("-" * 106)
for sname, ds in suites:
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    for mname, net in models.items():
        r = eval_suite(net, loader, device, amp_dtype)
        print(
            f"{sname:16s} {mname:22s} | "
            f"{r['clean_f']:7.4f} {r['l1b_f']:7.4f} {r['haze_f']:7.4f} | "
            f"{r['clean_b']:8.4f} {r['l1b_b']:8.4f} {r['haze_b']:8.4f} | "
            f"{r['fpr']:6.3f}%"
        )

# ==============================================================================
# 2. TIER 2 SPATIAL BLOCK BOOTSTRAP (256x256, B=2000) + VALID AREA & FP%
# ==============================================================================
print("\n=== 2. TIER 2 SERCO GROUND L1B: SPATIAL BLOCK BOOTSTRAP (256x256, B=2000) & SCENE SCALE ===")
refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dirs = sorted(glob.glob("results/serco_130_vs_140/l1b/*"))

def find_map(dirpath: str, scene: str):
    hits = sorted(Path(dirpath).glob(f"*{scene}*classes.tif"))
    return hits[0] if hits else None

def block_bootstrap(b3, b4, b41, ref, block=256, B=2000, seed=42):
    H, W = ref.shape
    rows_b = range(0, H, block)
    cols_b = range(0, W, block)
    i3_l, u3_l, i4_l, u4_l, i41_l, u41_l = [], [], [], [], [], []
    for r0 in rows_b:
        for c0 in cols_b:
            rf = ref[r0:r0+block, c0:c0+block]
            m3 = b3[r0:r0+block, c0:c0+block]
            m4 = b4[r0:r0+block, c0:c0+block]
            m41 = b41[r0:r0+block, c0:c0+block]
            if not (rf.any() or m3.any() or m4.any() or m41.any()):
                continue
            i3_l.append(int((m3 & rf).sum()));   u3_l.append(int((m3 | rf).sum()))
            i4_l.append(int((m4 & rf).sum()));   u4_l.append(int((m4 | rf).sum()))
            i41_l.append(int((m41 & rf).sum())); u41_l.append(int((m41 | rf).sum()))
    n_blk = len(i3_l)
    if n_blk == 0:
        return None
    i3 = np.array(i3_l, np.float64); u3 = np.array(u3_l, np.float64)
    i4 = np.array(i4_l, np.float64); u4 = np.array(u4_l, np.float64)
    i41 = np.array(i41_l, np.float64); u41 = np.array(u41_l, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(B, n_blk))
    s3  = i3[idx].sum(1)  / np.maximum(1.0, u3[idx].sum(1))
    s4  = i4[idx].sum(1)  / np.maximum(1.0, u4[idx].sum(1))
    s41 = i41[idx].sum(1) / np.maximum(1.0, u41[idx].sum(1))
    d4  = s4 - s3
    d41 = s41 - s3
    p4  = min(1.0, 2.0 * min(float((d4 >= 0).mean()), float((d4 <= 0).mean())))
    p41 = min(1.0, 2.0 * min(float((d41 >= 0).mean()), float((d41 <= 0).mean())))
    return dict(
        n_blk=n_blk,
        v3_ci=np.percentile(s3, [2.5, 97.5]),
        v4_ci=np.percentile(s4, [2.5, 97.5]),
        v41_ci=np.percentile(s41, [2.5, 97.5]),
        d4_ci=np.percentile(d4, [2.5, 97.5]), p4=p4,
        d41_ci=np.percentile(d41, [2.5, 97.5]), p41=p41,
    )

for l1b_dir in l1b_dirs:
    scene = os.path.basename(l1b_dir)
    xmls = glob.glob(os.path.join(l1b_dir, "*.xml"))
    if not xmls:
        continue
    rpc = lt.metadata(xmls[0]).get("rpc")
    if not rpc:
        continue
    f3  = find_map("results/serco_130_vs_140/run_v140", scene)
    f4  = find_map("results/v4_toa_eval/serco_v4", scene)
    f41 = find_map("results/v4_1_eval/serco_v4_1", scene)
    if not (f3 and f4 and f41):
        print(f"SKIP {scene}: missing map")
        continue
    a3  = rasterio.open(f3).read(1)
    a4  = rasterio.open(f4).read(1)
    a41 = rasterio.open(f41).read(1)
    valid_full = int((a3 != 255).sum())
    full_burn = [int(np.isin(a, (1, 2)).sum()) for a in (a3, a4, a41)]
    lat0, lon0 = rpc["LatOffset"], rpc["LonOffset"]
    for ref_p in refs:
        with rasterio.open(ref_p) as rds:
            b = rds.bounds
            if not (b.left - 0.15 <= lon0 <= b.right + 0.15 and b.bottom - 0.15 <= lat0 <= b.top + 0.15):
                continue
            ref_mask = (rds.read(1) == 1.0)
            H, W, T, crs = rds.height, rds.width, rds.transform, rds.crs
            pad = int(math.ceil(0.0025 / abs(T.a)))
            T_pad = T * Affine.translation(-pad, -pad)
            Hp, Wp = H + 2 * pad, W + 2 * pad
            ref_pad = np.zeros((Hp, Wp), dtype=bool)
            ref_pad[pad:pad + H, pad:pad + W] = ref_mask
            best = None
            for axes in ("row=sample", "row=line"):
                rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
                if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5:
                    continue
                w3  = lt.warp(a3, rows, cols, order=0, fill=255)
                w4  = lt.warp(a4, rows, cols, order=0, fill=255)
                w41 = lt.warp(a41, rows, cols, order=0, fill=255)
                b3, b4, b41 = np.isin(w3, (1, 2)), np.isin(w4, (1, 2)), np.isin(w41, (1, 2))
                i3  = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
                i4  = (b4 & ref_pad).sum() / max(1, (b4 | ref_pad).sum())
                i41 = (b41 & ref_pad).sum() / max(1, (b41 | ref_pad).sum())
                if best is None or max(i3, i4, i41) > max(best[0], best[1], best[2]):
                    best = (i3, i4, i41, b3, b4, b41, w3, ref_pad)
            if best:
                i3, i4, i41, b3, b4, b41, w3, ref_pad = best
                roi_valid = int((w3 != 255).sum())
                rname = os.path.basename(ref_p).replace("IRIDE-S_S4-08-03_", "").replace(".tif", "")
                print(f"\nScene: {scene[:36]} | Ref: {rname}")
                print(f"  Full scene valid: {valid_full/1e6:.2f} MP | ROI valid: {roi_valid/1e6:.2f} MP | Ref burn px: {int(ref_pad.sum()):,}")
                print(f"  Full-scene burn px (v3 / v4toa / v4.1): {full_burn[0]:,} ({100*full_burn[0]/valid_full:.3f}%) / {full_burn[1]:,} ({100*full_burn[1]/valid_full:.3f}%) / {full_burn[2]:,} ({100*full_burn[2]/valid_full:.3f}%)")
                print(f"  ROI burn px        (v3 / v4toa / v4.1): {int(b3.sum()):,} ({100*b3.sum()/roi_valid:.3f}%) / {int(b4.sum()):,} ({100*b4.sum()/roi_valid:.3f}%) / {int(b41.sum()):,} ({100*b41.sum()/roi_valid:.3f}%)")
                bs = block_bootstrap(b3, b4, b41, ref_pad)
                if bs and i3 > 0.05:
                    print(f"  IoU (B=2000, {bs['n_blk']} active 256x256 blocks):")
                    print(f"    v3    : {i3:.4f} [95% CI: {bs['v3_ci'][0]:.4f}, {bs['v3_ci'][1]:.4f}]")
                    print(f"    v4_toa: {i4:.4f} [95% CI: {bs['v4_ci'][0]:.4f}, {bs['v4_ci'][1]:.4f}] | Delta={i4-i3:+.4f} CI[{bs['d4_ci'][0]:+.4f}, {bs['d4_ci'][1]:+.4f}] p={bs['p4']:.4f}")
                    print(f"    v4.1  : {i41:.4f} [95% CI: {bs['v41_ci'][0]:.4f}, {bs['v41_ci'][1]:.4f}] | Delta={i41-i3:+.4f} CI[{bs['d41_ci'][0]:+.4f}, {bs['d41_ci'][1]:+.4f}] p={bs['p41']:.4f}")

# ==============================================================================
# 3. COLLISION-FREE TIER 3 LOOM v1 AUDIT (ALL CHIPS) + CLOUD TRANSITION MATRIX
# ==============================================================================
print("\n=== 3. COLLISION-FREE TIER 3 LOOM v1 AUDIT (ALL CHIPS) ===")
def index_loom(dirpath: str):
    out = {}
    for p in sorted(Path(dirpath).glob("*_classes.tif")):
        # Strip leading run_id prefix (before first _IMH) and trailing _classes.tif
        idx = p.name.find("IMH")
        key = p.name[idx:].replace("_classes.tif", "") if idx >= 0 else p.stem
        out[key] = p
    return out

m3  = index_loom("results/v4_toa_eval/loom_v3")
m4  = index_loom("results/v4_toa_eval/loom_v4")
m41 = index_loom("results/v4_1_eval/loom_v4_1")
all_keys = sorted(set(m3) | set(m4) | set(m41))
print(f"Found {len(all_keys)} unique Loom chip maps:")
print(f"{'Full Product Key':46s} | {'MP':>5s} | {'v3/v4/v41 Fresh%':>22s} | {'v3/v4/v41 TotB%':>22s} | {'v3/v4/v41 Cld%':>20s} | {'v3/v4/v41 Wat%':>20s}")
print("-" * 148)
cls_names = ["clear", "fresh", "old", "cloud", "shadow", "water"]
for k in all_keys:
    if not (k in m3 and k in m4 and k in m41):
        print(f"PARTIAL {k}: v3={k in m3} v4={k in m4} v41={k in m41}")
        continue
    arrs = [rasterio.open(d[k]).read(1) for d in (m3, m4, m41)]
    vals = [(a != 255) for a in arrs]
    ns   = [max(1, int(v.sum())) for v in vals]
    def p(i, c): return 100.0 * float(((arrs[i] == c) & vals[i]).sum()) / ns[i]
    def pb(i):   return 100.0 * float((np.isin(arrs[i], (1, 2)) & vals[i]).sum()) / ns[i]
    print(
        f"{k[:46]:46s} | {ns[0]/1e6:5.2f} | "
        f"{p(0,1):6.3f}/{p(1,1):6.3f}/{p(2,1):6.3f}% | "
        f"{pb(0):6.3f}/{pb(1):6.3f}/{pb(2):6.3f}% | "
        f"{p(0,3):5.2f}/{p(1,3):5.2f}/{p(2,3):5.2f}% | "
        f"{p(0,5):5.2f}/{p(1,5):5.2f}/{p(2,5):5.2f}%"
    )
    # If heavy cloud chip (>25% cloud in v3), print exact v3->v4_toa cloud-loss transition breakdown
    if p(0, 3) > 25.0:
        both_v = vals[0] & vals[1]
        v3_cld = both_v & (arrs[0] == 3)
        lost   = v3_cld & (arrs[1] != 3)
        if lost.any():
            parts = [f"{cls_names[c]}={100.0*(arrs[1][lost]==c).mean():.1f}%" for c in range(6)]
            print(f"    -> Cloud pixels dropped by v4_toa ({int(lost.sum()):,} px, {100.0*lost.sum()/max(1,v3_cld.sum()):.1f}% of v3 cloud) reassigned to: " + ", ".join(parts))
        gained_fresh = both_v & (arrs[0] != 1) & (arrs[1] == 1)
        if gained_fresh.any():
            parts2 = [f"{cls_names[c]}={100.0*(arrs[0][gained_fresh]==c).mean():.1f}%" for c in range(6)]
            print(f"    -> NEW fresh-burn px added by v4_toa ({int(gained_fresh.sum()):,} px) came from v3 classes: " + ", ".join(parts2))
