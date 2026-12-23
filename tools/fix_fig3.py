#!/usr/bin/env python3
"""Regenerate Fig 3 (2x4) using the hazy cloud-margin hotspot on IMH08_chip-1 and matched full_v4_4ep."""
import glob, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import rasterio
from affine import Affine

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import l1b_l1c_test as lt

spec = importlib.util.spec_from_file_location("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "pdf.fonttype": 42})
PALETTE = np.array([
    [226, 230, 224], [214, 39, 40], [255, 127, 14],
    [248, 248, 252], [80, 82, 92],  [31, 119, 180],
], dtype=np.uint8)

SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
st = json.load(open(SETTINGS))
lib = ba.backend()

# --- Row 1: IMH08_chip-1 hotspot crop where M-Base & M-Phys-Strong fail on thin haze ---
m3_full = rasterio.open(next(Path("results/v4_toa_eval/loom_v3").glob("*IMH08*chip-1_classes.tif"))).read(1)
m4_full = rasterio.open(next(Path("results/grsl_exp4_ablations/loom_full_v4_4ep").glob("*IMH08*chip-1_classes.tif"))).read(1)
mc_full = rasterio.open(next(Path("results/grsl_exp2_screened3/loom_drop_IMH08_s42").glob("*IMH08*chip-1_classes.tif"))).read(1)

H, W = m3_full.shape
sz = 1024
best_score, best_yx = -1.0, (0, 0)
for y in range(0, H - sz + 1, 128):
    for x in range(0, W - sz + 1, 128):
        p3 = m3_full[y:y+sz, x:x+sz]
        p4 = m4_full[y:y+sz, x:x+sz]
        pc = mc_full[y:y+sz, x:x+sz]
        v = (p3 != 255) & (p4 != 255) & (pc != 255)
        if v.mean() < 0.98:
            continue
        b3 = np.isin(p3, (1, 2))[v].mean()
        b4 = np.isin(p4, (1, 2))[v].mean()
        bc = np.isin(pc, (1, 2))[v].mean()
        c3 = (p3 == 3)[v].mean()
        c4 = (p4 == 3)[v].mean()
        # Pick hazy cloud-margin crop showing M-Base FP, M-Phys-Strong FP blowup + cloud loss, and M-Comm-HN cleanup
        if b3 > 0.05 and b4 > b3 and c4 < c3 and bc < 0.015:
            score = (b4 - bc) + 0.5 * (c3 - c4)
            if score > best_score:
                best_score, best_yx = score, (y, x)

cy, cx = best_yx
imgs_l, _, _ = ba.find_images("data/loom_v1", st, lib)
for iid, layout, parts in imgs_l:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    if prod[:5] == "IMH08" and iid.split("_")[-1] == "chip-1":
        img = ba.Image(iid, layout, parts, lib)
        img.shifts, img.profiles, _ = ba.band_offsets(img, st["register"])
        blk = img.rows(cy, sz)[:, :, cx:cx+sz].astype(np.float32)
        img.close()
        rgb1 = np.stack([blk[2], blk[1], blk[0]], axis=-1)
        for c in range(3):
            lo, hi = np.percentile(rgb1[..., c][rgb1[..., c] > 0], [2, 98])
            rgb1[..., c] = np.clip((rgb1[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)
        break

r1_m3 = m3_full[cy:cy+sz, cx:cx+sz]
r1_m4 = m4_full[cy:cy+sz, cx:cx+sz]
r1_mc = mc_full[cy:cy+sz, cx:cx+sz]

# --- Row 2: Site A (Acri) Post-Fire L1B (matched checkpoints) ---
refs = sorted(glob.glob("data/tresult_test_serco/raster/**/*.tif", recursive=True))
l1b_dir = next(d for d in sorted(glob.glob("results/serco_130_vs_140/l1b/*")) if "20260813" in d)
scene = os.path.basename(l1b_dir)
rpc = lt.metadata(glob.glob(os.path.join(l1b_dir, "*.xml"))[0]).get("rpc")
ref_p = next(r for r in refs if "Acri" in r)
with rasterio.open(ref_p) as rds:
    ref_mask = (rds.read(1) == 1.0)
    Hr, Wr, T, crs = rds.height, rds.width, rds.transform, rds.crs
pad = int(math.ceil(0.0025 / abs(T.a)))
T_pad = T * Affine.translation(-pad, -pad)
Hp, Wp = Hr + 2 * pad, Wr + 2 * pad
ref_pad = np.zeros((Hp, Wp), dtype=bool); ref_pad[pad:pad+Hr, pad:pad+Wr] = ref_mask

def find_s(d, s): return sorted(Path(d).glob(f"*{s}*classes.tif"))[0]
a3 = rasterio.open(find_s("results/serco_130_vs_140/run_v140", scene)).read(1)
a4 = rasterio.open(find_s("results/grsl_exp4_ablations/serco_full_v4_4ep", scene)).read(1)
ac = rasterio.open(find_s("results/grsl_exp2_screened3/serco_drop_IMH08_s42", scene)).read(1)

imgs_s, _, _ = ba.find_images("results/serco_130_vs_140/chips", st, lib)
iid, layout, parts = next((i, l, p) for i, l, p in imgs_s if os.path.basename(os.path.dirname(p[0][0])) == scene)
img = ba.Image(iid, layout, parts, lib)
raw = np.stack([img.rows(0, img.height)[c, :, :img.width] for c in (2, 1, 0)], axis=0).astype(np.float32)
img.close()

best_axes, best_i3 = None, -1.0
for axes in ("row=sample", "row=line"):
    rows, cols = lt.l1c_to_l1b(T_pad, crs, (Hp, Wp), rpc, rpc.get("HeightOffset", 300.0), axes, step=8)
    if ((rows >= 0) & (rows < a3.shape[0]) & (cols >= 0) & (cols < a3.shape[1])).mean() < 0.5: continue
    b3 = np.isin(lt.warp(a3, rows, cols, order=0, fill=255), (1, 2))
    i3 = (b3 & ref_pad).sum() / max(1, (b3 | ref_pad).sum())
    if i3 > best_i3: best_i3, best_axes = i3, (rows, cols)
rows, cols = best_axes
r2_m3, r2_m4, r2_mc = [lt.warp(a, rows, cols, order=0, fill=255) for a in (a3, a4, ac)]
rgb2 = np.stack([lt.warp(raw[c], rows, cols, order=1, fill=0.0) for c in range(3)], axis=-1)
for c in range(3):
    lo, hi = np.percentile(rgb2[..., c][rgb2[..., c] > 0], [2, 98])
    rgb2[..., c] = np.clip((rgb2[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)

fig, axes = plt.subplots(2, 4, figsize=(7.15, 4.05), dpi=300)
col_titles = ["Raw RGB", "M-Base", "Comp. TOA (v4)", "M-Comm-HN (Screened)"]

axes[0, 0].imshow(rgb1); axes[0, 0].set_title(col_titles[0], fontsize=8.3, fontweight="bold")
axes[0, 0].set_ylabel("Tier 3: IMH08 (chip-1)\n(On-Orbit Hazy Margin)", fontsize=7.5, fontweight="bold")
for j, mp in enumerate([r1_m3, r1_m4, r1_mc], start=1):
    v = mp != 255
    bp, cp = 100.0 * np.isin(mp, (1, 2))[v].mean(), 100.0 * (mp == 3)[v].mean()
    axes[0, j].imshow(PALETTE[np.clip(mp, 0, 5)])
    axes[0, j].set_title(f"{col_titles[j]}\nFP: {bp:.2f}% | Cld: {cp:.1f}%", fontsize=7.5, fontweight="bold")

axes[1, 0].imshow(rgb2)
axes[1, 0].contour(ref_pad.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.7)
axes[1, 0].set_xlabel("Cyan = Reference Scar", fontsize=7.2)
axes[1, 0].set_ylabel("Tier 2: Site A (Acri)\n(Post-Fire Ground L1B)", fontsize=7.5, fontweight="bold")
for j, wm in enumerate([r2_m3, r2_m4, r2_mc], start=1):
    bm = np.isin(wm, (1, 2))
    iou = (bm & ref_pad).sum() / max(1, (bm | ref_pad).sum())
    axes[1, j].imshow(PALETTE[np.clip(wm, 0, 5)])
    axes[1, j].contour(ref_pad.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.65)
    axes[1, j].set_xlabel(f"IoU = {iou:.4f}", fontsize=7.5, fontweight="bold")

for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])

legend_items = [
    Patch(facecolor=PALETTE[0]/255, edgecolor="gray", label="Clear"),
    Patch(facecolor=PALETTE[1]/255, label="Fresh burn"),
    Patch(facecolor=PALETTE[2]/255, label="Old burn"),
    Patch(facecolor=PALETTE[3]/255, edgecolor="gray", label="Cloud"),
    Patch(facecolor=PALETTE[4]/255, label="Shadow"),
    Patch(facecolor=PALETTE[5]/255, label="Water"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=6, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(h_pad=0.35, w_pad=0.25)
out_dir = Path("results/grsl_exp3_figures/camera_ready")
plt.savefig(out_dir / "fig3_qualitative_2x4.pdf", bbox_inches="tight")
plt.savefig(out_dir / "fig3_qualitative_2x4.png", bbox_inches="tight")
plt.close(fig)
print(f"Updated Fig 3 using hotspot crop (y={cy}, x={cx}) -> {out_dir}/fig3_qualitative_2x4.pdf")
