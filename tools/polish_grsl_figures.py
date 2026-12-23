#!/usr/bin/env python3
"""Polish IEEE GRSL vector figures (clean paper names, non-overlapping ticks, 2x4 qualitative panel)."""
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

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ba = load_mod("burnscar_app", "argos_app/burnscar_l1b/app/burnscar_app.py")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
})

out_dir = Path("results/grsl_exp3_figures/camera_ready")
out_dir.mkdir(parents=True, exist_ok=True)

exp1_t3 = json.loads(Path("results/grsl_exp1/exp1_exact_threshold_sweep.json").read_text())["tier3_loom"]
exp1_t12 = json.loads(Path("results/grsl_exp1/exp1_tier1_tier2_sweep.json").read_text())

# 1. Polished Fig 1: Pareto Frontier
taus = ["0.30", "0.40", "0.50", "0.60", "0.70", "0.80", "0.90"]
t2_means, t3_haze_fp = [], []
for t in taus:
    acri = next(v["sweep"][t]["roi_iou"] for k, v in exp1_t12["tier2"].items() if "20260813" in k)
    mont = next(v["sweep"][t]["roi_iou"] for k, v in exp1_t12["tier2"].items() if "20260824" in k)
    rica = next(v["sweep"][t]["roi_iou"] for k, v in exp1_t12["tier2"].items() if "20260815" in k)
    t2_means.append(np.mean([acri, mont, rica]))
    t3_haze_fp.append(0.5 * (exp1_t3["IMH06_chip-0"]["sweep"][t]["tot_burn_pct"] + exp1_t3["IMH08_chip-1"]["sweep"][t]["tot_burn_pct"]))

fig, ax = plt.subplots(figsize=(3.55, 2.65), dpi=300)
ax.plot(t3_haze_fp, t2_means, "-o", color="#4C72B0", linewidth=1.5, markersize=4.0, label=r"M-Base threshold sweep ($\tau$)")
for t, x, y in zip(taus, t3_haze_fp, t2_means):
    if t in ("0.50", "0.70", "0.80", "0.90"):
        off = (4, -10) if t != "0.90" else (4, 2)
        ax.annotate(rf"$\tau={t}$", (x, y), textcoords="offset points", xytext=off, fontsize=6.8, color="#2B4C7E")

ax.scatter([0.5 * (0.873 + 0.474)], [np.mean([0.6974, 0.6998, 0.3232])],
           marker="*", s=125, color="#2CA02C", edgecolor="black", linewidth=0.6, zorder=5,
           label="M-Comm-HN (Screened, unseen SC)")
ax.scatter([0.5 * (0.68 + 0.70)], [0.5630], marker="s", s=40, color="#FF7F0E", edgecolor="black", linewidth=0.5, zorder=4,
           label="Synth. Haze-Only (Clear)")
ax.scatter([0.5 * (4.12 + 7.61)], [0.5628], marker="X", s=60, color="#D62728", edgecolor="black", linewidth=0.5, zorder=4,
           label="Synth. Compound TOA (v4)")

ax.annotate("Better", xy=(0.45, 0.581), xytext=(1.35, 0.578),
            arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=1.0),
            fontsize=7, fontweight="bold", color="#2CA02C")
ax.set_xlabel("Tier 3 On-Orbit Hazy-Chip Burn FP (%)")
ax.set_ylabel("Tier 2 Post-Fire L1B Mean IoU")
ax.set_xlim(0.2, 6.35); ax.set_ylim(0.512, 0.586)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.7)
plt.tight_layout()
plt.savefig(out_dir / "fig1_pareto_frontier.pdf", bbox_inches="tight")
plt.savefig(out_dir / "fig1_pareto_frontier.png", bbox_inches="tight")
plt.close(fig)

# 2. Polished Fig 2: Synthetic-Proxy Inversion
labels = ["Noise\nonly", "Blur\nonly", "Haze\n(clear)", "Haze\n(cloud)", "Comp.\nTOA", "Comp.+\nCirrus", "M-Comm-\nHN"]
t1_haze = [0.2894, 0.2634, 0.2836, 0.2150, 0.3441, 0.2559, 0.2134]
t3_fp   = [2.61,   1.075,  0.69,   0.53,   5.865,  5.865,  0.6735]
colors  = ["#7F7F7F", "#7F7F7F", "#FF7F0E", "#E377C2", "#D62728", "#8C1D18", "#2CA02C"]
x = np.arange(len(labels))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.45), dpi=300)
b1 = ax1.bar(x, t1_haze, color=colors, edgecolor="black", linewidth=0.5, width=0.62)
ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.0)
ax1.set_ylabel("Tier 1 Synthetic Haze IoU (↑)")
ax1.set_title("(a) Synthetic Benchmark (Tier 1)", fontweight="bold", fontsize=8.5)
ax1.set_ylim(0, 0.415); ax1.grid(axis="y", linestyle="--", alpha=0.35)
for b, v in zip(b1, t1_haze):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.009, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)

b2 = ax2.bar(x, t3_fp, color=colors, edgecolor="black", linewidth=0.5, width=0.62)
ax2.axhline(3.59, color="#4C72B0", linestyle="--", linewidth=1.1, label="M-Base (3.59%)")
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.0)
ax2.set_ylabel("Tier 3 Real-Flight Hazy FP % (↓)")
ax2.set_title("(b) Real On-Orbit Loom v1 Chips (Tier 3)", fontweight="bold", fontsize=8.5)
ax2.set_ylim(0, 6.95); ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper left", frameon=True, fontsize=7.0)
for b, v in zip(b2, t3_fp):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.13, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.6)

plt.tight_layout()
plt.savefig(out_dir / "fig2_synthetic_proxy_inversion.pdf", bbox_inches="tight")
plt.savefig(out_dir / "fig2_synthetic_proxy_inversion.png", bbox_inches="tight")
plt.close(fig)

# 3. Combined 2x4 Qualitative Figure: Row 1 = IMH08_chip-1 (Tier 3), Row 2 = Acri Post-Fire (Tier 2)
PALETTE = np.array([
    [226, 230, 224], [214, 39, 40], [255, 127, 14],
    [248, 248, 252], [80, 82, 92],  [31, 119, 180],
], dtype=np.uint8)

SETTINGS = "argos_app/burnscar_l1b/app/model_input.json"
st = json.load(open(SETTINGS))
lib = ba.backend()

# Row 1 data: IMH08_chip-1
imgs_l, _, _ = ba.find_images("data/loom_v1", st, lib)
for iid, layout, parts in imgs_l:
    prod = os.path.basename(os.path.dirname(parts[0][0]))
    if prod[:5] == "IMH08" and iid.split("_")[-1] == "chip-1":
        img = ba.Image(iid, layout, parts, lib)
        img.shifts, img.profiles, _ = ba.band_offsets(img, st["register"])
        cy, cx, sz = img.height // 2 - 512, img.width // 2 - 512, 1024
        blk = img.rows(cy, sz)[:, :, cx:cx+sz].astype(np.float32)
        img.close()
        rgb1 = np.stack([blk[2], blk[1], blk[0]], axis=-1)
        for c in range(3):
            lo, hi = np.percentile(rgb1[..., c][rgb1[..., c] > 0], [2, 98])
            rgb1[..., c] = np.clip((rgb1[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)
        r1_m3 = rasterio.open(next(Path("results/v4_toa_eval/loom_v3").glob("*IMH08*chip-1_classes.tif"))).read(1)[cy:cy+sz, cx:cx+sz]
        r1_m4 = rasterio.open(next(Path("results/v4_toa_eval/loom_v4").glob("*IMH08*chip-1_classes.tif"))).read(1)[cy:cy+sz, cx:cx+sz]
        r1_mc = rasterio.open(next(Path("results/grsl_exp2_screened3/loom_drop_IMH08_s42").glob("*IMH08*chip-1_classes.tif"))).read(1)[cy:cy+sz, cx:cx+sz]
        break

# Row 2 data: Acri Post-Fire L1B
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
a4 = rasterio.open(find_s("results/v4_toa_eval/serco_v4", scene)).read(1)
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
col_titles = ["Raw RGB", "M-Base", "M-Phys-Strong", "M-Comm-HN (Screened)"]

axes[0, 0].imshow(rgb1); axes[0, 0].set_title(col_titles[0], fontsize=8.5, fontweight="bold")
axes[0, 0].set_ylabel("Tier 3: IMH08 Chip 4b\n(On-Orbit Hazy/Cloud)", fontsize=7.5, fontweight="bold")
for j, mp in enumerate([r1_m3, r1_m4, r1_mc], start=1):
    v = mp != 255
    bp, cp = 100.0 * np.isin(mp, (1, 2))[v].mean(), 100.0 * (mp == 3)[v].mean()
    axes[0, j].imshow(PALETTE[np.clip(mp, 0, 5)])
    axes[0, j].set_title(f"{col_titles[j]}\nFP: {bp:.2f}% | Cld: {cp:.1f}%", fontsize=7.6, fontweight="bold")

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
plt.savefig(out_dir / "fig3_qualitative_2x4.pdf", bbox_inches="tight")
plt.savefig(out_dir / "fig3_qualitative_2x4.png", bbox_inches="tight")
plt.close(fig)
print("Saved camera-ready figures to", out_dir)
