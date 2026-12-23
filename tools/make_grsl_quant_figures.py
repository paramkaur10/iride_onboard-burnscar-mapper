#!/usr/bin/env python3
"""Generate publication-ready IEEE GRSL quantitative figures from verified JSON outputs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
})

out_dir = Path("results/grsl_exp3_figures")
out_dir.mkdir(parents=True, exist_ok=True)

exp1_t3 = json.loads(Path("results/grsl_exp1/exp1_exact_threshold_sweep.json").read_text())["tier3_loom"]
exp1_t12 = json.loads(Path("results/grsl_exp1/exp1_tier1_tier2_sweep.json").read_text())
exp2 = json.loads(Path("results/grsl_exp2_screened3/exp2_summary.json").read_text())

# ==============================================================================
# FIGURE 1: Pareto Frontier — Tier 2 Post-Fire Mean IoU vs. Tier 3 Hazy FP%
# ==============================================================================
taus = ["0.30", "0.40", "0.50", "0.60", "0.70", "0.80", "0.90"]
t2_means, t3_haze_fp = [], []
for t in taus:
    acri = next(v["sweep"][t]["roi_iou"] for k, v in exp1_t12["tier2"].items() if "20260813" in k)
    mont = next(v["sweep"][t]["roi_iou"] for k, v in exp1_t12["tier2"].items() if "20260824" in k)
    rica = next(v["sweep"][t]["roi_iou"] for k, v in exp1_t12["tier2"].items() if "20260815" in k)
    t2_means.append(np.mean([acri, mont, rica]))
    fp_mean = 0.5 * (exp1_t3["IMH06_chip-0"]["sweep"][t]["tot_burn_pct"] + exp1_t3["IMH08_chip-1"]["sweep"][t]["tot_burn_pct"])
    t3_haze_fp.append(fp_mean)

fig, ax = plt.subplots(figsize=(4.4, 3.0), dpi=300)
ax.plot(t3_haze_fp, t2_means, "-o", color="#4C72B0", linewidth=1.6, markersize=4.5, label=r"$\mathrm{M\text{-}Base}$ threshold sweep ($\tau$)")
for t, x, y in zip(taus, t3_haze_fp, t2_means):
    if t in ("0.50", "0.70", "0.80", "0.90"):
        off = (4, -10) if t != "0.90" else (4, 3)
        ax.annotate(rf"$\tau={t}$", (x, y), textcoords="offset points", xytext=off, fontsize=7, color="#2B4C7E")

# Overlay M-Comm-HN (Screened 3-fold strict unseen)
comm_fp = 0.5 * (0.873 + 0.474)
comm_iou = np.mean([0.6974, 0.6998, 0.3232])
ax.scatter([comm_fp], [comm_iou], marker="*", s=130, color="#2CA02C", edgecolor="black", linewidth=0.6, zorder=5,
           label=r"$\mathrm{M\text{-}Comm\text{-}HN}$ (Screened, unseen SC)")

# Overlay isolated haze_clear_label & compound full_v4_4ep
ax.scatter([0.5 * (0.68 + 0.70)], [0.5630], marker="s", s=45, color="#FF7F0E", edgecolor="black", linewidth=0.5, zorder=4,
           label=r"Synthetic: $\mathrm{haze\_clear\_label}$")
ax.scatter([0.5 * (4.12 + 7.61)], [0.5628], marker="X", s=65, color="#D62728", edgecolor="black", linewidth=0.5, zorder=4,
           label=r"Synthetic: $\mathrm{full\_v4}$ (compound TOA)")

ax.set_xlabel("Tier 3 On-Orbit Hazy-Chip Burn FP (%) [Mean IMH06/IMH08-c1]")
ax.set_ylabel("Tier 2 Post-Fire L1B Mean IoU (Sites A–C)")
ax.set_xlim(0.2, 6.4)
ax.set_ylim(0.51, 0.585)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="lower right", frameon=True, framealpha=0.92)
plt.tight_layout()
plt.savefig(out_dir / "fig_pareto_threshold_vs_comm_hn.pdf", bbox_inches="tight")
plt.savefig(out_dir / "fig_pareto_threshold_vs_comm_hn.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FIGURE 2: Synthetic-Proxy Inversion (Tier 1 Synthetic vs. Tier 3 On-Orbit)
# ==============================================================================
labels = ["Noise\nonly", "Blur\nonly", "Haze\n(clear)", "Haze\n(cloud)", "Full v4\n(TOA)", "Full v4\n(cirrus→cld)", "M-Comm-HN\n(Screened)"]
t1_haze = [0.2894, 0.2634, 0.2836, 0.2150, 0.3441, 0.2559, 0.2134]
t3_fp   = [2.61,   1.075,  0.69,   0.53,   5.865,  5.865,  0.6735]  # mean(IMH06_c0, IMH08_c1)
t3_cret = [0.930,  1.145,  1.550,  1.045,  0.731,  0.784,  1.190]   # mean cloud retention on IMH08 c0 & c1

x = np.arange(len(labels))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.7), dpi=300)

colors = ["#7F7F7F", "#7F7F7F", "#FF7F0E", "#E377C2", "#D62728", "#8C1D18", "#2CA02C"]
bars1 = ax1.bar(x, t1_haze, color=colors, edgecolor="black", linewidth=0.5, width=0.65)
ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=22, ha="right")
ax1.set_ylabel("Tier 1 Synthetic Haze IoU (↑)")
ax1.set_title("(a) Synthetic Benchmark (Tier 1)", fontweight="bold")
ax1.set_ylim(0, 0.42); ax1.grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(bars1, t1_haze):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)

bars2 = ax2.bar(x, t3_fp, color=colors, edgecolor="black", linewidth=0.5, width=0.65)
ax2.axhline(3.59, color="#4C72B0", linestyle="--", linewidth=1.1, label=r"$\mathrm{M\text{-}Base}$ (3.59%)")
ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=22, ha="right")
ax2.set_ylabel("Tier 3 Real-Flight Hazy Burn FP % (↓)")
ax2.set_title("(b) Real On-Orbit Loom v1 Chips (Tier 3)", fontweight="bold")
ax2.set_ylim(0, 7.2); ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.legend(loc="upper left", frameon=True)
for b, v in zip(bars2, t3_fp):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.14, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.5)

plt.tight_layout()
plt.savefig(out_dir / "fig_synthetic_proxy_inversion.pdf", bbox_inches="tight")
plt.savefig(out_dir / "fig_synthetic_proxy_inversion.png", bbox_inches="tight")
plt.close(fig)
print("Saved quantitative figures to", out_dir)
