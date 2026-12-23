"""Stage tables (CPU, seconds): numbers.tex, the checked burns outside EFFIS, the LaTeX of the new tables, summary.

The other stages write their table rows into <draft>/tables/ as they go. This stage adds:
  numbers.tex     \\newcommand{\\n<Section><Key>}{value} for every number of the text (see summary.md for the list):
                  \\input{numbers} in main.tex, then e.g. \\nEffisDetAll instead of a \\tbd
  snippets.tex    the table environments (caption, header, \\tablerows) of the tables the draft does not have yet,
                  and of Tables 4 and 5, whose rows are now generated
  summary.md      every number, with its macro, and which file each table row came from
It also counts the burns outside EFFIS once their verdicts are in effis/outside_patches_verified.csv
(verdict: burn or false).
"""
import json

import numpy as np
import pandas as pd

from common import log, put_numbers, read_csv

SNIPPETS = r"""%% Table environments for the rows written by paper_fill. Paste where they belong; adjust the captions.

%% Table 4 (replaces the fixed \tbd rows): the three fires against the S4-08 provider's reference (stage fireref)
\begin{table}[t]
\centering
\caption{Accuracy on the three Calabrian fires against the reference areas drawn by the S4-08 service provider on
Sentinel-2 super-resolution: pixel counts pooled over the fires. The provider also made the S4-08 maps, so their row
is not an independent test. Minimum mapping unit 3\,ha for the network and the dNBR maps.}
\label{tab:field}
\footnotesize
\begin{tabular}{@{}lcccc@{}}
\toprule
Map & Omission (\%) & Commission (\%) & Dice & Rel. bias (\%) \\
\midrule
\tablerows{tables/tab_field_fires.tex}
%% the interpreted sample, only if it is ever made (stages sample and reference):
%% \midrule
%% \tablerows{tables/tab_field.tex}
\bottomrule
\end{tabular}
\end{table}

%% Supplement: the three fires against the S4-08 provider's reference, per fire (stage fireref)
\begin{table}[h]
\centering
\caption{The three Calabrian fires against the reference areas drawn by the S4-08 service provider on Sentinel-2
super-resolution. The provider also made the S4-08 maps, so their row is not an independent test.}
\label{tab:firesprovider}
\footnotesize
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Fire & Map & Map (ha) & Reference (ha) & Omission (\%) & Commission (\%) & Dice \\
\midrule
\tablerows{tables/tab_fires_provider.tex}
\bottomrule
\end{tabular}
\end{table}

%% Table 5 (replaces the fixed \tbd rows; the maps are from L1C: the HEO archive has no L1B)
\begin{table}[t]
\centering
\caption{Detection of the EFFIS perimeters of 2026 by the network (maps from L1C), on the first HEO image after the
fire with at least half of the perimeter observed, by size class. Detected: at least 3\,ha of mapped burn (patches
$\geq$ 3\,ha) inside the perimeter. Area ratio: median of the burnt area mapped within 200\,m of the perimeter over
the EFFIS area.}
\label{tab:effis}
\footnotesize
\begin{tabular}{@{}lccc@{}}
\toprule
EFFIS area (ha) & Fires & Detected (\%) & Area ratio \\
\midrule
\tablerows{tables/tab_effis.tex}
\bottomrule
\end{tabular}
\end{table}

%% Table 1 (study area): the fires by region
\begin{table}[t]
\centering
\caption{The 2026 fires with an EFFIS perimeter observed by HEO after the fire, by region.}
\label{tab:fires}
\footnotesize
\begin{tabular}{@{}lrrrl@{}}
\toprule
Region & Fires & EFFIS area (ha) & HEO images & Fire dates \\
\midrule
\tablerows{tables/tab_fires_region.tex}
\bottomrule
\end{tabular}
\end{table}

%% Supplement: every fire
\begin{longtable}{@{}llrrlrll@{}}
\caption{The fires of Table 5.}\label{tab:fireslist}\\
\toprule
Municipality (province) & Region & Fire & EFFIS (ha) & HEO image & Delay (d) & Land cover & Detected \\
\midrule
\endhead
\tablerows{tables/tab_fires_list.tex}
\bottomrule
\end{longtable}

%% Supplement: confusion matrix of the selected network (HEO test windows, three trainings pooled)
\begin{table}[h]
\centering
\caption{Confusion matrix of the selected network on the HEO test windows, three trainings pooled: share of the
pixels of each reference class (rows) by mapped class (\%); last column: share of the pixels mapped in the class
that are of it (user's accuracy, \%).}
\label{tab:confusion}
\footnotesize
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Reference & Share & Clear & Fresh & Old & Cloud & Shadow & Water & User's \\
\midrule
\tablerows{tables/tab_confusion.tex}
\bottomrule
\end{tabular}
\end{table}

%% Supplement: per-scene comparisons
\begin{table}[h]
\centering
\caption{Fresh-burn IoU of the selected network against every other network, per HEO test scene (scenes with at
least 500 labelled fresh-burn pixels; mean of the trainings): scenes where it is better/worse, mean difference of the
pooled IoU with its 95\% scene-bootstrap interval, Wilcoxon signed-rank $p$ and Holm-corrected $p$.}
\label{tab:scenetests}
\footnotesize
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Network & Scenes & Better/worse & Difference & 95\% interval & $p$ & $p$ (Holm) \\
\midrule
\tablerows{tables/tab_scene_tests.tex}
\bottomrule
\end{tabular}
\end{table}

%% Supplement: by HEO satellite
\begin{table}[h]
\centering
\caption{The selected network on the HEO test windows by satellite (mean $\pm$ standard deviation of three trainings).}
\label{tab:sensor}
\footnotesize
\begin{tabular}{@{}lrrcc@{}}
\toprule
Satellite & Scenes & Fresh-burn pixels ($10^3$) & Fresh-burn IoU & Burn IoU \\
\midrule
\tablerows{tables/tab_sensor.tex}
\bottomrule
\end{tabular}
\end{table}

%% Supplement: solar irradiance
\begin{table}[h]
\centering
\caption{Solar irradiance $E_{\mathrm{sun}}$ per band used in the conversion (W\,m$^{-2}$\,$\mu$m$^{-1}$), from the L1C
metadata of each satellite.}
\label{tab:esun}
\footnotesize
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Satellite & Blue & Green & Red & Red edge 1 & Red edge 2 & Red edge 3 & NIR \\
\midrule
\tablerows{tables/tab_esun.tex}
\bottomrule
\end{tabular}
\end{table}

%% Table S2: by land cover
\begin{table}[h]
\centering
\caption{Accuracy by CORINE land cover (stratified estimates with standard errors).}
\label{tab:landcover}
\footnotesize
\begin{tabular}{@{}llrccc@{}}
\toprule
Land cover & Map & Tiles & Omission (\%) & Commission (\%) & Dice \\
\midrule
\tablerows{tables/tab_landcover.tex}
\bottomrule
\end{tabular}
\end{table}
"""


def verdicts(ctx):
    P = read_csv(ctx.out / "effis" / "outside_patches_verified.csv")
    if P is None or "verdict" not in P:
        return
    v = P.verdict.astype(str).str.strip().str.lower()
    real = v.str.startswith(("b", "y", "t", "1"))
    false = v.str.startswith(("f", "n", "0"))
    done = real | false
    nums = {"Checked": int(done.sum()), "Real": int(real.sum()), "False": int(false.sum()),
            "RealMedianHa": f"{P[real].area_ha.median():.1f}" if real.any() else "--"}
    if ctx.a.clc and false.any():
        try:
            import rasterio
            from rasterio.warp import transform as warp_xy
            from reference import CLC_GROUPS
            with rasterio.open(ctx.p(ctx.a.clc)) as d:
                x, y = warp_xy("EPSG:4326", d.crs, P[false].lon.tolist(), P[false].lat.tolist())
                vals = np.array([s[0] for s in d.sample(zip(x, y))])
            lut = {**{k: "artificial" for k in range(1, 12)}, **{k: "agriculture" for k in range(12, 23)},
                   **{k: "forest" for k in range(23, 26)}, **{k: "shrub" for k in range(26, 30)},
                   **{k: "other natural" for k in range(30, 35)}, **{k: "water" for k in range(35, 45)}}
            lc = pd.Series([lut.get(int(v), "") for v in vals])
            nums["FalseLandcover"] = lc[lc != ""].value_counts().index[0] if (lc != "").any() else "--"
            assert set(lc) <= set(CLC_GROUPS) | {""}
        except Exception as e:
            log(f"land cover of the false alarms not found ({e})")
    put_numbers(ctx, "Out", nums)
    log(f"burns outside EFFIS: {nums['Checked']} checked, {nums['Real']} burns, {nums['False']} false alarms")


def run(ctx):
    verdicts(ctx)
    f = ctx.out / "numbers.json"
    d = json.load(open(f)) if f.exists() else {}
    lines = ["%% Numbers of the text, written by paper_fill/run.py --stages tables. \\input{numbers} in main.tex."]
    md = ["# Numbers for the text", "", "| macro | value |", "|---|---|"]
    for sec in sorted(d):
        for k in sorted(d[sec]):
            v = str(d[sec][k])
            name = f"n{sec}{k}"
            lines.append(f"\\newcommand{{\\{name}}}{{{v}}}")
            md.append(f"| `\\{name}` | {v} |")
    (ctx.draft / "numbers.tex").write_text("\n".join(lines) + "\n")
    (ctx.draft / "snippets.tex").write_text(SNIPPETS)
    tabs = sorted(p.name for p in (ctx.draft / "tables").glob("*.tex"))
    figs = sorted(p.name for p in (ctx.draft / "figures").glob("*.pdf"))
    md += ["", "## Table rows written", ""] + [f"- tables/{t}" for t in tabs]
    md += ["", "## Figures written", ""] + [f"- figures/{t}" for t in figs]
    (ctx.draft / "summary.md").write_text("\n".join(md) + "\n")
    log(f"written numbers.tex ({sum(len(v) for v in d.values())} numbers), snippets.tex and summary.md in {ctx.draft}")


STAGES = {"tables": run}
