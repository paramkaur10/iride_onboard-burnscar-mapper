# First review of v10: what v11 changes and what is still open

I recomputed the review's numbers from our tables before acting on them. They hold: the confusion matrix (Table S2)
gives burn precision 57% and recall 63% (IoU 0.43), and 83% and 60% (IoU 0.53) with fresh-burn calls only; 9 of 14
fires is 64% with a 95% Wilson interval of 39–84%, and 5 of 5 is 57–100%; Acri holds 77% of the provider's reference;
the 14 fires total 730 ha, 0.65% of the 2026 burnt area; burns outside EFFIS are 465 ha against 578 ha inside.

| # | Review point | Verdict | In v11 | Still open |
|---|---|---|---|---|
| 1 | Accuracy evidence thin, not independent, no uncertainty | Agree | Wilson intervals; per-fire Dice in the abstract; Acri's 77% share stated; detection in scenes with no role in training or selection: 6 of 7 (49–97%), all 3 over 50 ha; limitations name the 730 ha and the super-resolved reference | Design-based sample on the 2026 scenes (stages `sample`, `reference` already in paper_fill) |
| 2 | Commission missing from the abstract | Agree | The abstract gives the 465 ha outside EFFIS against 578 ha inside; the conclusions name it as the main source of commission | — |
| 3 | Old-burn calls lower precision; "any age" logic backwards | Agree | Section 6.1 reports both variants; discussion says fresh-burn calls would cut commission; the old "therefore any age" sentence is gone | Rerun the scene-level results with fresh calls (`fresh_burn_patch.py`); check outside burns against 2025 perimeters |
| 4 | Flatsat was not the on-board chain | Agree | L1C chips said in abstract, results, Table 8 and Fig. 1; 15.3 s measured vs 16.8 s predicted; 211 J dropped; burn F1 0.93 leads, 99.39% qualified (94% clear land); cause of the 0.866 IoU stated as open | L1B flatsat run with the conversion; FP16 on the ground with OpenVINO to separate the Myriad X arithmetic |
| 5 | Motivation and evidence don't meet | Partly | Registers: scale, not speed; prioritised downlink plus ground processing discussed as the alternative; images still come down for S4-08; geolocation of on-board maps named as untested and added to the demonstration | Latency against a prioritised downlink, and the share of 2026 burnt area HEO imaged (needs IRIDE tasking data) |
| 6 | Leakage | Agree | Limitations state that scenes, not fires, were split; red `\todo` for the result | `checks_v11.py` parts 1–2; simulated scenes from the pool list |
| 7 | ML contribution thin; metric picking | Partly | Ablations reported on both metrics; the slim hand-designed U-Net that also fits the limits (about 23 s per chip, 0.028 lower IoU) is stated. The paper's contribution is the chain, not the search | — |
| S | Table 8 targets | Agree | Status column: met, measured (no target), open | — |
| S | 0.90 tolerance pooled, worst case | Agree | Worst acquisition given; requirement set at about one pixel (abstract, Table 8, discussion) | — |
| S | "any VNIR constellation" | Agree | Softened: one network, six acquisitions | — |
| S | "verified on the flight hardware" | Agree | "tested on its flight-representative model" | — |
| S | Raw L1B "no burn" vs area ratio 0.14 | Agree | "burn IoU of 0" | — |
| S | U factor 3.4–4.8% growing with date | Agree | Trend stated (1.034 on 16 July to 1.048 on 24 August); operator's convention requested | Operator's answer |
| S | Personal communication from a co-funder | Noted | Disclosed in competing interests; named in limitations | A citable on-board L1B specification |
| S | "unchanged", "added nothing", "confirmed" | Agree | Reworded | — |
| S | Below 10 ha | Agree | Limitations: 2 of 5 below 10 ha | — |
| S | Full-resolution red edge as noise only | Agree | Limitations | — |
| S | Length | Partly | Unchanged (about 8,300 words of text and captions); Table 1 can move to the supplement if the editor asks | — |

Polygons: v10 and the earlier Fig. 1 put the burn-scar polygons on board. The application writes class maps on board;
the polygons are made on the ground from the downlinked maps (Section 4.4). v11 fixes this in the introduction,
Section 4, the conclusions and Fig. 1.
