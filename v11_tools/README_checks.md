# Server runs asked for by the first review (v11)

Run from the repository root, in this order. Each step says what it settles in the paper.

## 1. Fresh-burn variant of the scene-level results (review point 3)

On the test windows, counting only fresh-burn calls as burn raises precision from 57% to 83% (IoU 0.43 to 0.53;
recall 63% to 60%). The scene-level results (detection, S4-08, provider's reference, burns outside EFFIS, L1B,
flatsat) were computed with fresh and old calls. This reruns them with fresh calls only, into a separate folder,
so the two can be compared side by side.

    python fresh_burn_patch.py          # once; without PAPER_FILL_BURN nothing changes
    mkdir -p results/paper_fill_fresh/s2
    rsync -a --exclude 'outside_*' results/paper_fill/s2/ results/paper_fill_fresh/s2/   # keeps the fire downloads
    PAPER_FILL_BURN=1 python paper_fill/run.py --out results/paper_fill_fresh \
        --stages scenes,maps,effis,l1b,flatsat,s2,viirs,screen,fireref,s408diff,figures,tables \
        --draft ~/jag_fresh

Send back `~/jag_fresh` (tables/, figures/, numbers.tex) and `results/paper_fill_fresh/effis/fires.csv`. If the
fresh-burn product is better at scene level too, the paper switches to it (abstract, Sections 4.1 and 6, Table 8).

## 2. Scene roles, fire-level overlap with training, 2025 perimeters (review points 3 and 6)

    python checks_v11.py --out results/paper_fill --effis2025 <EFFIS burnt areas of 2025>

Part 1 confirms the sentence in Section 6.3 (6 of 7 fires detected in scenes with no role in training or selection;
it is marked `%% CHECK` in the source). Part 2 fills the red `\todo` in the limitations: if it lists no scene, the
sentence becomes "no HEO scene used in training, search or selection imaged a fire of the detection set after it
burned". The simulated scenes need the same check from the pool's own scene list. Part 3 says how many burns
outside the 2026 perimeters lie on fires of 2025.

## 3. Design-based accuracy on the 2026 scenes (review point 1, the most important)

The stages already exist in paper_fill. Decide on the burn class first (step 1), because the strata use the map:
if the paper switches to fresh burns, add `PAPER_FILL_BURN=1` before each command and `--out results/paper_fill_fresh`
after it.

    python paper_fill/run.py --stages sample
    # give results/paper_fill/sample/analysts/ to two analysts (A, B) who have not seen the maps;
    # instructions in ANALYSTS.md (about 120 tiles of 1 km plus the three S4-08 fires)
    # put A.gpkg and B.gpkg in results/paper_fill/analysts, then:
    python paper_fill/run.py --stages reference      # writes for_C.gpkg where A and B disagree
    # give for_C.gpkg to a third analyst, put C.gpkg next to the others, then run reference again

The reference stage gives omission, commission, Dice and burnt area with standard errors (Stehman 2013), for the
network, EFFIS and the Sentinel-2 dNBR map, and by land cover with `--clc`. This turns R8 in Table 8 from "measured"
into an estimate with confidence intervals, and answers the review's first question before a referee asks it.

## 4. L1B on the flatsat (review point 4)

The Argotec run on the on-board L1B sample (due 11 December) should include the conversion in the application, and
log the time per chip with it. Compare the flatsat maps with the ground maps of the same chips through the flight
code, and run the same chips on the ground in FP16 with OpenVINO, to separate the Myriad X arithmetic from the reading
and tiling of the chips (burn IoU 0.866 between flatsat and ground so far).
