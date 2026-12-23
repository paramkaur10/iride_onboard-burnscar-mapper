# paper_fill: everything still to compute for the RSE paper

`paper_fill` is one folder of scripts that computes every number, table row and figure the v6 draft is still
missing. It works from the repository's own data and results.

Put the folder in the repository root, next to `paper_prep2.py`, `l1b_l1c_test.py` and `serco_compare.py`. It
imports those three scripts, and also PyNAS and `burnscar`. Run everything from the root.

```bash
pip install pystac-client            # only for the s2 stage; everything else is already in the .venv
python paper_fill/run.py --stages inspect,scenes,fireref          # 5 min: inputs, scene roles, the three fires
tmux new -s fill                                                  # then two windows at the same time:
python paper_fill/run.py --stages heldout,stats                   #   window 1, GPU, 30-60 min
python paper_fill/run.py --stages maps,effis,l1b,flatsat          #   window 2, CPU (OpenVINO): 1-2 min per scene, then 1-2 h
python paper_fill/run.py --stages s2,viirs,screen,fireref,s408diff  # internet, 30-60 min; fireref again, now with the dNBR row
python paper_fill/run.py --stages figures,tables --draft ~/rse_v6 # writes into the draft
```

The two windows can run at the same time: they share `numbers.json` under a lock. Window 2 makes the maps first,
then L1B. The s2 stage can start as soon as window 2 prints `======== l1b`. The interpreted sample (stages sample
and reference, "The analysts" below) is optional since 5 Dec and left out of the default run.

The S4-08 paths default to `data/s408_v0/` (the V0 products and the provider's reference, see below). Give
`--product data/tresult_test_serco` for the earlier products.

Add `--quick` to any line for a short trial (a few windows, scenes and tiles). Run without `--stages` and every
stage but sample and reference runs in order.

Each stage keeps what it has finished, so if it is stopped it carries on. `--force` redoes a stage. The drawn
sample is the one exception: once `sample/design.csv` exists it is never redrawn, unless you pass `--force`
before the analysts start. A stage whose inputs are missing says what is missing and is skipped. A stage that
fails prints the error, and the next stage still runs.

Results go to `results/paper_fill/` (keep it out of git). Table rows, figures and `numbers.tex` go to `--draft`
(default `results/paper_fill/draft/`).

## What fills what

| stage | what it fills in the draft | output |
|---|---|---|
| heldout + stats | Table 3: rows for BAI and GEMI; every network recomputed per scene from one evaluation | `tables/tab_heldout.tex` |
| | Holm-corrected Wilcoxon tests and scene-bootstrap intervals (methods l.128, results l.18) | `tables/tab_scene_tests.tex` |
| | Old-burn IoU and the confusion matrix (results l.21) | `tables/tab_confusion.tex`, `\nOld...` |
| | Per-scene results by sensor (satellite) | `tables/tab_sensor.tex` |
| | FP16 against FP32 on the test windows (for the flatsat sentence) | `\nPrec...` |
| | Fig. 2: class spectra; separability; the layers of the network (to confirm the genome) | `heldout/class_spectra.csv`, `separability.csv`, `architecture.txt` |
| l1b | Table 7: every `--` cell, including per-acquisition L1B areas and the IoU at 2.5 m | `tables/tab_l1b_l1c.tex` |
| | Noise floor: L1C against itself after a resampling round trip (results l.168) | `l1b/roundtrip.csv`, `\nFloor...` |
| | Band offsets against IoU per acquisition (results l.168) | `l1b/offsets.csv`, `\nLbRho...` |
| | Table A.1: burnt-area ratios, plus shifts of 0.5, 1 and 1.5 px for red edge and NIR (methods l.184, discussion l.74) | `tables/tab_stress.tex` |
| | E_sun table (methods l.117) | `tables/tab_esun.tex` |
| flatsat | The flatsat sentence (results l.259-261): the full 6 x 6 matrix, and where burn differs (class on the other side, distance to a class boundary) | `flatsat/*.csv`, `\nFlat...` |
| scenes | Every HEO scene and its role in training, from the pool's window tables; the 2026 EFFIS fires matched to the scenes; the roles of the flatsat scenes and of the three S4-08 fires | `scenes/*.csv`, `\nSc...` |
| maps | Network maps of every scene the network was not trained on (`--use`, default all roles but train) | `maps/<key>.tif`, `maps/<key>_burn_mmu.tif` |
| effis | Table 5 | `tables/tab_effis.tex`, `\nEffis...` |
| | Burns outside EFFIS, for checking (results l.123) | `effis/outside_patches.csv`, quick looks in `effis/outside/` |
| | Table 1 and Section 2.2: fires by region, and the full list | `tables/tab_fires_region.tex`, `tab_fires_list.tex` |
| sample | The strata, the tiles drawn, and the blind packages for the analysts; the three S4-08 fires for outlining in full | `sample/`, `\nRef...` |
| s2 | Sentinel-2 dNBR baseline map (data l.91) for every tile, fire and fire area; quick looks for the analysts | `s2/`, `\nStwo...` |
| viirs | VIIRS active fires (NASA FIRMS, needs a free MAP_KEY) over the scenes | `viirs/detections.csv` |
| screen | Burns outside EFFIS against the Sentinel-2 dNBR, land cover, post-fire reflectance and VIIRS (results l.123); each Table 5 fire against the dNBR map and VIIRS | `effis/outside_screened.csv`, `effis/fires_checked.csv`, `\nScreen...` |
| reference | Table 4 (two blocks: the stratified sample, and the three fires outlined in full) | `tables/tab_field.tex` |
| fireref | Table 4, the three fires against the S4-08 provider's reference (see below) | `tables/tab_field_fires.tex`, `tab_fires_provider.tex` |
| | Table S2 by land cover (with `--clc`) | `tables/tab_landcover.tex` |
| | Analyst agreement, unburnt islands, paired tests between maps | `\nRef...` |
| figures | Fig. 1 (study area: Italy, scenes, fires; strata and tiles of one scene) | `fig_study_area.pdf` |
| | Image dates relative to each fire | `fig_dates.pdf` |
| | Fig. 2 (spectra) | `fig_spectra.pdf` |
| | Fig. 4 (examples against the reference, only with an interpreted sample) | `fig_field.pdf` |
| | Fig. 4 without the sample: examples chosen by rule, against EFFIS and Sentinel-2 | `fig_examples.pdf` |
| | Figs. 5 and 6 redrawn from the GeoTIFFs with scale bars and km coordinates (results l.147, l.200) | `fig_svc.pdf`, `fig_l1b_l1c.pdf` |
| tables | `numbers.tex`; `snippets.tex` (the table environments for the new tables and for Tables 4-5); `summary.md` | |

Put `\input{numbers}` in `main.tex` (after the `\tablerows` definition). Each `\tbd` in the text then becomes its
macro. For Section 5.2:

| draft text | macro |
|---|---|
| tiles, scenes | `\nRefTiles`, `\nRefScenes` |
| analysts agreeing on | `\nRefAgreePct` (Dice of their burnt areas: `\nRefAgreeDice`) |
| omission, commission, Dice, relative bias of the network | `\nRefNetOE`, `\nRefNetCE`, `\nRefNetDice`, `\nRefNetRelB` |
| EFFIS, dNBR | `\nRefEffisOE` ..., `\nRefStwoOE` ... (S4-08 and L1B: the fire block of Table 4) |
| omission highest in, commission in | `\nRefWorstOmission`, `\nRefWorstCommission` (with `--clc`) |
| unburnt inside the burnt areas, of which unburnt islands | `\nRefIslandShare`, `\nRefIslandTrue` (%) |
| EFFIS perimeters observed, detected, 5-10 ha, >100 ha, median ratio | `\nEffisObserved`, `\nEffisDetAll`, `\nEffisDetSmall`, `\nEffisDetLarge`, `\nEffisRatio` |
| burns outside EFFIS: mapped, real, size, false alarms, land cover | `\nOutPatches`, `\nOutReal`, `\nOutRealMedianHa`, `\nOutFalse`, `\nOutFalseLandcover` |

`summary.md` lists every macro with its value.

## Choices built in (defaults; change them with the options, and say them in the methods)

- **Independence.** Tables 4 and 5 use every scene the network was not trained on (`--use`, default
  `test,unused,val,search,l1btest`). The role is read from the window tables of the pool:
  - a scene with windows in `train` is never used for accuracy; `search` and `val` scenes were used only to choose
    the network, and the effis stage prints how many Table 5 fires come from each role, so the paper can say so;
  - `l1btest`: the acquisitions of the L1B test that scenes.csv does not list (Acri and Ricadi, before and after the
    fire, and the Monterosso pre-fire image); the maps stage classifies their L1C like any other scene;
  - Monterosso Calabro and the flatsat scenes are printed with their roles by the scenes stage.
- **Table 5.**
  - First post-fire image, at most 60 days after the fire (`--max-delay`), with at least half of the perimeter
    observed (`--min-seen`).
  - Detected: at least 3 ha of burn, in patches of at least 3 ha, inside the perimeter (`--detect-ha`, `--mmu`).
  - Area ratio: burn within 200 m of the perimeter over the EFFIS area (`--ratio-buffer`).
  - The maps are from **L1C**: the archive has no L1B. The caption of the draft says L1B, so change it (the
    snippet does).
- **Strata.**
  - The four strata are burnt, near (within 1 km), mapped (at least 0.5 ha of mapped burn) and elsewhere.
  - 30 tiles of 1 km are drawn per stratum (`--per-stratum`, `--tile`, `--near`), with seed 2026.
  - In "elsewhere" burns are rare, so its omission rests on few tiles. If the analysts have time, give it more
    tiles: 50 is better than 30.
- **Reference.**
  - Where A and B agree, their label is the reference. Where they disagree, C's label is used if it matches A or
    B; otherwise the area is unmapped.
  - This is the same as two of three, but C only looks at the disagreements.
  - Pixels are compared only where the reference is burnt or unburnt and the map observed the ground. For the
    network, cloud, shadow and no data count as not observed.
  - MMU of 3 ha for the network and the dNBR maps.
- **Sentinel-2.**
  - The post image is the clear one (at least 80% clear) closest to the HEO image, within 15 days.
  - The pre image is the last clear one before the fire, within 120 days, on the same Sentinel-2 tile.
  - Burnt means dNBR of at least 0.1 (`--dnbr`).
  - The quick looks for the analysts are an optional aid. If the analysts use them, the reference shares data
    with the dNBR map: say so in the methods.
- **Held-out scores.** The scores are recomputed exactly as PyNAS scores them: FP16 deploy copy, the teacher in
  FP32. `stats/check_against_seed_spread.csv` compares the recomputed values with those in the draft, and they
  should agree within about 0.002. The per-scene tests now average the three trainings of each network (the
  draft used one training).

## The S4-08 provider's reference (4 Dec)

ASI sent two sets of files for the three S4-08 fires. Neither is a contractual deliverable, so ask before you publish
numbers from the reference.
- **The S4-08 products as now on the MKPL**, reprocessed (`08-03_HAWK`, V0).
- **The reference areas the provider used for its validation**, one burnt polygon per fire, drawn on Sentinel-2
  super-resolution (`08-03_Reference_S2_SuperResolution`).

Unpack them into the repository, then refresh Table 6 against the V0 products (the reference rows come with it) and
compute the fire block of Table 4 against the reference:

```bash
mkdir -p data/s408_v0 && unzip -o 08-03_data.zip -d data/s408_v0
for z in data/s408_v0/*/*.zip; do unzip -o -q "$z" -d "${z%.zip}" && rm "$z"; done
python serco_compare.py --product data/s408_v0/08-03_HAWK --reference data/s408_v0/08-03_Reference_S2_SuperResolution \
       --maps results/paper_prep --out results/serco_compare_v0
python paper_fill/run.py --stages fireref               # the paths above are the defaults
```

What `fireref` writes:
- `tables/tab_field_fires.tex`: the fire block of Table 4, pooled.
- `tables/tab_fires_provider.tex`: per fire, for the supplement.
- `\nFref...` numbers.

It compares the network from L1B and from L1C, S4-08, EFFIS, and the dNBR map if the s2 stage made one for the fire
areas.

The provider made both the S4-08 maps and this reference, so S4-08 against it is not an independent test; the
network against it is. With this reference, the analysts can skip the three fire areas, or keep them for an
HEO-based reference.

## The analysts

1. `sample` writes `results/paper_fill/sample/analysts/`, which holds:
   - the tiles;
   - the three fire areas;
   - `tiles.gpkg`;
   - `ANALYSTS.md`, the instructions.

   It holds no strata and no maps, so send it as it is to A and B. Add the Sentinel-2 quick looks from `s2`
   only if you decide to use them.
2. A and B return `A.gpkg` and `B.gpkg`. Each has polygons with `tile_id` and `class`, the class being
   burnt, unburnt, unmapped or checked. Put them in `results/paper_fill/analysts/`.
3. `reference` writes `for_C.gpkg`: only the areas where A and B disagree. Send it, with the tiles, to C.
4. C returns `C.gpkg`. Run `reference` again: Table 4 and its numbers.
5. Optionally, check the burns outside EFFIS:
   - copy `effis/outside_patches.csv` to `effis/outside_patches_verified.csv`;
   - write `burn` or `false` in the `verdict` column (quick looks in `effis/outside/`);
   - run `tables`.

## Check on the first run

- `inspect`: are the scene table, pool, EFFIS file, zips and maps all found?
- `scenes`: how many HEO scenes have each role, and how many 2026 fires are covered by scenes the network has
  not seen? That number decides how big Tables 4-5 can be.
- `stats`: `check_against_seed_spread.csv`. If the recomputed values differ from the draft's by more than about
  0.002, tell me before using them.
- `reference` prints the S4-08 area found in each fire area. Check it against Table 6 (57.9, 242.6 and 10.7 ha).
  If it differs, point `--product` at the right S4-08 files.

## Inputs (defaults: the repository layout)

| input | path |
|---|---|
| scene table | `data/tables/scenes.csv` |
| pool | `data/pool_v2` |
| EFFIS 2026 | `data/effis/effis_IT_2026-03-01_2026-10-05.json` |
| L1B/L1C zips | `data/new_test_serco` |
| L1B test results | `results/paper_prep` |
| stress test | `results/paper_prep2/l1b_flown/stress.csv` |
| flatsat run | `results/flatsat_20261123` (with `deliveries/flatsat_dryrun/output/L1C-flatsat`) |
| S4-08 products | `data/tresult_test_serco` |

Optional:
- **`--clc`**: the CORINE Land Cover 2018 raster (100 m, Copernicus Land Monitoring Service), for Table S2 and
  the land cover of the false alarms.
- **`--borders` / `--regions`**: boundary files. Without them, Natural Earth is downloaded once into
  `results/paper_fill/aux/`.

## Where we differ from S4-08 (stage s408diff)

`python paper_fill/run.py --stages s408diff` (a minute; after `s2` if the Sentinel-2 dNBR of the fire areas should be
in it). For each S4-08 fire and each of our maps (L1B, L1C), on the post-fire L1C grid:
- `s408diff/<fire>_<map>_classes.tif`: 1 both unburnt, 2 both burnt, 3 ours only, 4 S4-08 only. Open it in QGIS over
  the HEO pre- and post-fire images.
- `s408diff/<fire>_<map>_patches.gpkg`: every patch of "ours only" and "S4-08 only", with its area, its distance to
  the S4-08 outline (`kind` = outline if it lies within 2 px of it, else patch), the share inside the provider's
  reference, the mean change in NDVI, NDRE, GEMI and NIR, the Sentinel-2 dNBR, and our class.
- `s408diff/pixels.csv`: the same by class.
- `s408diff/thresholds.csv` and `fig_s408_threshold.pdf`: along each change index, where S4-08, our maps and the
  reference switch from unburnt to burnt (50 % point, width, AUC), away from the S4-08 outline.
- `fig_s408_diff.pdf`: per fire, the image, the classes, the change in NDVI and its spread by class.

How to read it: differences within 1-2 px of the outline are outline placement (vectorisation, geolocation).
A severity threshold in S4-08 would show as "ours only" patches inside the reference with low but positive change
(dNDVI, Sentinel-2 dNBR of 0.1-0.27, low severity in Key and Benson's classes), and as an S4-08 switch that comes
later along the index than ours and the reference's. Patches outside the reference with no change from pre to post
are our commission (surfaces that were already dark before the fire). HEO has no SWIR band, so S4-08 cannot use the
Sentinel-2 dNBR on these images; that dNBR here measures severity independently. The reference comes from the S4-08
provider: get ASI's OK before publishing numbers from it.

## Validation without human analysts (5 Dec)

The interpreted sample (stages sample and reference) is optional. Without it, the validation rests on:
- Table 5: detection of the EFFIS fires, with the burnt area near each perimeter;
- the fire block of Table 4: the three S4-08 fires against the provider's reference (ASI's OK needed to publish);
- `screen`: every burn of our maps outside the EFFIS perimeters checked against the Sentinel-2 dNBR of the s2 stage
  (pre-fire image 60-90 days before the HEO image): confirmed if dNBR >= --dnbr over half of the patch or more, not
  confirmed under a fifth, unclear otherwise. dNBR also rises with harvests, so "confirmed" means a change that
  Sentinel-2 sees too, not a verified fire. Two columns help to tell a burn from a harvest: the main land cover of
  the patch (CORINE 2018 with `--clc`, otherwise ESA WorldCover 2021, read from AWS open data with no account;
  cite Zanaga et al. 2022, doi:10.5281/zenodo.7254221) and the post-fire Sentinel-2 reflectance (char is dark, a
  harvested field is bright). `effis/outside_screened.csv`, numbers `\nScreen...`.
- `viirs` + `screen`: thermal evidence, independent of the optical maps. VIIRS 375 m active fires from NASA FIRMS
  (Suomi NPP, NOAA-20, NOAA-21; free MAP_KEY from https://firms.modaps.eosdis.nasa.gov/api/map_key/, given as
  `export FIRMS_MAP_KEY=...`) are matched to each burn outside EFFIS (within `--viirs-buffer`, 500 m, in the
  `--viirs-days`, 60, before the image) and to each Table 5 fire, which shows how many fires of these sizes VIIRS
  catches at all. No active fire is not proof of no fire: small or short fires slip between overpasses. Cite
  Schroeder et al. 2014 (RSE 143:85-96) for the VIIRS 375 m product.
- `screen` also checks each Table 5 fire against the Sentinel-2 dNBR map at the time of the HEO image, with the
  same `--detect-ha` rule as the network: the dNBR baseline on Table 5, and why the network misses what it misses.
  `effis/fires_checked.csv`.

Without the sample, `snippets.tex` gives Table 4 as the fire block alone, Fig. 1 has no strata panel, and Fig. 4 is
`fig_examples.pdf` (rows chosen by rule: the largest and the smallest EFFIS fire detected, the largest burn outside
EFFIS that Sentinel-2 confirms, natural land cover first, and the largest one it does not) instead of `fig_field`.

The `unused` scenes are those scenes.csv excludes for image defects (sawtooth spectrum, snow and haze, bands out of
range, striping): they are left out of `--use` by default.

    python paper_fill/run.py --stages effis,s2,viirs,screen,figures,tables
