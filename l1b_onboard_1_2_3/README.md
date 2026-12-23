# Burn-scar mapper (PyNAS), L1B-onboard 1.2.3

For running on board, on the L1B chips of the HEO on-board preprocessor as deployed (Loom v1). Same network as the
L1C-flatsat package and as version 1.1.2; what changes is how the application reads and prepares the chips.

## Application Description
This application maps burn scars in HEO multispectral images on board, with a convolutional network found for the
Myriad X by PyNAS, a hardware-aware neural architecture search, and trained in FP16.
Main Task: semantic segmentation of every pixel into clear land, fresh burn scar, old burn scar, cloud, cloud shadow
and water.
Context/Use Case: rapid mapping of recent wildfire scars on board, so that only the maps of images with burn scars
and a short summary need to be downlinked.
Input: L1B chips as delivered by Loom v1, one GeoTIFF per band and chip, in one folder per product:
`<product>/chip-<n>_band-<k>.tif` (4096 x 4096 px, uint16), band-1 to band-7 = blue, green, red, red edge 1-3, NIR;
band-0 (PAN) is not read. Chips of several products can be in the same input folder.

## What the application does with each chip
1. **Band registration.** The deployed preprocessor leaves the bands up to ~30 px apart, and the offset changes along
   the chip; the network needs the bands within about 1 px. The offsets are measured by phase correlation of gradient
   images in 12 strips of rows, each band against red or its spectral neighbour (red edge 2 against red edge 1, red
   edge 3 against red edge 2, NIR against red edge 3), and each band is moved by whole pixels row by row while the chip
   is read. On the five Loom v1 sample chips the residual was 0.33 px (median); 85% of the windows within 1 px.
2. **Conversion to top-of-atmosphere reflectance**, per band: reflectance = pi x U x radiance / E_sun, with
   radiance = value / 18.7 (the on-board values are TOA radiance times a scale; 18.7 is PROVISIONAL, measured on one
   sample chip). U = d^2 / sin(sun elevation) is computed on board from the acquisition time (in the product folder
   name) and the sun at the chip centre (from the chip's georeference). Nothing has to be passed at run time.
   The scale can be replaced without changing the code by a `calibration.json`, looked for in this order:
   `--calibration`, the product folder, the folder above it, the app folder. Its entries are keyed by satellite
   (`"IMH03": {...}`, one per flight model) or by satellite and start time, with `gain`, `offset`, `dn_offset` per
   band (radiance = gain x (value - dn_offset) + offset) and `"provisional": false` once confirmed.
3. **Spectral check.** Over the vegetation of each chip the application checks that the red-edge spectrum is
   physically plausible (red edge 2 / red edge 1, red edge 3 / red edge 2 and NIR / red edge 3 within the ranges of
   `model_input.json`). A chip whose bands are wrongly scaled fails it, and its map is marked not valid.
4. **The network** on the Myriad X, as in 1.1.2.

## Changes from 1.2.2
- The conversion treats the values as on-board radiance (scale 18.7 in every band, provisional). 1.2.2 treated them
  as ground L1B counts with the median gains of six ground products, which gives an implausible spectrum on the Loom
  v1 samples. `calibration_ground_l1b.json` is no longer delivered: it holds ground-product coefficients and does not
  apply to on-board values.
- `calibration.json` may ship inside the app folder, with one entry per satellite, so the scale can be updated with
  a data-only upload.
- Spectral check per chip; `maps_valid` per chip = calibration confirmed (`provisional: false`) and check passed.
- Every chip's summary now gives the median reflectance per band over the whole chip and over its vegetation: with the
  ground product of the same acquisition, that is enough to set the scale of each band after the first runs.

## Output Description
Type and Format: one zip per run, `<run_id>_burnscar.zip`, containing
- `<run_id>_<image>_classes.tif` for every image with at least 2,000 burn pixels: single-band uint8 GeoTIFF with the
  chip's georeference, class indices 0 clear, 1 fresh burn, 2 old burn, 3 cloud, 4 cloud shadow, 5 water, 255 no data;
- `<run_id>_summary.json`: for every image, the pixels of every class, the burnt area and the time of each step; the
  offset applied to every band; the acquisition time, chip centre, sun elevation and U; the calibration used and
  whether it is provisional; the spectral check (median reflectance per band, red-edge ratios, result); `maps_valid`;
  the range of the stored values in each band.
Expected Size: a few hundred KB per map; the summary a few tens of KB.
Note: All output files are compressed into a .zip archive at the end of the execution.

## Model Details
Unchanged from 1.1.2: `burnscar_pynas_r2f4` (FP16 OpenVINO 2022.3.1 IR, 1.9 MB, 0.83 M parameters), input 7 bands as
top-of-atmosphere reflectance in 256 x 256 tiles.

## Notes
Validity of the maps: until the on-board radiance scale is confirmed per band, the summary marks the maps as not valid
(`maps_valid: false`). The run still measures time, memory, band offsets, the value range and the reflectance of every
band.
Known Limitations: whole-pixel registration leaves up to 0.5 px (1 px where the offset changes fast along the chip).
False alarms on dark terrain and cloud shadows; low-severity or partly regrown burns can be missed.
Runtime: ARG2 = 1 runs the network on the Myriad X; if the MYRIAD plugin cannot be opened, the application runs on the
CPU and records it in the summary. Time per chip: see the SDK test report of this release.
Troubleshooting Tips: the log lists the images found, the band shifts applied, the device used, the spectral check
and every image's time; `--no-register` turns the registration off for comparison.
