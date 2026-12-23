# Burn-scar mapper (PyNAS), L1B-onboard 1.2.2

For running on board, on the L1B chips of the HEO on-board preprocessor (Loom v1). Same network as the L1C-flatsat
package and as version 1.1.2; what changes is how the application reads and prepares the chips.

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

## What the application does with each chip (new in 1.2.2)
1. Band registration. Loom v1 leaves the bands 1-15 px apart, and in a low-sun winter sample the offset of the red
   edge changes by up to 12 px from the top to the bottom of the chip; the network needs the bands within about
   1 px. The offsets are measured by phase correlation of gradient images in 12 strips of rows (3 windows of
   384 x 384 px each), each band against red (blue, green, red edge 1) or against its spectral neighbour (red edge 2
   against red edge 1, red edge 3 against red edge 2, NIR against red edge 3), which correlate better with each
   other than with red; the offsets add up along that chain. Between strip centres the offset is interpolated, and
   each band is moved by whole pixels while the chip is read, row by row where the offset changes along the chip (no
   extra copy of the chip in memory). Pixels left without data by a move are marked as no data. The summary gives
   every band's offset profile. 1-4 s per chip on a CPU. On a synthetic chip with offsets changing by up to 12 px
   along the rows, the residual was at most 1 px everywhere (one translation per band left up to 7 px).
2. Conversion to top-of-atmosphere reflectance, per band: reflectance = pi x U x (gain x (value - 1) + offset) /
   E_sun. U = d^2 / sin(sun elevation) is computed on board from the acquisition time (in the product folder name)
   and the sun at the chip centre (from the chip's georeference). The radiometric gain and offset change from one
   acquisition to the next (in six ground L1B products, by up to 1.3x in the visible bands and 2.8x in the red edge),
   so they are read per acquisition from a `calibration.json`, looked for in this order: `--calibration`, the
   product folder of the chips, the folder above it. Its entries are keyed by satellite and start time (e.g.
   `IMH03_20260813T122658`) and match any chip folder whose name holds both; a file with a single set (gain at the
   top) applies to all chips. `make_calibration.py` writes it from the ground L1B metadata;
   `calibration_ground_l1b.json` holds the six acquisitions we have, including IMH03 13 and 24 August 2026 (Acri
   and Monterosso Calabro fires). Chips without an entry are converted with the provisional gains of
   `model_input.json` and their maps are marked not valid (`maps_valid: false`).
3. The network on the Myriad X, as in 1.1.2.

## Changes from 1.2.0
- Registration in strips of rows, chained through the spectral neighbours, row by row where the offset changes
  along the chip (1.2.0: one translation per band from 3 x 3 windows against red, which left IMH08 chip-0 of the
  Loom v1 sample with up to 6 px).
- Calibration per acquisition: entries of calibration.json matched by satellite and start time; the file is also
  looked for in the folder above the product folders; make_calibration.py and calibration_ground_l1b.json added.
- The OpenVINO objects are freed in order at the end of the run, and the process ends with exit status 0 once the
  output zip is written. On the flatsat run of 1.1.2 (23 November 2026) the process aborted after writing its output
  ("double free or corruption"), so the exit status was not 0 although the output was complete.

## Output Description
Type and Format: one zip per run, `<run_id>_burnscar.zip`, containing
- `<run_id>_<image>_classes.tif` for every image with at least 2,000 burn pixels: single-band uint8 GeoTIFF with the
  chip's georeference, class indices 0 clear, 1 fresh burn, 2 old burn, 3 cloud, 4 cloud shadow, 5 water, 255 no data;
- `<run_id>_summary.json`: for every image, the pixels of every class, the burnt area, and the time of each step;
  the offset measured for every band (and whether it varies across the chip); the acquisition time, chip centre, sun
  elevation and U used; the source of the calibration and whether the map is valid (`maps_valid`); the range of the
  stored values in each band.
Expected Size: a few hundred KB per map; the summary a few tens of KB.
Note: All output files are compressed into a .zip archive at the end of the execution.

## Model Details
Unchanged from 1.1.2: `burnscar_pynas_r2f4` (FP16 OpenVINO 2022.3.1 IR, 1.9 MB, 0.83 M parameters), input 7 bands as
top-of-atmosphere reflectance in 256 x 256 tiles.

## Notes
Validity of the maps: until the Loom v1 radiance scale is confirmed, the summary marks the maps as not valid
(`maps_valid: false`); the run still measures time, memory, band offsets and the value range of every band, which is
what is needed to set the conversion. With a confirmed `calibration.json`, `maps_valid` is true for those chips.
Known Limitations: whole-pixel registration leaves up to 0.5 px (1 px where the offset changes fast along the chip). False alarms on dark terrain and cloud shadows;
low-severity or partly regrown burns can be missed.
Runtime: ARG2 = 1 runs the network on the Myriad X; if the MYRIAD plugin cannot be opened, the application runs on the
CPU and records it in the summary. Time per chip: see the SDK test report of this release.
Troubleshooting Tips: the log lists the images found, the band shifts applied, the device used and every image's
time; `--no-register` turns the registration off for comparison.
