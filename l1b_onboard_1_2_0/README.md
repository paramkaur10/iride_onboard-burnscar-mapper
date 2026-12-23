# Burn-scar mapper (PyNAS), L1B-onboard 1.2.0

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

## What the application does with each chip (new in 1.2.0)
1. Band registration. Loom v1 leaves the bands 1-15 px apart; the network needs them within about 1 px. Each band's
   offset against red is measured by phase correlation on 3 x 3 windows of 384 x 384 px and the band is moved by the
   whole-pixel offset while the chip is read (no extra copy of the chip in memory). Pixels left without data by a
   move are marked as no data. About 0.3 s per chip on a desktop CPU.
2. Conversion to top-of-atmosphere reflectance, per band: reflectance = pi x U x (gain x (value - 1) + offset) /
   E_sun. U = d^2 / sin(sun elevation) is computed on board from the acquisition time (in the product folder name)
   and the sun at the chip centre (from the chip's georeference). Gain and offset are PROVISIONAL (median of six
   ground L1B products): the radiance scale of the Loom v1 values is not known yet. A `calibration.json` placed next
   to the chips (keys: gain, offset, esun, dn_offset, u or sun_elevation; one set for all chips, or one per product
   folder name) replaces them without rebuilding the application.
3. The network on the Myriad X, as in 1.1.2.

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
Known Limitations: whole-pixel registration leaves up to 0.5 px; where the offset varies across a chip by more than
2 px (seen in low-sun winter images), the summary flags it. False alarms on dark terrain and cloud shadows;
low-severity or partly regrown burns can be missed.
Runtime: ARG2 = 1 runs the network on the Myriad X; if the MYRIAD plugin cannot be opened, the application runs on the
CPU and records it in the summary. Time per chip: see the SDK test report of this release.
Troubleshooting Tips: the log lists the images found, the band shifts applied, the device used and every image's
time; `--no-register` turns the registration off for comparison.
