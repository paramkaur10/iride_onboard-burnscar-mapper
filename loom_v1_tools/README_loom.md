# Loom v1 sample from Argotec (9 Dec 2026): what to run

Internal note: it repeats Argotec's information, so keep it out of the public repository. The script itself carries none of it.

Loom v1 is the preprocessor on board the HEO satellites, so the images in `heo-l1b.zip` are the input the product
will see in orbit. Argotec's note raises two problems for the paper and the application:

- **Band alignment:** usually 1 to 15 px, and more when Loom fails to read the metadata. Our stress tests need about
  1 px (red edge 5 px off: pooled burn IoU 0.79; 10 px: 0.71, worst acquisition 0.15).
- **Radiometry:** the units and scale of the Loom output are not known. Raw values gave a burn IoU of 0 in the L1B
  test, so the conversion must be checked on these images before anything else.

`loom_v1_check.py` measures both on the sample. It also tests registering the bands inside the application.

## 1. Copy to the server (from the laptop, PowerShell)

    scp $HOME\Downloads\heo-l1b.zip root@10.181.44.218:~/
    scp $HOME\Downloads\loom_v1_tools\loom_v1_check.py root@10.181.44.218:~/

Adjust the paths to wherever the two files are on the laptop.

## 2. Run (on the server, from the repository root: the folder with data/new_test_serco and results/paper_fill)

    mkdir -p data/loom_v1 && mv ~/heo-l1b.zip data/loom_v1/ && mv ~/loom_v1_check.py .
    source .venv/bin/activate          # the environment of the L1B test: rasterio, openvino, scipy, pandas, matplotlib
    tmux new -s loom
    python loom_v1_check.py data/loom_v1/heo-l1b.zip

The first part (inspection, band offsets, conversion, maps of the Loom images) takes minutes, and its
`results/loom_v1/summary.md` is written as soon as it is done. The self-test on the six ground L1B follows: about 100
network runs on the CPU, roughly 30-60 min. To get the first part alone, add `--no-selftest`. To get the inspection
and offsets alone, without the network, add `--no-network`.

If the run stops with "No image with the seven bands was recognised", send `results/loom_v1/inspect.txt`: the reader
then needs adapting to the format. If the band order is guessed wrongly (the summary flags vegetation spectra out of
order), `--band-offset` and `--calibration` override the guesses.

## 3. Send back

    cd results && zip -r ~/loom_v1_results.zip loom_v1 -x 'loom_v1/unpacked/*' 'loom_v1/maps/*'

then, on the laptop: `scp root@10.181.44.218:~/loom_v1_results.zip .`

The zip holds summary.md, the CSVs, inspect.txt, the quick looks and selftest.png: a few MB. The quick looks show HEO
imagery, so keep them inside the team.

## What the script does

1. **Inspect** every file in the zip (zips inside it too): names, metadata lines on calibration, time and geometry,
   and every raster (size, type, georeferencing, value ranges) -> `inspect.txt`.
2. **Band offsets:** every band against red, by phase correlation of gradient images on a grid of 512 px windows,
   with a coarse search at 1/4 resolution for offsets of tens to hundreds of pixels. Translation and affine fits per
   band, and the offsets left after registering. Images larger than about 5,000 px are cut into 4096 x 4096 chips,
   as the application receives them -> `offsets.csv`, `offsets_windows.csv`.
3. **Radiometry:** the script decides what the stored values are:
   - DN with gains in the metadata;
   - float radiance;
   - 12-bit DN without gains, converted with the gains of the ground L1B of the same satellite;
   - none of these: stretched to the ground L1B, for a look only.

   It converts to TOA reflectance with the Table S1 irradiances and U from the file-name date and time (sun at the
   image centre, or at Sicily's centre if there is no georeferencing). It then compares the spectra of vegetation and
   water with the six ground L1B -> `images.csv`.
4. **Flown network** (OpenVINO IR, CPU) on each image as delivered and after registration: maps, burnt area, scars
   of at least 3 ha, and how much the registration changes the map -> `maps/`, `scars.csv`, `quicklooks/`.
5. **EFFIS 2026 perimeters** inside each image, if the image is georeferenced -> `effis.csv`.
6. **Self-test on the six ground L1B**, whose bands are within about 0.2 px. Offsets of 1-15 px are put into the
   bands (plus one draw per scene with one band 40 px off), and the bands are then registered. Burn IoU against the
   map of the aligned bands is reported for:
   - no registration;
   - registration, subpixel;
   - registration by whole pixels;
   - a light version for the application (9 windows of 256 px per band, whole-pixel shifts by array slicing);
   - registration with the true offsets.

   Outputs: `selftest.csv`, `selftest_summary.csv`, `selftest.png`.
7. `summary.md` with the key numbers at the top.

The script was checked on synthetic images with known offsets, in three possible formats:
- product zips with one TIFF per band;
- chips with one radiance file per band;
- an 8-band TIFF cut into chips.

It found offsets of up to 40 px within 0.25 px. The real sample may differ in format or content, which is what this
run will show.

## What it settles for the paper

- Section 2 and Table 1: what the on-board L1B is (Loom v1, values, red edge, georeferencing, band offsets).
- Table 8: R10 (band offsets tolerated up to about 1 px) cannot be met by Loom v1 alone. A new requirement goes in
  its place: register the bands in the application. Its evidence is the self-test and the offsets measured on this
  sample.
- R2 (read the on-board input): whether the conversion holds on Loom output, and with which gains.
- Abstract and conclusions: the co-registration requirement becomes "met by registering the bands on board", if the
  self-test and the Loom images bear it out.
- Section 7.3: the in-orbit demonstration runs the registration step, and logs the offsets it finds.
