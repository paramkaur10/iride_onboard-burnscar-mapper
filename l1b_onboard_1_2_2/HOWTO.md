# L1B-onboard 1.2.2: from here to Argotec

Internal: keep this folder and its outputs out of the public repository.

## 1. Test on the Loom v1 samples (CPU, a few minutes)
From the repository root, in `.venv`, after `loom_v1_check.py` (it unpacked the samples into `results/loom_v1/unpacked/`):

    unzip -o l1b_onboard_1_2_2.zip
    bash l1b_onboard_1_2_2/run_l1b_1_2_2.sh

This copies the app to `argos_app/burnscar_l1b/` and leaves `argos_app/burnscar/` (L1C-flatsat) as it is. It runs
the app twice on the five Loom chips, once with band registration and once without, and prints `compare.txt`, which shows:
- the shifts the app applied, next to the offsets found by loom_v1_check;
- the time per step;
- the sun elevation and U;
- the fresh burn mapped with and without registration;
- the peak memory, which must stay under 512 MB;
- the size of the app folder, which must stay under 100 KB.

Send `results/l1b_1_2_2/compare.txt` and the two `.log` files.

## 1b. Calibration for the acquisitions we have
    python l1b_onboard_1_2_2/make_calibration.py data/new_test_serco/*1BST*.zip -o calibration_ground_l1b.json
(the package already holds one, made from the same six products). It goes next to the chips, or with --calibration.

## 2. Encapsulate with Argotec's SDK (as in the App Developer Guide, §3.1.3)

    cd argos_sdk
    ls models/       # burnscar_pynas_r2f4.xml, .bin, .mapping must be here (as for 1.1.2)
    python application_encapsulator.py --app_folder_path ../argos_app/burnscar_l1b

This produces `encapsulated_apps/<task_id>.zip` and runs the test on `data_sample/`. Then run the test suite as for
1.1.2 and keep its report as `performance_report.txt`.

## 3. The delivery
Build `deliveries/00_burnt-area-seg_<date>_L1B-onboard/` with the same structure as the 1.1.2 delivery:
- `<task_id>.zip`;
- `model.zip`;
- `aoi/`;
- `README.md`, the one in this folder;
- `performance_report.txt`.

Zip it, the same way notebook 11 and `prepare_release.py` did for 1.1.2.

## 4. With the delivery, ask Argotec
1. **Calibration:** what are the units and bit depth of the Loom v1 values? Some chips go above 4095.
2. **Band order:** please confirm band-0 = PAN and band-1..7 = blue, green, red, RE1, RE2, RE3, NIR.
3. **Layout:** will the application receive chips exactly as in the sample, with this folder and file naming and this
   georeference?
4. **Parameters:** can the acquisition time, sun angles or radiometric gains be passed to the application, for example
   as a `calibration.json` next to the chips?
5. **Flatsat run:** please run this package on the flatsat with L1B chips. We need the time per chip, the summary, and
   if possible the board power while idle and while the app runs.
