# L1B-onboard 1.2.3: from here to Argotec

Internal: keep this folder and its outputs out of the public repository. Do not run prepare_release.py.

All steps from the repository root, in `.venv`. 1.2.3 replaces 1.2.2, which was not sent.

## 1. Test on the Loom v1 samples (CPU, a few minutes)

    unzip -o l1b_onboard_1_2_3.zip
    bash l1b_onboard_1_2_3/run_l1b_1_2_3.sh 2>&1 | tee results/l1b_1_2_3_run.log

Copies the app to `argos_app/burnscar_l1b/` (L1C-flatsat in `argos_app/burnscar/` is left as it is), runs it on the
five Loom chips with and without registration, and prints `compare.txt` and, at the end, the spectral check of every
chip. Peak memory must stay under 512 MB and the app folder under 100 KB.

## 2. Encapsulate and run the SDK test suite (40 s budget)

    bash l1b_onboard_1_2_3/run_sdk_1_2_3.sh

Encapsulates `argos_app/burnscar_l1b`, writes the new task id to `results/l1b_1_2_3/task_id.txt`, puts the app in
`argos_sdk/test_suite/app-to-test/app.zip` (its `models/` and `sample_data/` stay as for 1.2.2) and runs the suite with
`--execution-time-limit-sec 40`. The report is `results/l1b_1_2_3/performance_report.txt`.

## 3. The delivery

    bash l1b_onboard_1_2_3/build_delivery_1_2_3.sh

Builds `deliveries/00_burnt-area-seg_20261210_L1B-onboard/` and its zip (replacing the 1.2.2 build): the app, the
model, the AOIs, the README with the flatsat request on top, and the SDK report. No calibration file.

## 4. After the first runs on real on-board chips (flatsat or orbit)
Each chip's summary gives the median reflectance per band (`spectral_check`). With the ground L1B of the same frame,
`loom_vs_ground.py` gives the scale per band; it goes into a `calibration.json` with one entry per satellite
(`"IMH03": {"gain": [...], "offset": [...], "dn_offset": 0, "provisional": false}`), shipped in the app folder as a
data-only update. `ground_spectra.py` checks that the ground products used are themselves plausible.
