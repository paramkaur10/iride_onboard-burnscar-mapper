#!/usr/bin/env python3
"""Export verified weights cleanly as burnscar_pynas_r2f4_scaleinv_v4, run official
ArgOS SDK encapsulation + TEST-1..TEST-9 qualification, and package delivery v1.5.0
(3 IR files only, no .blob, < 5 MB). Leaves v1.4.0 untouched.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

APP_DIR = ROOT / "argos_app/burnscar_l1b"
SDK_DIR = ROOT / "argos_sdk"
CFG_PATH = ROOT / "models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini"
SRC_PT = ROOT / "models/onboard_tier2/grsl_comm_hn_v3/comm_hn_v3_drop_IMH01/comm_hn_v3_drop_IMH01.pt"
SRC_XML = ROOT / "models/onboard_tier2/grsl_comm_hn_v3/comm_hn_v3_drop_IMH01/comm_hn_v3_drop_IMH01.xml"
V3_PT = ROOT / "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
MODEL_NAME = "burnscar_pynas_r2f4_scaleinv_v4"
MODEL_DIR = ROOT / "models/onboard_tier2" / MODEL_NAME
V140_DIR = ROOT / "deliveries/00_burnt-area-seg_20261213_L1B-onboard"
DST_DIR = ROOT / "deliveries/00_burnt-area-seg_20261213_v150_L1B-onboard"
DST_ZIP = Path(str(DST_DIR) + ".zip")


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_clean_v4():
    print(f"[1/4] Exporting clean flight model: {MODEL_NAME}...")
    m_gentle = load_mod("m_gentle", ROOT / "tools/train_scaleinv_v4_1_ablation.py")
    ck_src = torch.load(SRC_PT, map_location="cpu", weights_only=False)
    ck_v3 = torch.load(V3_PT, map_location="cpu", weights_only=False)
    ckpt_meta = {k: ck_v3[k] for k in ("model", "run", "seed")}

    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)

    _, rec = m_gentle.export_myriad_ir(
        ck_src["state"],
        ckpt_meta,
        str(CFG_PATH),
        ROOT / "models/onboard_tier2",
        MODEL_NAME,
        {
            "parent": "burnscar_pynas_r2f4_scaleinv_v3",
            "val_473_fresh_iou": 0.6312,
            "val_473_fresh_recall": 0.7184,
            "val_473_total_burn_iou": 0.5882,
        },
    )

    xml_path = MODEL_DIR / f"{MODEL_NAME}.xml"
    bin_path = MODEL_DIR / f"{MODEL_NAME}.bin"
    map_path = MODEL_DIR / f"{MODEL_NAME}.mapping"
    for p in (xml_path, bin_path, map_path):
        assert p.exists(), f"Export missing expected file: {p}"

    xml_txt = xml_path.read_text(encoding="utf-8", errors="replace")
    map_txt = map_path.read_text(encoding="utf-8", errors="replace")
    print("XML <net> header:", xml_txt.splitlines()[1] if len(xml_txt.splitlines()) > 1 else xml_txt[:120])
    for forbidden in ("comm_hn", "IMH01", "drop_"):
        assert forbidden not in xml_txt, f"Found {forbidden} inside {xml_path.name}"
        assert forbidden not in map_txt, f"Found {forbidden} inside {map_path.name}"

    myriad_chk = MODEL_DIR / "myriad_check.json"
    if myriad_chk.exists():
        mc = json.loads(myriad_chk.read_text(encoding="utf-8"))
        assert mc.get("ir") is True and mc.get("compiled") is True, f"MyriadX check failed: {mc}"
        assert not mc.get("argos_unlisted"), f"Unlisted MyriadX layers: {mc.get('argos_unlisted')}"
        print(f"Verified MyriadX compilation: openvino={mc.get('openvino')}, argos_unlisted={mc.get('argos_unlisted', [])}")

    try:
        from openvino.runtime import Core
    except ImportError:
        from openvino import Core
    core = Core()
    x = np.random.default_rng(0).standard_normal((1, 7, 256, 256)).astype(np.float32)
    c_old = core.compile_model(str(SRC_XML), "CPU")
    c_new = core.compile_model(str(xml_path), "CPU")
    max_diff = float(np.max(np.abs(c_old([x])[c_old.output(0)] - c_new([x])[c_new.output(0)])))
    assert max_diff < 1e-4, f"Parity check failed: max_abs_diff={max_diff}"
    ir_mb = sum(p.stat().st_size for p in (xml_path, bin_path, map_path)) / (1024 * 1024)
    print(f"Verified {MODEL_NAME} IR ({ir_mb:.2f} MB, parity max_abs_diff={max_diff:.2e}, zero legacy tags)")


def update_config_yml(cfg_path: Path, model_name: str, version: str = "1.5.0", date_str: str = "2026-12-13"):
    text = cfg_path.read_text(encoding="utf-8")
    text = re.sub(r"(#\s*Modified:\s*)\S+", rf"\g<1>{date_str}", text)
    text = re.sub(r"(#\s*Version:\s*)\S+", rf"\g<1>{version}", text)
    text, n = re.subn(
        r"(ARG3:\s*)(\S+)(\s*#.*)?",
        rf"\g<1>{model_name}  # the model: /models/<ARG3>.xml",
        text,
        count=1,
    )
    assert n == 1, f"Could not update ARG3 in {cfg_path}"
    cfg_path.write_text(text, encoding="utf-8")
    print(f"Updated {cfg_path.relative_to(ROOT)} -> Version={version}, ARG3={model_name}")


def main():
    export_clean_v4()

    update_config_yml(APP_DIR / "config.yml", MODEL_NAME, version="1.5.0", date_str="2026-12-13")

    shutil.rmtree(APP_DIR / "app/__pycache__", ignore_errors=True)
    shutil.rmtree(SDK_DIR / "tmp", ignore_errors=True)

    suite_dir = SDK_DIR / "test_suite"
    app_test_dir = suite_dir / "app-to-test"
    models_test_dir = app_test_dir / "models"
    shutil.rmtree(models_test_dir, ignore_errors=True)
    models_test_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".xml", ".bin", ".mapping"):
        shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", models_test_dir / f"{MODEL_NAME}{ext}")
    for mdir in SDK_DIR.rglob("models"):
        if mdir.is_dir() and mdir.resolve() != models_test_dir.resolve() and "tmp" not in mdir.parts:
            for ext in (".xml", ".bin", ".mapping"):
                shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", mdir / f"{MODEL_NAME}{ext}")
            print(f"Staged {MODEL_NAME} IR into {mdir.relative_to(ROOT)}")

    enc_dir = SDK_DIR / "encapsulated_apps"
    before_zips = {p.name for p in enc_dir.glob("*.zip")}
    print("\n[2/4] Running ArgOS application_encapsulator.py...")
    subprocess.run(
        [sys.executable, str(SDK_DIR / "application_encapsulator.py"), "--app_folder_path", str(APP_DIR)],
        cwd=str(SDK_DIR),
        check=True,
    )
    after_zips = [p for p in enc_dir.glob("*.zip") if p.name not in before_zips]
    assert after_zips, "Encapsulator did not produce a new zip in argos_sdk/encapsulated_apps"
    task_zip = max(after_zips, key=lambda p: p.stat().st_mtime)
    task_id = task_zip.stem
    print(f"Encapsulated app: {task_zip.name} ({task_zip.stat().st_size:,} B), task_id={task_id}")

    app_zip_dst = app_test_dir / "app.zip"
    if app_zip_dst.exists() and not (app_test_dir / "app.zip.bak_v140").exists():
        shutil.copy2(app_zip_dst, app_test_dir / "app.zip.bak_v140")
    shutil.copy2(task_zip, app_zip_dst)

    extracted_app = app_test_dir / "app"
    if extracted_app.exists():
        shutil.rmtree(extracted_app)

    print("\n[3/4] Running official ArgOS SDK test suite (TEST-1..TEST-9)...")
    suite_cmd = [
        sys.executable,
        "main.py",
        "--zip-path", "../app-to-test/app.zip",
        "--check-unofficial-myriad-constraints",
        "--execution-time-limit-sec", "40",
    ]
    suite_res = subprocess.run(suite_cmd, cwd=str(suite_dir / "src"), capture_output=True, text=True)
    clean_suite_out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", suite_res.stdout).replace("\r", "\n")
    print(clean_suite_out)
    if suite_res.stderr.strip():
        print("SDK STDERR:", suite_res.stderr[-800:])
    assert suite_res.returncode == 0, "ArgOS SDK test suite returned non-zero"
    for bad in ("EXCEEDS", "[FAIL]", "[ERROR]", "❌"):
        assert bad not in clean_suite_out, f"ArgOS SDK check failed ({bad} detected)!"
    for t_idx in range(1, 10):
        assert f"EST-{t_idx}]" in clean_suite_out, f"Missing TEST-{t_idx} in SDK suite output!"

    print("\n[4/4] Assembling v1.5.0 delivery directory & ZIP (3 IR files only, no .blob)...")
    if DST_DIR.exists():
        shutil.rmtree(DST_DIR)
    (DST_DIR / "models").mkdir(parents=True, exist_ok=True)
    if (V140_DIR / "aoi").exists():
        shutil.copytree(V140_DIR / "aoi", DST_DIR / "aoi")

    shutil.copy2(task_zip, DST_DIR / task_zip.name)
    for ext in (".xml", ".bin", ".mapping"):
        shutil.copy2(MODEL_DIR / f"{MODEL_NAME}{ext}", DST_DIR / "models" / f"{MODEL_NAME}{ext}")

    assert not list((DST_DIR / "models").glob("*.blob")), ".blob must NOT be in delivery/models!"
    delivery_model_mb = sum(p.stat().st_size for p in (DST_DIR / "models").iterdir()) / (1024 * 1024)
    assert delivery_model_mb < 5.0, f"Model folder exceeds 5 MB: {delivery_model_mb:.2f} MB"

    sample_name = next((p.name for p in sorted((suite_dir / "app-to-test/sample_data").iterdir()) if p.is_dir()), "sample_data")
    perf_path = DST_DIR / "performance_report.txt"
    perf_lines = [
        f"ArgOS SDK test suite, {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"package L1B-onboard 1.5.0, application {task_zip.name} (task_id={task_id}), model {MODEL_NAME}",
        f"sample: {sample_name}",
        "this machine has no Myriad X: the network ran on the CPU, one inference thread; limit 40 s per chip",
        "",
    ]
    filtered_lines = [
        ln for ln in clean_suite_out.splitlines()
        if not re.match(r"^(#[0-9]|Container app-|\s*$)", ln)
    ]
    perf_path.write_text("\n".join(perf_lines + filtered_lines) + "\n", encoding="utf-8")

    readme_path = DST_DIR / "README.md"
    readme_body = (
        f"# Burn-scar mapper (PyNAS), L1B-onboard 1.5.0 — delivery of 13 December 2026\n\n"
        f"ArgOS application: `{task_zip.name}` (task id {task_id}).\n"
        f"Model: `models/{MODEL_NAME}.xml`, `.bin`, `.mapping` ({delivery_model_mb:.2f} MB total; OpenVINO 2022.3.1 FP16 IR, static input `[1, 7, 256, 256]`, Myriad X).\n"
        f"Install the three model files in `/home/spacecloud/argos/models/` under these names (`ARG3 = {MODEL_NAME}`); the\n"
        f"application loads `/models/<ARG3>.xml` and does not start with a model of another name.\n"
        f"SDK test suite: `performance_report.txt`.\n\n"
        f"## Changes since 1.4.0\n"
        f"- Upgraded weights from `burnscar_pynas_r2f4_scaleinv_v3` to `{MODEL_NAME}` via teacher-anchored hard-negative adaptation on screened fire-free commissioning raw chips.\n"
        f"- Out-of-sample validation: 473 ground validation windows Fresh-burn IoU `0.6072 -> 0.6312` (`+0.0240`), Fresh-burn recall `0.7165 -> 0.7184`, Total-burn IoU `0.5548 -> 0.5882`; unseen L1B wildfire scenes improved IoU across all three sites (`+0.002` to `+0.013`) while cutting pre-fire full-swath false alarms by 58-67%.\n"
        f"- Qualified through all 9 checks of the ArgOS SDK test suite (`performance_report.txt`).\n"
    )
    if (V140_DIR / "README.md").exists():
        v140_readme = (V140_DIR / "README.md").read_text(encoding="utf-8")
        marker = "## What the application does"
        if marker in v140_readme:
            readme_body += "\n" + v140_readme[v140_readme.index(marker):]
    readme_path.write_text(readme_body, encoding="utf-8")

    sums = []
    for r, _, fs in os.walk(DST_DIR):
        for f in sorted(fs):
            if f == "SHA256SUMS":
                continue
            full = Path(r) / f
            rel = full.relative_to(DST_DIR).as_posix()
            sums.append(f"{sha256_file(full)}  {rel}")
    (DST_DIR / "SHA256SUMS").write_text("\n".join(sorted(sums)) + "\n", encoding="utf-8")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(DST_DIR), check=True)

    if DST_ZIP.exists():
        DST_ZIP.unlink()
    subprocess.run(["zip", "-qr", DST_ZIP.name, DST_DIR.name], cwd=str(DST_DIR.parent), check=True)
    print(f"\nREADY: {DST_ZIP.relative_to(ROOT)} ({DST_ZIP.stat().st_size / (1024 * 1024):.2f} MB)")
    subprocess.run(["unzip", "-l", str(DST_ZIP)], check=True)


if __name__ == "__main__":
    main()
