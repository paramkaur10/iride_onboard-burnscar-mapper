#!/usr/bin/env python3
"""What the RSE paper needs from the data we already have, in one run (start it in tmux and leave it):

 1. Noise of HEO over open sea (IMH06, IMH08), per band, in L1B (each band on its own grid) and in L1C.
 2. L1B against L1C again, with IRIDE's U = d^2 / cos(sun zenith) and three L1B variants: native pixel (about 2.85 m,
    as on board), U of the L1C metadata, and resampled to the 2.5 m pixel of training before the network. Then the
    stress test, now also with noise in multiples of the measured noise and with the red edge as on board (not binned).
 3. Burn-class agreement, for the paper to lead with: flatsat (Myriad X) against the ground run of the same chips,
    and L1B against L1C (IoU, precision, recall, F1 of the burn class, pooled).
 4. For the next step (training with augmentation): the training code and the results of the trainings in the
    repository, listed in training_inventory.txt. It is written first, within a minute: send me that file.

    python paper_prep.py 2>&1 | tee results/paper_prep_log.txt         # everything, results in results/paper_prep/
    python paper_prep.py --steps 3,4                                    # only some steps

Run it from the repository, with l1b_l1c_test.py (version 3) next to it. Steps 1-2 take hours (CPU); 3-4 minutes.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BURN = [1, 2]
CLASSES = ["clear", "fresh", "old", "cloud", "shadow", "water"]
LIMITS = ("ArgOS App Developer Guide (ARG-IT-USM-E-AOS-250001, issue 2, 17/02/2026), section 7 'Performance test': "
          "model size limit 5 MB; app size limit 100 KB; RAM at most 512 MB; at most 2 CPU cores (85%); output at most "
          "100 MB; execution time depends on the application.")


def burn_scores(cm):
    """Burn (fresh or old) of the map in the columns against the map in the rows, from a 6 x 6 confusion matrix."""
    cm = np.asarray(cm, dtype=np.int64)
    inter = int(cm[np.ix_(BURN, BURN)].sum())
    ref, test = int(cm[BURN, :].sum()), int(cm[:, BURN].sum())
    union = ref + test - inter
    out = dict(pixels=int(cm.sum()), same_class=float(np.trace(cm) / max(cm.sum(), 1)),
               burn_iou=inter / union if union else np.nan, burn_f1=2 * inter / (ref + test) if ref + test else np.nan,
               burn_precision=inter / test if test else np.nan, burn_recall=inter / ref if ref else np.nan,
               burn_px_rows=ref, burn_px_cols=test)
    for k, c in enumerate(CLASSES):
        i, u = cm[k, k], cm[k, :].sum() + cm[:, k].sum() - cm[k, k]
        out[f"iou_{c}"] = float(i / u) if u else np.nan
    return out


# ---- steps 1 and 2 ----------------------------------------------------------------------------------------------------
def l1b_steps(a, out, steps):
    import l1b_l1c_test as T
    if not hasattr(T, "measure_noise"):
        raise SystemExit("l1b_l1c_test.py is an older version: put version 3 next to this script")
    net = T.load_network(a.root, a.model, a.settings)
    sigma = None
    if 1 in steps:
        sigma = T.measure_noise(a.folder, out, net, a.only)
    elif (out / "stress_noise_sigma.json").exists():
        sigma = np.asarray(list(json.load(open(out / "stress_noise_sigma.json")).values()), np.float32)
    if 2 in steps:
        T.run(a.folder, out, net, a.root, a.only, do_stress=True, sigma=sigma)


# ---- step 3 ------------------------------------------------------------------------------------------------------------
def flatsat_agreement(out, flatsat_dir):
    """Burn agreement between the flatsat maps and the ground run, assembled as in the flatsat report."""
    try:
        import burnscar.flatsat_report as FR
    except Exception as e:
        print(f"burnscar.flatsat_report not importable ({e}): flatsat agreement skipped")
        return None
    try:
        from burnscar import labels as L
    except Exception:
        L = None
    run_dir = Path(flatsat_dir)
    zips = sorted(run_dir.glob("service_argos_*.zip"))
    if not zips:
        print(f"no service_argos_*.zip in {run_dir}: flatsat agreement skipped")
        return None
    run = FR.load_run(zips[0], run_dir)
    ground_dir = next((p for p in (Path("deliveries/flatsat_dryrun/output/L1C-flatsat"), Path("results/argos_record"))
                       if p.exists()), None)
    ground = FR.ground_maps(ground_dir, run["summary"].get("version"))
    if not ground or not ground[0]:
        print("no ground run of the same chips found: flatsat agreement skipped")
        return None
    rows, total = [], np.zeros((6, 6), np.int64)
    for tag in run["chips"].tag.unique():
        sc = FR.assemble(run, tag, "data", ground, L)
        if sc is None:
            continue
        _, cm = FR.agreement(sc)
        if cm is None:
            continue
        total += cm
        rows.append(dict(scene=tag, **burn_scores(cm)))
    if not rows:
        return None
    rows.append(dict(scene="all", **burn_scores(total)))
    d = pd.DataFrame(rows)
    d.to_csv(out / "flatsat_vs_ground.csv", index=False)
    print("\nflatsat (columns) against the ground run (rows):\n"
          + d.set_index("scene")[["pixels", "same_class", "burn_iou", "burn_f1", "burn_precision", "burn_recall",
                                  "burn_px_rows", "burn_px_cols"]].round(4).to_string())
    return d


def l1b_agreement(out):
    """L1B against L1C, burn class: per acquisition and pooled, for the three L1B variants (from step 2)."""
    s, v = out / "summary.csv", out / "l1b_variants.csv"
    if not s.exists():
        print(f"{s} not found: run step 2 first")
        return None
    S = pd.read_csv(s)
    rows = []
    for name in ("u_calc", "u_l1c", "u_calc_2p5m"):
        cols = {k: f"l1b_{name}_{k}" for k in ("same_class", "burn_iou", "burn_precision", "burn_recall", "burn_f1",
                                               "burn_ha_on_l1c_grid")}
        if not all(c in S for c in cols.values()):
            continue
        for _, r in S.iterrows():
            rows.append(dict(variant=name, scene=r["scene"], l1c_burn_ha=r.get("l1c_burn_ha"),
                             **{k: r[c] for k, c in cols.items()}))
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d.to_csv(out / "l1b_vs_l1c_burn.csv", index=False)
    print("\nL1B against L1C, burn class, per acquisition:\n"
          + d.pivot_table(index="scene", columns="variant", values=["burn_iou", "burn_f1"]).round(3).to_string())
    if v.exists():
        print("\npooled:\n" + pd.read_csv(v).set_index("variant").round(3).T.to_string())
    return d


# ---- step 4 ------------------------------------------------------------------------------------------------------------
SKIP = {".git", ".venv", "venv", "env", "__pycache__", ".ipynb_checkpoints", "node_modules", "site-packages", "data",
        "paper_prep"}
CODE_TERMS = re.compile(r"def train|Trainer|DataLoader|Dataset\b|augment|distil|seed|NSGA|pynas|optimizer|lr_sched|"
                        r"segmentation_models_pytorch|smp\.|torch\.save|export|openvino|max_steps|epochs", re.I)
RESULT_NAME = re.compile(r"seed|metric|history|eval|score|iou|summary|result|leaderboard|log|config|hparam|search", re.I)
RESULT_EXT = {".csv", ".json", ".yaml", ".yml", ".txt", ".log", ".tsv"}
MODEL_EXT = {".pt", ".pth", ".ckpt", ".onnx", ".xml", ".bin", ".safetensors"}


def _skip(p):
    return any(part in SKIP or part.startswith(".") and part not in (".",) for part in p.parts[:-1])


def _cell_text(nb):
    try:
        js = json.load(open(nb))
        return "\n".join("".join(c.get("source", [])) for c in js.get("cells", []) if c.get("cell_type") == "code")
    except Exception:
        return ""


def _describe(p):
    try:
        if p.stat().st_size > 20e6:
            return "(large, not read)"
        if p.suffix in (".csv", ".tsv"):
            with open(p, errors="replace") as f:
                head = f.readline().strip()
                n = sum(1 for _ in f)
            return f"columns: {head[:300]} | {n} rows"
        if p.suffix == ".json":
            js = json.load(open(p))
            if isinstance(js, dict):
                return "keys: " + ", ".join(list(map(str, js))[:25])
            return f"list of {len(js)}"
        if p.suffix in (".yaml", ".yml", ".txt", ".log"):
            with open(p, errors="replace") as f:
                return "first lines: " + " / ".join(l.strip() for l in f.readlines()[:4])[:300]
    except Exception as e:
        return f"(not readable: {e})"
    return ""


def training_inventory(out, root="."):
    root = Path(root)
    L = ["# Where the 5 MB model limit comes from", LIMITS, "", "# Environment"]
    for cmd in (["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv"],
                [sys.executable, "-c", "import sys; print('python', sys.version.split()[0])"],
                [sys.executable, "-c", "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"],
                [sys.executable, "-c", "import segmentation_models_pytorch as s; print('smp', s.__version__)"],
                [sys.executable, "-c", "import openvino as o; print('openvino', o.__version__)"],
                ["git", "log", "--oneline", "-25"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            L.append(f"$ {' '.join(cmd[:3])}...\n{(r.stdout or r.stderr).strip()}")
        except Exception as e:
            L.append(f"$ {' '.join(cmd[:3])}: {e}")
    L += ["", "# Code (scripts, notebooks, configs) and the training terms they contain"]
    n = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or _skip(p.relative_to(root)) or p.suffix not in (".py", ".ipynb", ".yaml", ".yml", ".toml",
                                                                                ".cfg", ".sh"):
            continue
        text = _cell_text(p) if p.suffix == ".ipynb" else p.read_text(errors="replace") if p.stat().st_size < 3e6 else ""
        terms = sorted({m.group(0).lower() for m in CODE_TERMS.finditer(text)})
        L.append(f"{p.relative_to(root)}  ({p.stat().st_size // 1024} kB)" + (f"  <- {', '.join(terms)}" if terms else ""))
        n += 1
        if n >= 400:
            L.append("... (cut at 400)")
            break
    L += ["", "# Results and models (results/, models/, runs/, outputs/, checkpoints/, logs/, deliveries/)"]
    n = 0
    for base in ("results", "models", "runs", "outputs", "checkpoints", "logs", "lightning_logs", "wandb", "deliveries",
                 "experiments"):
        b = root / base
        if not b.exists():
            continue
        for p in sorted(b.rglob("*")):
            if not p.is_file() or "paper_prep" in p.parts or ".ipynb_checkpoints" in p.parts:
                continue
            if p.suffix in MODEL_EXT or (p.suffix in RESULT_EXT and RESULT_NAME.search(p.name)):
                L.append(f"{p.relative_to(root)}  ({p.stat().st_size / 1e6:.2f} MB)  {_describe(p)}")
                n += 1
                if n >= 600:
                    L.append("... (cut at 600)")
                    break
    (out / "training_inventory.txt").write_text("\n".join(L) + "\n")
    print(f"\ntraining inventory: {out / 'training_inventory.txt'} ({len(L)} lines); 5 MB limit: {LIMITS}")


# ---- summary -----------------------------------------------------------------------------------------------------------
def write_summary(out):
    parts = [f"# Paper preparation: results ({time.strftime('%Y-%m-%d %H:%M')})", ""]

    def block(title, path, fn):
        if path.exists():
            try:
                parts.extend([f"## {title}", "```", fn(pd.read_csv(path)), "```", ""])
            except Exception as e:
                parts.extend([f"## {title}", f"({path.name} not readable: {e})", ""])
    block("Noise over open sea (reflectance, mean of the acquisitions)", out / "noise.csv",
          lambda d: d.pivot_table(index="band", columns="level", values=["sigma", "level", "snr"]).round(5).to_string())
    block("U factor: IRIDE's formula against the U in the L1C", out / "summary.csv",
          lambda d: d.set_index("scene")[[c for c in ("d2", "sun_elevation_l1c", "u_calc", "u_l1c", "u_calc_over_l1c",
                                                      "sun_elevation_implied_by_u_l1c") if c in d]].round(4).to_string())
    block("L1B against L1C, burn class, pooled over the acquisitions", out / "l1b_variants.csv",
          lambda d: d.set_index("variant").round(3).T.to_string())
    block("L1B against L1C, burn class, per acquisition", out / "l1b_vs_l1c_burn.csv",
          lambda d: d.pivot_table(index="scene", columns="variant", values=["burn_iou", "burn_f1"]).round(3).to_string())
    block("Stress test (per acquisition and variant)", out / "stress.csv",
          lambda d: d.groupby(["group", "variant"], sort=False).apply(
              lambda g: pd.Series(dict(burn_iou_pooled=g.burn_inter_px.sum() / max(g.burn_union_px.sum(), 1),
                                       burn_iou_worst=g.burn_iou.min(),
                                       burn_area_ratio=g.burn_ha.sum() / max(g.burn_ha_proper.sum(), 1e-9)))
          ).round(3).to_string())
    block("Flatsat against the ground run", out / "flatsat_vs_ground.csv",
          lambda d: d.set_index("scene").round(4).to_string())
    parts += ["## Model size limit", LIMITS, ""]
    (out / "summary.md").write_text("\n".join(parts))
    print(f"\nsummary: {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/new_test_serco", help="the L1B and L1C zips")
    ap.add_argument("--out", default="results/paper_prep")
    ap.add_argument("--steps", default="1,2,3,4", help="which steps, e.g. 1,2 or 3,4")
    ap.add_argument("--only", help="only the acquisitions whose name contains this (steps 1-2)")
    ap.add_argument("--model", help="the IR (.xml); default: burnscar_pynas_r2f4.xml of the delivery")
    ap.add_argument("--settings", help="model_input.json; default: the one of the L1C delivery")
    ap.add_argument("--root", default=".", help="the repository")
    ap.add_argument("--flatsat", default="results/flatsat_20261123", help="folder with Argotec's service_argos_*.zip")
    a = ap.parse_args()
    steps = {int(x) for x in a.steps.split(",") if x.strip()}
    for d in (Path.cwd(), Path(a.root).resolve()):                     # the repository's packages (burnscar)
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if 4 in steps:                                  # first: seconds, so that it can be sent while the rest runs
        training_inventory(out, a.root)
    if 3 in steps:
        flatsat_agreement(out, a.flatsat)
    if steps & {1, 2}:
        l1b_steps(a, out, steps)
    if 3 in steps:
        l1b_agreement(out)
    write_summary(out)
    print(f"\ndone in {(time.time() - t0) / 3600:.1f} h; send me {out / 'summary.md'} and {out / 'training_inventory.txt'}")


if __name__ == "__main__":
    main()
