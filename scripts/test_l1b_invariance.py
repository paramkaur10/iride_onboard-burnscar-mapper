import glob, json, os, sys
import numpy as np
import rasterio

try:
    import openvino.runtime
except ImportError:
    import openvino
    sys.modules["openvino.runtime"] = openvino

APP_DIR = os.path.abspath("argos_app/burnscar_l1b/app")
sys.path.insert(0, APP_DIR)
import burnscar_app as BA

def normalize_v3(raw_chw: np.ndarray, st: dict) -> np.ndarray:
    gain = np.asarray(st.get("gain", [1.0] * 7), np.float32)[:, None, None]
    offset = np.asarray(st.get("offset", [0.0] * 7), np.float32)[:, None, None]
    sub = raw_chw[:, ::8, ::8].reshape(7, -1)
    mu, sd, z_clip = BA._compute_joint_p10_p90_otsu([sub], gain[:, 0, 0], offset[:, 0, 0], st)
    return np.clip((raw_chw * gain + offset - mu) / sd, -z_clip, z_clip).astype(np.float32)

def run_quick_grid(net, x_chw: np.ndarray) -> np.ndarray:
    _, C, T, _ = net.shape
    _, H, W = x_chw.shape
    out = np.zeros((H, W), dtype=np.uint8)
    for y in range(0, H, T):
        for x in range(0, W, T):
            h, w = min(T, H - y), min(T, W - x)
            patch = np.zeros((1, C, T, T), dtype=np.float32)
            patch[0, :, :h, :w] = x_chw[:, y:y + h, x:x + w]
            logits = np.asarray(net.request.infer({net.inp: patch})[net.out])[0]
            out[y:y + h, x:x + w] = logits.argmax(0)[:h, :w].astype(np.uint8)
    return out

def main():
    print("=== 1. GROUND L1B / L1C PRODUCTS FOUND IN REPO ===")
    candidates = [
        p for p in sorted(glob.glob("**/*L1B*", recursive=True))
        if ".venv/" not in p and "results/v4" not in p and (p.endswith(".zip") or os.path.isdir(p))
    ]
    for c in candidates[:15]:
        print(" ", c)
    if not candidates:
        print("  (No *L1B* folders/zips found in repo root)")

    print("\n=== 2. v3 (scaleinv) RADIOMETRIC PIPELINE INVARIANCE TEST ===")
    xml = "argos_sdk/test_suite/app-to-test/models/burnscar_pynas_r2f4_scaleinv_v3.xml"
    st = json.load(open("argos_app/burnscar_l1b/app/model_input.json"))
    net = BA.Network(xml, device=0, cpu_threads=2)

    b7 = sorted(glob.glob("results/loom_v1/unpacked/**/*_band-7.tif", recursive=True))[0]
    chip_dir, prefix = os.path.dirname(b7), os.path.basename(b7).replace("_band-7.tif", "")
    raw = np.stack(
        [rasterio.open(os.path.join(chip_dir, f"{prefix}_band-{b}.tif")).read(1).astype(np.float32) for b in range(1, 8)],
        axis=0,
    )
    print(f"Test chip: {os.path.basename(chip_dir)} / {prefix} | norm={st.get('norm')}")

    # Baseline (Loom v1 raw values)
    base = run_quick_grid(net, normalize_v3(raw, st))

    # Simulated newer onboard L1B / ground L1B pipeline regimes
    rng = np.random.default_rng(7)
    per_band_g = rng.uniform(0.6, 1.8, size=(7, 1, 1)).astype(np.float32)
    per_band_o = rng.uniform(5.0, 50.0, size=(7, 1, 1)).astype(np.float32)

    tests = [
        ("Global scale 0.053x (TOA radiance, k=18.7->1.0)", raw / 18.7),
        ("Global scale 10.0x (higher DN range)", raw * 10.0),
        ("Per-band random gain (0.6x-1.8x) + offset", raw * per_band_g + per_band_o),
        ("Non-linear gamma=1.15 (calibration distortion)", np.power(np.maximum(raw, 0.0), 1.15)),
    ]

    for name, mod_raw in tests:
        pred = run_quick_grid(net, normalize_v3(mod_raw, st))
        agree = (pred == base).mean() * 100.0
        b_base = (base == 1) | (base == 2)
        b_pred = (pred == 1) | (pred == 2)
        inter = (b_base & b_pred).sum()
        union = (b_base | b_pred).sum()
        iou = (inter / union) if union > 0 else 1.0
        print(f"  {name:48s} | pixel_agree={agree:6.2f}% | burn_IoU={iou:.4f}")

    net.close()

if __name__ == "__main__":
    main()
