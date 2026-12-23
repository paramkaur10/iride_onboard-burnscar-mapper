import types, sys
try:
    import openvino.runtime
except ImportError:
    import openvino
    sys.modules['openvino.runtime'] = openvino
import glob
import json
import os
import sys
import time
import numpy as np
import rasterio
from PIL import Image
from scipy.ndimage import uniform_filter

# Reuse your existing burnscar_l1b app helpers without modifying v1.3.0
APP_DIR = os.path.abspath("argos_app/burnscar_l1b/app")
sys.path.insert(0, APP_DIR)
import burnscar_app as BA

PAL = np.array(
    [
        [190, 190, 190],  # 0: clear
        [230,  30,  30],  # 1: fresh burn
        [140,  70,  20],  # 2: old burn
        [255, 255, 255],  # 3: cloud
        [ 60,  60,  60],  # 4: shadow
        [ 40,  90, 230],  # 5: water
    ]
    + [[0, 0, 0]] * 250,
    dtype=np.uint8,
)


def softmax_np(logits_chw: np.ndarray) -> np.ndarray:
    x = logits_chw.astype(np.float32)
    x = x - np.max(x, axis=0, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(np.sum(e, axis=0, keepdims=True), 1e-8)


def make_hann2d(tile: int = 256, floor: float = 0.05) -> np.ndarray:
    w1 = np.maximum(np.hanning(tile).astype(np.float32), floor)
    return (w1[:, None] * w1[None, :]).astype(np.float32)


def fast_cloud_shadow_guard(cls_map: np.ndarray, halo_px: int = 9) -> np.ndarray:
    """
    Fast (<0.5s on 4096x4096) separable box-filter halo around cloud (3) and shadow (4).
    Reclassifies burn (1, 2) pixels immediately hugging cloud/shadow edges.
    """
    out = cls_map.copy()
    is_burn = (out == 1) | (out == 2)
    near_cloud = uniform_filter((out == 3).astype(np.float32), size=halo_px) > 0.01
    near_shadow = uniform_filter((out == 4).astype(np.float32), size=halo_px) > 0.01
    out[is_burn & near_cloud] = 3
    out[is_burn & (~near_cloud) & near_shadow] = 4
    return out


def load_chip_7bands(chip_dir: str, chip_prefix: str) -> np.ndarray:
    bands = []
    for b in range(1, 8):
        p = os.path.join(chip_dir, f"{chip_prefix}_band-{b}.tif")
        with rasterio.open(p) as ds:
            bands.append(ds.read(1).astype(np.float32))
    return np.stack(bands, axis=0)  # (7, H, W)


def normalize_chip(raw_chw: np.ndarray, st: dict) -> np.ndarray:
    gain = np.asarray(st.get("gain", [1.0] * 7), np.float32)[:, None, None]
    offset = np.asarray(st.get("offset", [0.0] * 7), np.float32)[:, None, None]
    if st.get("norm") == "joint_p10_p90_otsu":
        sub = raw_chw[:, ::8, ::8].reshape(7, -1)
        mu, sd, z_clip = BA._compute_joint_p10_p90_otsu([sub], gain[:, 0, 0], offset[:, 0, 0], st)
        x = (raw_chw * gain + offset - mu) / sd
        return np.clip(x, -z_clip, z_clip).astype(np.float32)
    mean = np.asarray(st["mean"], np.float32)[:, None, None]
    std = np.asarray(st["std"], np.float32)[:, None, None]
    return ((raw_chw * gain + offset - mean) / std).astype(np.float32)


def run_tiled_openvino(net, x_chw: np.ndarray, stride: int = 192, blend: bool = True) -> np.ndarray:
    _, C, T, _ = net.shape
    _, H, W = x_chw.shape
    num_classes = int(net.out.shape[1])

    pad_h = max(0, T - H) if H < T else ((stride - ((H - T) % stride)) % stride)
    pad_w = max(0, T - W) if W < T else ((stride - ((W - T) % stride)) % stride)
    xp = np.pad(x_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    _, Hp, Wp = xp.shape

    ys = list(range(0, max(1, Hp - T + 1), stride))
    xs = list(range(0, max(1, Wp - T + 1), stride))
    if ys[-1] != Hp - T:
        ys.append(Hp - T)
    if xs[-1] != Wp - T:
        xs.append(Wp - T)

    if not blend:
        out = np.zeros((Hp, Wp), dtype=np.uint8)
        for y in ys:
            for x in xs:
                patch = np.ascontiguousarray(xp[:, y:y + T, x:x + T][None, ...])
                logits = np.asarray(net.request.infer({net.inp: patch})[net.out])[0]
                out[y:y + T, x:x + T] = logits.argmax(0).astype(np.uint8)
        return out[:H, :W]

    prob_sum = np.zeros((num_classes, Hp, Wp), dtype=np.float32)
    weight_sum = np.zeros((1, Hp, Wp), dtype=np.float32)
    win = make_hann2d(T)[None, :, :]

    for y in ys:
        for x in xs:
            patch = np.ascontiguousarray(xp[:, y:y + T, x:x + T][None, ...])
            logits = np.asarray(net.request.infer({net.inp: patch})[net.out])[0]
            probs = softmax_np(logits)
            prob_sum[:, y:y + T, x:x + T] += probs * win
            weight_sum[:, y:y + T, x:x + T] += win

    avg = (prob_sum / np.maximum(weight_sum, 1e-6))[:, :H, :W]
    return avg.argmax(0).astype(np.uint8)


def main():
    xmls = ["argos_sdk/test_suite/app-to-test/models/burnscar_pynas_r2f4_scaleinv_v3.xml"]
    jsons = ["argos_app/burnscar_l1b/app/model_input.json"]
    if not xmls or not jsons:
        print("Could not find model .xml or model_input.json under argos_app/burnscar_l1b/")
        return

    st = json.load(open(jsons[0]))
    net = BA.Network(xmls[0], device=0, cpu_threads=2)
    print(f"Loaded model: {xmls[0]} | device={net.device} | shape={net.shape}")

    band7_files = sorted(glob.glob("results/loom_v1/unpacked/**/*_band-7.tif", recursive=True))
    if not band7_files:
        print("No unpacked Loom v1 chips found.")
        return

    px_ha = (2.83 ** 2) / 10_000.0
    out_dir = "results/v4_seamless_real"

    # Run on first 2 chips (or all if you remove [:2]) to verify speed & seams fast
    for b7 in band7_files[:2]:
        chip_dir = os.path.dirname(b7)
        chip_prefix = os.path.basename(b7).replace("_band-7.tif", "")
        prod = os.path.basename(chip_dir)

        raw = load_chip_7bands(chip_dir, chip_prefix)
        x_norm = normalize_chip(raw, st)

        t0 = time.perf_counter()
        mask_grid = run_tiled_openvino(net, x_norm, stride=256, blend=False)
        dt_grid = time.perf_counter() - t0

        t1 = time.perf_counter()
        mask_blend = run_tiled_openvino(net, x_norm, stride=192, blend=True)
        mask_v4 = fast_cloud_shadow_guard(mask_blend, halo_px=9)
        dt_v4 = time.perf_counter() - t1

        f_grid = int((mask_grid == 1).sum()) * px_ha
        f_v4 = int((mask_v4 == 1).sum()) * px_ha
        print(f"{prod[:24]:24s} {chip_prefix:7s} | grid({dt_grid:5.2f}s): {f_grid:6.1f} ha -> v4({dt_v4:5.2f}s): {f_v4:6.1f} ha")

        panel = np.hstack([PAL[mask_grid[::4, ::4]], PAL[mask_v4[::4, ::4]]])
        out_png = os.path.join(out_dir, f"{prod[:24]}_{chip_prefix}_grid_vs_v4.png")
        Image.fromarray(panel).save(out_png)
        print(f"  Saved: {out_png}")

    net.close()


if __name__ == "__main__":
    main()
