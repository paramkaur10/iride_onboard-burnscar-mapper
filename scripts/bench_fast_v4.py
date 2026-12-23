import sys, os, json, time
import numpy as np
import rasterio
from PIL import Image
from scipy.ndimage import uniform_filter

try:
    import openvino.runtime
except ImportError:
    import openvino
    sys.modules["openvino.runtime"] = openvino

APP_DIR = os.path.abspath("argos_app/burnscar_l1b/app")
sys.path.insert(0, APP_DIR)
import burnscar_app as BA

PAL = np.array(
    [
        [190, 190, 190], [230, 30, 30], [140, 70, 20],
        [255, 255, 255], [60, 60, 60], [40, 90, 230],
    ] + [[0, 0, 0]] * 250,
    dtype=np.uint8,
)

def make_border_ramp(tile: int = 256, overlap: int = 32) -> np.ndarray:
    w1 = np.ones(tile, dtype=np.float32)
    if overlap > 0:
        ramp = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
        w1[:overlap] = ramp
        w1[-overlap:] = ramp[::-1]
    return (w1[:, None] * w1[None, :]).astype(np.float32)

def fast_cloud_shadow_guard(cls_map: np.ndarray, halo_px: int = 9) -> np.ndarray:
    out = cls_map.copy()
    is_burn = (out == 1) | (out == 2)
    near_cloud = uniform_filter((out == 3).astype(np.float32), size=halo_px) > 0.01
    near_shadow = uniform_filter((out == 4).astype(np.float32), size=halo_px) > 0.01
    out[is_burn & near_cloud] = 3
    out[is_burn & (~near_cloud) & near_shadow] = 4
    return out

def load_and_norm(chip_dir: str, chip_prefix: str, st: dict) -> np.ndarray:
    bands = [rasterio.open(os.path.join(chip_dir, f"{chip_prefix}_band-{b}.tif")).read(1).astype(np.float32) for b in range(1, 8)]
    raw = np.stack(bands, axis=0)
    gain = np.asarray(st.get("gain", [1.0] * 7), np.float32)[:, None, None]
    offset = np.asarray(st.get("offset", [0.0] * 7), np.float32)[:, None, None]
    if st.get("norm") == "joint_p10_p90_otsu":
        sub = raw[:, ::8, ::8].reshape(7, -1)
        mu, sd, z_clip = BA._compute_joint_p10_p90_otsu([sub], gain[:, 0, 0], offset[:, 0, 0], st)
        return np.clip((raw * gain + offset - mu) / sd, -z_clip, z_clip).astype(np.float32)
    mean = np.asarray(st["mean"], np.float32)[:, None, None]
    std = np.asarray(st["std"], np.float32)[:, None, None]
    return ((raw * gain + offset - mean) / std).astype(np.float32)

def run_fast_blended(net, x_chw: np.ndarray, stride: int = 224):
    _, C, T, _ = net.shape
    _, H, W = x_chw.shape
    num_classes = int(net.out.shape[1])
    overlap = T - stride
    win = make_border_ramp(T, overlap)[None, :, :]

    ys = list(range(0, max(1, H - T + 1), stride))
    xs = list(range(0, max(1, W - T + 1), stride))
    if ys[-1] != H - T:
        ys.append(H - T)
    if xs[-1] != W - T:
        xs.append(W - T)

    # Row-strip accumulation: only allocate (num_classes, T, W) instead of (num_classes, H, W)
    # Wait: since tiles overlap vertically by `overlap`, accumulate in float32 full chip ONLY if small,
    # or stream row-by-row. Here we test full-chip float16 vs float32 timing first:
    t_infer = t_acc = 0.0
    logit_sum = np.zeros((num_classes, H, W), dtype=np.float32)
    weight_sum = np.zeros((1, H, W), dtype=np.float32)

    for y in ys:
        for x in xs:
            patch = np.ascontiguousarray(x_chw[:, y:y + T, x:x + T][None, ...])
            ti = time.perf_counter()
            logits = np.asarray(net.request.infer({net.inp: patch})[net.out])[0]
            t_infer += time.perf_counter() - ti

            ta = time.perf_counter()
            logit_sum[:, y:y + T, x:x + T] += logits * win
            weight_sum[:, y:y + T, x:x + T] += win
            t_acc += time.perf_counter() - ta

    ta = time.perf_counter()
    cls = (logit_sum / np.maximum(weight_sum, 1e-6)).argmax(0).astype(np.uint8)
    t_acc += time.perf_counter() - ta
    return cls, t_infer, t_acc, len(ys) * len(xs)

def main():
    xml = "argos_sdk/test_suite/app-to-test/models/burnscar_pynas_r2f4_scaleinv_v3.xml"
    st = json.load(open("argos_app/burnscar_l1b/app/model_input.json"))
    net = BA.Network(xml, device=0, cpu_threads=2)

    import glob
    b7s = sorted(glob.glob("results/loom_v1/unpacked/**/*_band-7.tif", recursive=True))[:2]
    px_ha = (2.83 ** 2) / 10_000.0
    os.makedirs("results/v4_fast_real", exist_ok=True)

    for b7 in b7s:
        chip_dir = os.path.dirname(b7)
        chip_prefix = os.path.basename(b7).replace("_band-7.tif", "")
        prod = os.path.basename(chip_dir)
        x_norm = load_and_norm(chip_dir, chip_prefix, st)

        t0 = time.perf_counter()
        cls, t_inf, t_acc, n_tiles = run_fast_blended(net, x_norm, stride=224)
        tg0 = time.perf_counter()
        cls_g = fast_cloud_shadow_guard(cls, halo_px=9)
        t_guard = time.perf_counter() - tg0
        t_tot = time.perf_counter() - t0

        print(
            f"{prod[:24]:24s} {chip_prefix:7s} | tiles={n_tiles} | total={t_tot:5.2f}s "
            f"(infer={t_inf:5.2f}s, acc={t_acc:5.2f}s, guard={t_guard:5.2f}s) | fresh={(cls_g==1).sum()*px_ha:6.1f} ha"
        )
        Image.fromarray(PAL[cls_g[::4, ::4]]).save(f"results/v4_fast_real/{prod[:24]}_{chip_prefix}_v4fast.png")

    net.close()

if __name__ == "__main__":
    main()
