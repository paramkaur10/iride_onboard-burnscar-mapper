import glob, json, os, sys, time
import numpy as np
import rasterio
from PIL import Image
from scipy.ndimage import maximum_filter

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

def make_cropped_hann(tile: int = 256, crop: int = 16, ramp: int = 32) -> np.ndarray:
    """
    Outer `crop` pixels get weight 0 (kills conv-padding border artifacts).
    Next `ramp` pixels transition smoothly with a raised-cosine ramp to 1.0.
    """
    w1 = np.ones(tile, dtype=np.float32)
    w1[:crop] = 0.0
    w1[-crop:] = 0.0
    t = np.linspace(0.0, np.pi, ramp, dtype=np.float32)
    r = 0.5 * (1.0 - np.cos(t))  # 0 -> 1 smoothly
    w1[crop:crop + ramp] = r
    w1[tile - crop - ramp:tile - crop] = r[::-1]
    return (w1[:, None] * w1[None, :]).astype(np.float32)

def fast_cloud_shadow_guard_4x(cls_map: np.ndarray, halo_ds: int = 3) -> np.ndarray:
    H, W = cls_map.shape
    c_ds = (cls_map[::4, ::4] == 3)
    s_ds = (cls_map[::4, ::4] == 4)
    near_c = np.repeat(np.repeat(maximum_filter(c_ds, size=halo_ds), 4, axis=0), 4, axis=1)[:H, :W]
    near_s = np.repeat(np.repeat(maximum_filter(s_ds, size=halo_ds), 4, axis=0), 4, axis=1)[:H, :W]
    out = cls_map.copy()
    is_burn = (out == 1) | (out == 2)
    out[is_burn & near_c] = 3
    out[is_burn & (~near_c) & near_s] = 4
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

def run_streaming_cropped(net, x_chw: np.ndarray, stride: int = 192, crop: int = 16, ramp: int = 32):
    _, C, T, _ = net.shape
    _, H, W = x_chw.shape
    num_classes = int(net.out.shape[1])

    # Reflect-pad by `crop` on all 4 sides so image edges are also covered by tile interiors
    xp = np.pad(x_chw, ((0, 0), (crop, crop), (crop, crop)), mode="reflect")
    _, Hp, Wp = xp.shape

    win = make_cropped_hann(T, crop=crop, ramp=ramp)[None, :, :]

    ys = list(range(0, max(1, Hp - T + 1), stride))
    xs = list(range(0, max(1, Wp - T + 1), stride))
    if ys[-1] != Hp - T:
        ys.append(Hp - T)
    if xs[-1] != Wp - T:
        xs.append(Wp - T)

    out_p = np.empty((Hp, Wp), dtype=np.uint8)
    strip = np.zeros((num_classes, T, Wp), dtype=np.float32)
    t_infer = t_acc = 0.0
    prev_y = 0

    for idx_y, y in enumerate(ys):
        if idx_y > 0:
            ta = time.perf_counter()
            dy = y - prev_y
            out_p[prev_y:y, :] = strip[:, :dy, :].argmax(0).astype(np.uint8)
            rem = T - dy
            if rem > 0:
                strip[:, :rem, :] = strip[:, dy:, :]
            strip[:, rem:, :] = 0.0
            t_acc += time.perf_counter() - ta

        for x in xs:
            patch = np.ascontiguousarray(xp[:, y:y + T, x:x + T][None, ...])
            ti = time.perf_counter()
            logits = np.asarray(net.request.infer({net.inp: patch})[net.out])[0]
            t_infer += time.perf_counter() - ti

            ta = time.perf_counter()
            strip[:, :, x:x + T] += logits * win
            t_acc += time.perf_counter() - ta

        prev_y = y

    ta = time.perf_counter()
    out_p[prev_y:prev_y + T, :] = strip.argmax(0).astype(np.uint8)
    t_acc += time.perf_counter() - ta
    return out_p[crop:crop + H, crop:crop + W], t_infer, t_acc, len(ys) * len(xs)

def main():
    xml = "argos_sdk/test_suite/app-to-test/models/burnscar_pynas_r2f4_scaleinv_v3.xml"
    st = json.load(open("argos_app/burnscar_l1b/app/model_input.json"))
    net = BA.Network(xml, device=0, cpu_threads=2)

    b7s = sorted(glob.glob("results/loom_v1/unpacked/**/*_band-7.tif", recursive=True))
    px_ha = (2.83 ** 2) / 10_000.0
    os.makedirs("results/v4_crop16", exist_ok=True)

    for b7 in b7s:
        chip_dir = os.path.dirname(b7)
        chip_prefix = os.path.basename(b7).replace("_band-7.tif", "")
        prod = os.path.basename(chip_dir)
        x_norm = load_and_norm(chip_dir, chip_prefix, st)

        t0 = time.perf_counter()
        cls_b, t_inf, t_acc, n_tiles = run_streaming_cropped(net, x_norm, stride=192, crop=16, ramp=32)
        tg0 = time.perf_counter()
        cls_v4 = fast_cloud_shadow_guard_4x(cls_b, halo_ds=3)
        t_grd = time.perf_counter() - tg0
        t_tot = time.perf_counter() - t0

        print(
            f"{prod[:24]:24s} {chip_prefix:7s} | tiles={n_tiles} | total={t_tot:5.2f}s "
            f"[inf={t_inf:4.2f}s acc={t_acc:4.2f}s grd={t_grd:4.2f}s] | fresh={(cls_v4==1).sum()*px_ha:5.1f} ha"
        )
        Image.fromarray(PAL[cls_v4[::4, ::4]]).save(f"results/v4_crop16/{prod[:24]}_{chip_prefix}_crop16.png")

    net.close()

if __name__ == "__main__":
    main()
