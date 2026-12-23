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

def run_stride128(net, x_chw: np.ndarray, stride: int = 128) -> np.ndarray:
    _, C, T, _ = net.shape
    _, H, W = x_chw.shape
    num_classes = int(net.out.shape[1])
    pad = T // 2
    xp = np.pad(x_chw, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    _, Hp, Wp = xp.shape

    w1 = np.maximum(np.hanning(T).astype(np.float32), 1e-3)
    win = (w1[:, None] * w1[None, :])[None, :, :]

    ys = list(range(0, Hp - T + 1, stride))
    xs = list(range(0, Wp - T + 1, stride))
    if ys[-1] != Hp - T: ys.append(Hp - T)
    if xs[-1] != Wp - T: xs.append(Wp - T)

    out_p = np.empty((Hp, Wp), dtype=np.uint8)
    strip = np.zeros((num_classes, T, Wp), dtype=np.float32)
    prev_y = 0
    for idx_y, y in enumerate(ys):
        if idx_y > 0:
            dy = y - prev_y
            out_p[prev_y:y, :] = strip[:, :dy, :].argmax(0).astype(np.uint8)
            rem = T - dy
            if rem > 0: strip[:, :rem, :] = strip[:, dy:, :]
            strip[:, rem:, :] = 0.0
        for x in xs:
            patch = np.ascontiguousarray(xp[:, y:y + T, x:x + T][None, ...])
            logits = np.asarray(net.request.infer({net.inp: patch})[net.out])[0]
            strip[:, :, x:x + T] += logits * win
        prev_y = y
    out_p[prev_y:prev_y + T, :] = strip.argmax(0).astype(np.uint8)
    return out_p[pad:pad + H, pad:pad + W]

def main():
    xml = "argos_sdk/test_suite/app-to-test/models/burnscar_pynas_r2f4_scaleinv_v3.xml"
    st = json.load(open("argos_app/burnscar_l1b/app/model_input.json"))
    net = BA.Network(xml, device=0, cpu_threads=2)
    os.makedirs("results/ground_l1b_v4", exist_ok=True)

    prods = sorted(glob.glob("results/ground_l1b_enrico/IMH*_1BST_*"))
    prods = [p for p in prods if os.path.isdir(p)]
    px_ha = (2.83 ** 2) / 10_000.0

    for prod in prods:
        name = os.path.basename(prod)
        img_dir = os.path.join(prod, "IMG_DATA")
        b_files = sorted(glob.glob(os.path.join(img_dir, "*.B0[0-7].tif")))
        shapes = []
        for f in b_files:
            with rasterio.open(f) as ds:
                shapes.append((os.path.basename(f)[-7:], ds.shape, str(ds.dtypes[0])))
        if prod == prods[0]:
            print("Band layout check:", shapes)

        # Use B01..B07 (7 multispectral bands)
        ms_files = [f for f in b_files if not f.endswith(".B00.tif")]
        from scipy.ndimage import zoom
        arrs = [rasterio.open(f).read(1).astype(np.float32) for f in ms_files]
        # Align all 7 bands to the 4096x4096 grid (upsample 2048x2048 Red-Edge bands B04-B06)
        H = max(a.shape[0] for a in arrs)
        W = max(a.shape[1] for a in arrs)
        aligned = []
        for a in arrs:
            if a.shape != (H, W):
                a = zoom(a, (H / a.shape[0], W / a.shape[1]), order=1).astype(np.float32)
            aligned.append(a)
        raw = np.stack(aligned, axis=0)
        nodata = np.all(raw == 0, axis=0)

        gain = np.asarray(st.get("gain", [1.0] * 7), np.float32)[:, None, None]
        offset = np.asarray(st.get("offset", [0.0] * 7), np.float32)[:, None, None]
        sub = raw[:, ::8, ::8].reshape(7, -1)
        mu, sd, z_clip = BA._compute_joint_p10_p90_otsu([sub], gain[:, 0, 0], offset[:, 0, 0], st)
        x_norm = np.clip((raw * gain + offset - mu) / sd, -z_clip, z_clip).astype(np.float32)

        t0 = time.perf_counter()
        cls = run_stride128(net, x_norm, stride=128)
        cls = fast_cloud_shadow_guard_4x(cls, halo_ds=3)
        cls[nodata] = 255
        dt = time.perf_counter() - t0

        valid = cls != 255
        fresh_ha = int((cls == 1).sum()) * px_ha
        old_ha = int((cls == 2).sum()) * px_ha
        cloud_pct = 100.0 * (cls == 3).sum() / max(int(valid.sum()), 1)
        water_pct = 100.0 * (cls == 5).sum() / max(int(valid.sum()), 1)
        print(
            f"{name[:26]:26s} | {H}x{W} | {dt:5.2f}s | "
            f"fresh={fresh_ha:6.1f} ha, old={old_ha:5.1f} ha, cloud={cloud_pct:4.1f}%, water={water_pct:4.1f}%"
        )

        # Save 4x downsampled quicklook
        out_png = f"results/ground_l1b_v4/{name[:26]}_ground_l1b_v4.png"
        Image.fromarray(PAL[cls[::4, ::4]]).save(out_png)

    net.close()

if __name__ == "__main__":
    main()
