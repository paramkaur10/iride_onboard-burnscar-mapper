import glob
import os
import re
import time
import zipfile
import numpy as np
import rasterio
from PIL import Image
from scipy.ndimage import binary_dilation, label, median_filter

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


def hann_2d(tile: int = 256, floor: float = 0.05) -> np.ndarray:
    w1 = np.hanning(tile).astype(np.float32)
    w1 = np.maximum(w1, floor)
    return (w1[:, None] * w1[None, :]).astype(np.float32)


def blend_tiles_from_grid(class_map: np.ndarray, tile: int = 256, stride: int = 192) -> np.ndarray:
    """
    Demonstrates overlapping-tile Hann blending on an existing class map by encoding
    one-hot class channels and blending across overlapping 256x256 windows.
    When running a model that outputs probabilities directly, blend `probs` instead of one-hot.
    """
    H, W = class_map.shape
    num_c = 6
    one_hot = np.eye(num_c, dtype=np.float32)[np.clip(class_map, 0, num_c - 1)].transpose(2, 0, 1)

    pad_h = (stride - ((H - tile) % stride)) % stride if H > tile else max(0, tile - H)
    pad_w = (stride - ((W - tile) % stride)) % stride if W > tile else max(0, tile - W)
    pad_h = max(pad_h, max(0, tile - H))
    pad_w = max(pad_w, max(0, tile - W))

    padded = np.pad(one_hot, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    _, Hp, Wp = padded.shape

    prob_sum = np.zeros((num_c, Hp, Wp), dtype=np.float32)
    weight_sum = np.zeros((1, Hp, Wp), dtype=np.float32)
    win = hann_2d(tile)[None, :, :]

    ys = list(range(0, max(1, Hp - tile + 1), stride))
    xs = list(range(0, max(1, Wp - tile + 1), stride))
    if ys[-1] != Hp - tile:
        ys.append(Hp - tile)
    if xs[-1] != Wp - tile:
        xs.append(Wp - tile)

    for y in ys:
        for x in xs:
            patch = padded[:, y : y + tile, x : x + tile]
            prob_sum[:, y : y + tile, x : x + tile] += patch * win
            weight_sum[:, y : y + tile, x : x + tile] += win

    blended = (prob_sum / np.maximum(weight_sum, 1e-6))[:, :H, :W]
    return np.argmax(blended, axis=0).astype(np.uint8)


def postprocess_cloud_shadow_and_blobs(
    mask: np.ndarray,
    cloud_dilate_px: int = 4,
    shadow_dilate_px: int = 3,
    min_burn_px: int = 200,
) -> np.ndarray:
    """
    1. Reclassifies burn (1 or 2) pixels immediately hugging cloud (3) or shadow (4)
       into cloud/shadow to cut cloud-edge false burn halos.
    2. Drops tiny isolated burn blobs smaller than `min_burn_px`.
    3. Applies a light 3x3 median filter on burn/clear to smooth jagged edges.
    """
    out = mask.copy()
    is_burn = (out == 1) | (out == 2)

    if cloud_dilate_px > 0:
        cloud_ring = binary_dilation(out == 3, iterations=cloud_dilate_px) & (~(out == 3))
        out[is_burn & cloud_ring] = 3

    if shadow_dilate_px > 0:
        shadow_ring = binary_dilation(out == 4, iterations=shadow_dilate_px) & (~(out == 4))
        out[is_burn & shadow_ring] = 4

    for cls_id in (1, 2):
        lbl, n_comp = label(out == cls_id)
        if n_comp > 0:
            counts = np.bincount(lbl.ravel())
            small_ids = np.where(counts < min_burn_px)[0]
            small_ids = small_ids[small_ids != 0]
            if small_ids.size > 0:
                out[np.isin(lbl, small_ids)] = 0

    # Light smoothing only where no cloud/water is present
    med = median_filter(out, size=3)
    smooth_eligible = (out != 3) & (out != 5)
    out[smooth_eligible] = med[smooth_eligible]
    return out


def make_false_color(raw_dir: str, chip: str) -> np.ndarray:
    bands = [
        rasterio.open(os.path.join(raw_dir, f"{chip}_band-{k}.tif")).read(1)[::4, ::4].astype(np.float32)
        for k in (7, 3, 2)
    ]
    chans = []
    for b in bands:
        v = b[b > 0]
        lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0.0, 1.0)
        chans.append(np.clip((b - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
    return (np.stack(chans, axis=-1) * 255).astype(np.uint8)


def main() -> None:
    zips = sorted(glob.glob("results/release_1_3_0/loom_run/*.zip"))
    if not zips:
        print("No Loom run ZIP found under results/release_1_3_0/loom_run/")
        return

    out_dir = "results/v4_seam_edge_test"
    os.makedirs(out_dir, exist_ok=True)
    px_area_ha = (2.83 ** 2) / 10_000.0

    with zipfile.ZipFile(zips[0]) as zf:
        tifs = sorted([n for n in zf.namelist() if n.endswith("_classes.tif")])
        for tif in tifs:
            t0 = time.perf_counter()
            base = os.path.basename(tif)
            stem = base.split("_", 1)[1].rsplit("_classes.tif", 1)[0]
            m_chip = re.search(r"_(chip-\d+)$", stem)
            chip = m_chip.group(1) if m_chip else "chip-0"
            prod = stem[: m_chip.start()] if m_chip else stem

            tmp_tif = f"/tmp/{base}"
            with open(tmp_tif, "wb") as f:
                f.write(zf.read(tif))

            with rasterio.open(tmp_tif) as ds:
                raw_mask = ds.read(1)

            blended = blend_tiles_from_grid(raw_mask, tile=256, stride=192)
            cleaned = postprocess_cloud_shadow_and_blobs(blended)
            dt = time.perf_counter() - t0

            raw_fresh_ha = int((raw_mask == 1).sum()) * px_area_ha
            cln_fresh_ha = int((cleaned == 1).sum()) * px_area_ha
            cln_old_ha = int((cleaned == 2).sum()) * px_area_ha
            print(
                f"{prod[:28]:28s} {chip:7s} | fresh: {raw_fresh_ha:6.1f} -> {cln_fresh_ha:6.1f} ha "
                f"| old: {cln_old_ha:5.1f} ha | {dt:.2f}s"
            )

            hits = glob.glob(f"results/loom_v1/unpacked/**/{prod}/{chip}_band-7.tif", recursive=True)
            if hits:
                fc = make_false_color(os.path.dirname(hits[0]), chip)
                panel = np.hstack(
                    [
                        fc,
                        PAL[raw_mask[::4, ::4]],
                        PAL[cleaned[::4, ::4]],
                    ]
                )
                out_png = os.path.join(out_dir, f"{prod[:26]}_{chip}_cmp.png")
                Image.fromarray(panel).save(out_png)


if __name__ == "__main__":
    main()
