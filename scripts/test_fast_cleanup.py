import glob, os, re, time, zipfile
import numpy as np
import rasterio
from scipy.ndimage import binary_dilation, label

def fast_clean(mask: np.ndarray, cloud_px: int = 4, shadow_px: int = 3, min_burn_px: int = 200) -> np.ndarray:
    out = mask.copy()
    is_burn = (out == 1) | (out == 2)
    if cloud_px > 0:
        c_ring = binary_dilation(out == 3, iterations=cloud_px) & (out != 3)
        out[is_burn & c_ring] = 3
        is_burn = (out == 1) | (out == 2)
    if shadow_px > 0:
        s_ring = binary_dilation(out == 4, iterations=shadow_px) & (out != 4)
        out[is_burn & s_ring] = 4
    for cls_id in (1, 2):
        lbl, n_comp = label(out == cls_id)
        if n_comp > 0:
            counts = np.bincount(lbl.ravel())
            drop = np.where(counts < min_burn_px)[0]
            drop = drop[drop != 0]
            if drop.size:
                out[np.isin(lbl, drop)] = 0
    return out

def main():
    zips = sorted(glob.glob("results/release_1_3_0/loom_run/*.zip"))
    if not zips:
        print("No Loom run zip found.")
        return
    px_ha = (2.83 ** 2) / 10_000.0
    with zipfile.ZipFile(zips[0]) as zf:
        for tif in sorted(n for n in zf.namelist() if n.endswith("_classes.tif")):
            t0 = time.perf_counter()
            base = os.path.basename(tif)
            stem = base.split("_", 1)[1].rsplit("_classes.tif", 1)[0]
            m_chip = re.search(r"_(chip-\d+)$", stem)
            chip = m_chip.group(1) if m_chip else "chip-0"
            prod = stem[:m_chip.start()] if m_chip else stem
            tmp = f"/tmp/{base}"
            open(tmp, "wb").write(zf.read(tif))
            raw = rasterio.open(tmp).read(1)
            cln = fast_clean(raw)
            dt = time.perf_counter() - t0
            print(f"{prod[:28]:28s} {chip:7s} | fresh: {(raw==1).sum()*px_ha:6.1f} -> {(cln==1).sum()*px_ha:6.1f} ha | {dt:.2f}s")

if __name__ == "__main__":
    main()
