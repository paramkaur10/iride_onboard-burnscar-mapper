"""A Loom-v1-like product folder: chip-6_band-0..7.tif, 4096 x 4096 uint16, rotated UTM 33N grid, bands moved by known
offsets against red (band-3)."""
import sys, numpy as np, tifffile, rasterio
from rasterio.transform import Affine
from scipy import ndimage
out = sys.argv[1]
rng = np.random.default_rng(5)
N = 4096
base = ndimage.gaussian_filter(rng.normal(0, 1, (N, N)).astype(np.float32), 6)
base += 0.5 * ndimage.gaussian_filter(rng.normal(0, 1, (N, N)).astype(np.float32), 1.5)
fields = (ndimage.zoom(rng.random((32, 32)), N / 32, order=0) > 0.5).astype(np.float32)
scar = np.zeros((N, N), np.float32); yy, xx = np.ogrid[:N, :N]; scar[(yy - 1800) ** 2 + (xx - 2300) ** 2 < 300 ** 2] = 1
level = [450, 430, 400, 420, 600, 800, 880]       # band-1..7 typical DN
OFF = {1: (-2, 4), 2: (-1, 1), 3: (0, 0), 4: (3, -7), 5: (4, -9), 6: (6, -11), 7: (2, -5)}   # band(r+dy, c+dx) = red(r, c)
import os; os.makedirs(out, exist_ok=True)
T = Affine(2.7708, -0.6208, 510138.2, -0.6208, -2.7708, 4138348.6)
for k in range(8):
    if k == 0:
        img = 400 + 60 * base
    else:
        img = level[k - 1] * (1 + 0.15 * base + 0.2 * fields) * (1 - (0.5 if k >= 4 else 0.2) * scar)
        dy, dx = OFF[k]
        img = np.roll(img, (dy, dx), (0, 1))       # content of red at (r, c) now at (r + dy, c + dx)
    a = np.clip(img, 1, 4095).astype(np.uint16)
    with rasterio.open(f"{out}/chip-6_band-{k}.tif", "w", driver="GTiff", height=N, width=N, count=1, dtype="uint16",
                       crs="EPSG:32633", transform=T) as d:
        d.write(a, 1)
print("offsets put in (dy, dx):", OFF)
