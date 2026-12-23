import argparse
import glob
import os
import time
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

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


class TinyDemoSegNet(nn.Module):
    """Stand-in 7-ch -> 6-class network when no checkpoint is passed."""
    def __init__(self, in_ch: int = 7, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_hann2d(tile: int = 256, floor: float = 0.05, device: str = "cpu") -> torch.Tensor:
    w1 = torch.hann_window(tile, periodic=False, device=device).clamp_min(floor)
    return (w1[:, None] * w1[None, :]).unsqueeze(0)


@torch.no_grad()
def predict_soft_blended(
    model: nn.Module,
    chip_chw: torch.Tensor,
    num_classes: int = 6,
    tile: int = 256,
    stride: int = 192,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    model.eval().to(device)
    t0 = time.perf_counter()
    _, H, W = chip_chw.shape

    pad_h = max(0, tile - H) if H < tile else ((stride - ((H - tile) % stride)) % stride)
    pad_w = max(0, tile - W) if W < tile else ((stride - ((W - tile) % stride)) % stride)

    padded = F.pad(chip_chw.unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect").to(device)
    _, _, Hp, Wp = padded.shape

    prob_sum = torch.zeros((num_classes, Hp, Wp), dtype=torch.float32, device=device)
    weight_sum = torch.zeros((1, Hp, Wp), dtype=torch.float32, device=device)
    win = make_hann2d(tile=tile, floor=0.05, device=device)

    ys = list(range(0, max(1, Hp - tile + 1), stride))
    xs = list(range(0, max(1, Wp - tile + 1), stride))
    if ys[-1] != Hp - tile:
        ys.append(Hp - tile)
    if xs[-1] != Wp - tile:
        xs.append(Wp - tile)

    for y in ys:
        for x in xs:
            patch = padded[:, :, y : y + tile, x : x + tile]
            probs = F.softmax(model(patch), dim=1).squeeze(0)
            prob_sum[:, y : y + tile, x : x + tile] += probs * win
            weight_sum[:, y : y + tile, x : x + tile] += win

    blended = (prob_sum / weight_sum.clamp_min(1e-6))[:, :H, :W]
    return blended.argmax(dim=0).byte().cpu().numpy(), time.perf_counter() - t0


def audit_scaling_and_l1b(repo_root: str) -> None:
    print("=== 1. L1B / GAIN / OFFSET / RADIANCE / REFLECTANCE CODE AUDIT ===")
    keywords = ("gain", "offset", "radiance", "reflectance", "l1b", "scale", "otsu", "iqr")
    matches = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__pycache__", "results", "deliveries"}]
        for fn in sorted(files):
            if fn.endswith((".py", ".yaml", ".yml", ".json", ".toml", ".md")):
                p = os.path.join(root, fn)
                try:
                    txt = open(p, "r", errors="ignore").read().splitlines()
                except OSError:
                    continue
                for idx, line in enumerate(txt, 1):
                    low = line.lower()
                    if any(k in low for k in keywords):
                        matches.append((os.path.relpath(p, repo_root), idx, line.strip()))
    if not matches:
        print("No matching lines found in source/config files.")
    else:
        for rel, ln, content in matches[:40]:
            print(f"  {rel}:{ln}: {content[:120]}")
        if len(matches) > 40:
            print(f"  ... ({len(matches) - 40} more matches)")

    print("\n=== 2. SAMPLE CHIP BAND STATS & METADATA CHECK ===")
    tifs = sorted(glob.glob(os.path.join(repo_root, "results/loom_v1/unpacked/**/*_band-7.tif"), recursive=True))
    if not tifs:
        print("No unpacked *_band-7.tif found under results/loom_v1/unpacked/")
        return
    p0 = tifs[0]
    with rasterio.open(p0) as ds:
        arr = ds.read(1)
        valid = arr[np.isfinite(arr) & (arr != 0)]
        print(f"Sample file: {os.path.relpath(p0, repo_root)}")
        print(f"  dtype={arr.dtype}, crs={ds.crs}, nodata={ds.nodata}, scales={ds.scales}, offsets={ds.offsets}")
        if valid.size:
            print(
                f"  nonzero stats: min={valid.min()}, p10={np.percentile(valid, 10):.2f}, "
                f"median={np.median(valid):.2f}, p90={np.percentile(valid, 90):.2f}, max={valid.max()}"
            )
        tags = ds.tags()
        if tags:
            print(f"  raster tags sample keys: {list(tags.keys())[:10]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="", help="Optional PyTorch model checkpoint (.pt)")
    ap.add_argument("--size", type=int, default=1024, help="Test patch size for soft-blending benchmark")
    ap.add_argument("--stride", type=int, default=192, help="Tile stride (256=non-overlapping, 192=25% overlap)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    repo_root = os.getcwd()
    audit_scaling_and_l1b(repo_root)

    print("\n=== 3. SOFT-PROBABILITY OVERLAPPING TILE BLENDING TEST ===")
    model = TinyDemoSegNet(in_ch=7, num_classes=6)
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("Using untrained TinyDemoSegNet stand-in (pass --checkpoint path/to/model.pt to test real weights).")

    rng = np.random.default_rng(42)
    chip = rng.normal(0.0, 1.0, size=(7, args.size, args.size)).astype(np.float32)
    # Add a synthetic sharp region boundary to test seam behavior
    chip[:, : args.size // 2, : args.size // 2] += 1.5

    pred_non_overlap, dt_grid = predict_soft_blended(
        model, torch.from_numpy(chip), tile=256, stride=256, device=args.device
    )
    pred_blended, dt_blend = predict_soft_blended(
        model, torch.from_numpy(chip), tile=256, stride=args.stride, device=args.device
    )
    print(f"Grid (stride=256) runtime: {dt_grid:.3f}s | Blended (stride={args.stride}) runtime: {dt_blend:.3f}s")
    print(f"Pixel class agreement between stride=256 and stride={args.stride}: {(pred_non_overlap == pred_blended).mean()*100:.2f}%")

    out_png = os.path.join(repo_root, "results/seam_and_scaling_audit/soft_blend_demo.png")
    vis = np.hstack([PAL[pred_non_overlap], PAL[pred_blended]])
    Image.fromarray(vis).save(out_png)
    print(f"Saved comparison image to {out_png}")


if __name__ == "__main__":
    main()
