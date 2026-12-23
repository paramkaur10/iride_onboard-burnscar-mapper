import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "pyqnas/src")
from pynas import config as C
from pynas.train import data as pynas_data
from pynas.train import losses
from pynas.space.network import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/onboard_tier2/burnscar_pynas_r2f4_scaleinv/burnscar_pynas_r2f4_scaleinv.pt")
    ap.add_argument("--cfg", default="models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini")
    ap.add_argument("--out-dir", default="results/scaleinv_checks/finetune")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--jitter-scale", type=float, default=0.25)
    ap.add_argument("--jitter-bias", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    spec_str = ckpt.get("model", "E:eb0:4/L:conv:128:5:1:relu:max/D:dws:64:1") if isinstance(ckpt, dict) else "E:eb0:4/L:conv:128:5:1:relu:max/D:dws:64:1"
    cfg = C.load(args.cfg)
    spec = pynas_data.DataSpec.from_config(cfg)

    train_set = pynas_data.open_set(spec, spec.train, teacher=False)
    state = ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else ckpt
    if "encoder.encoder._conv_stem.weight" in state:
        in_channels = int(state["encoder.encoder._conv_stem.weight"].shape[1])
    elif isinstance(train_set, dict) and "refl" in train_set and hasattr(train_set["refl"], "shape"):
        in_channels = int(train_set["refl"].shape[1])
    else:
        in_channels = 7
    model = build(spec_str, in_channels=in_channels, num_classes=spec.num_classes)
    state = ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device).train()

    batch_size = cfg.getint("Train", "batch")
    batches = pynas_data.loader(train_set, spec, batch_size, args.steps, seed=args.seed, teacher=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    weights = torch.as_tensor(spec.class_weights, dtype=torch.float32, device=device) if spec.class_weights else None
    lut = pynas_data.class_lut(spec, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = 0

    for r, m, _, _ in batches:
        step += 1
        r = r.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        refl = r.float() / spec.scale
        if spec.augment:
            refl, m, _ = pynas_data.augment(refl, m, None, gen, spec)
        x = pynas_data.normalise(refl, m, spec)

        # Per-band post-normalization affine jitter so each band tolerates p10-p90 drift
        bsz, ch = x.shape[0], x.shape[1]
        a = torch.empty((bsz, ch, 1, 1), device=device).uniform_(1.0 - args.jitter_scale, 1.0 + args.jitter_scale)
        b = torch.empty((bsz, ch, 1, 1), device=device).uniform_(-args.jitter_bias, args.jitter_bias)
        x = torch.clamp(x * a + b, -5.0, 5.0)

        y = lut[m.long()]
        out = model(x)
        loss, ce, kd = losses.loss(out, y, None, (m != spec.nodata).float(), weights, 0.0, 1.0, 0.0)

        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 500 == 0 or step >= args.steps:
            print(f"step {step}/{args.steps}  loss={float(loss):.4f}  ce={float(ce):.4f}  elapsed={time.time()-t0:.1f}s", flush=True)

    out_ckpt = out_dir / "burnscar_pynas_r2f4_scaleinv_ft.pt"
    torch.save({
        "state": model.eval().state_dict(),
        "model": spec_str,
        "parent_ckpt": str(args.ckpt),
        "steps": step,
        "jitter_scale": args.jitter_scale,
        "jitter_bias": args.jitter_bias,
    }, out_ckpt)
    print("Saved fine-tuned checkpoint:", out_ckpt)


if __name__ == "__main__":
    main()
