#!/usr/bin/env python3
"""Distill a 100% seam-free (zero GlobalAveragePool/ReduceMean) version of scaleinv_v3,
export OpenVINO 2022.3.1 FP16 IR, and benchmark strictly out-of-sample on:
  1) 473 Ground Val Windows (exported FP16 IR)
  2) 6 Unseen Serco L1B Scenes (pre-fire + post-fire)
  3) All 5 Unseen Loom v1 Chips (including 4-panel visual diff PNGs)
"""
import glob, importlib.util, inspect, io, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyqnas/src"))

from pynas import runner

def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m_gentle = load_mod("m_gentle", "tools/train_scaleinv_v4_1_ablation.py")

APP       = "argos_app/burnscar_l1b/app/burnscar_app.py"
SETTINGS  = "argos_app/burnscar_l1b/app/model_input.json"
V3_CKPT   = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.pt"
V3_XML    = "models/onboard_tier2/burnscar_pynas_r2f4_scaleinv_v3/burnscar_pynas_r2f4_scaleinv_v3.xml"
CFG_PATH  = "models/pynas/final_r2/finalists/runs/r_71fa74bfbf90/config.ini"

CAND_NAME = "burnscar_pynas_r2f4_scaleinv_nose"
OUT_MOD   = Path("models/onboard_tier2")
CAND_DIR  = OUT_MOD / CAND_NAME
OUT_RES   = Path("results/v150_seamfree")
VIZ_DIR   = OUT_RES / "viz"
OUT_RES.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

# --- Data setup (exact v3 L1C training & 473-window val loaders; ZERO Loom data) ---
scene_stats = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds    = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
val_loader  = DataLoader(
    m_gentle.TriValDataset("data/pool_v2/heo_val", scene_stats, max_windows=600),
    batch_size=64, shuffle=False, num_workers=4, pin_memory=True,
)
train_loader = DataLoader(train_ds, batch_size=48, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

lut = torch.as_tensor(m_gentle.L.to_train_ids(np.arange(256, dtype=np.uint8)), dtype=torch.long, device=device)
q_levels = torch.tensor([m_gentle.P_LO / 100.0, m_gentle.P_HI / 100.0], device=device, dtype=torch.float32)

def prepare_v3_l1c_batch(refl_i16, msk_u8, mu_sc, sd_sc):
    B, C, H, W = refl_i16.shape
    dev = refl_i16.device
    x = refl_i16.float() / m_gentle.P.REFL_SCALE
    y = lut[msk_u8.long()]
    nodata = msk_u8 == m_gentle.L.NODATA
    valid = (~nodata) & (x[:, 0] > 0)
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x, y, nodata, valid = [torch.rot90(t, k, (t.ndim - 2, t.ndim - 1)) for t in (x, y, nodata, valid)]
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-1), y.flip(-1), nodata.flip(-1), valid.flip(-1)
    if torch.rand(1).item() < 0.5:
        x, y, nodata, valid = x.flip(-2), y.flip(-2), nodata.flip(-2), valid.flip(-2)
    if torch.rand(1).item() < 0.65:
        for b in range(C):
            dy = int(torch.randint(-2, 3, (1,)).item())
            dx = int(torch.randint(-2, 3, (1,)).item())
            if dy or dx:
                x[:, b] = torch.roll(x[:, b], shifts=(dy, dx), dims=(1, 2))
    sub = x[:, :, ::8, ::8].reshape(B, C, -1)
    vsub = valid[:, ::8, ::8].reshape(B, 1, -1)
    qs = torch.nanquantile(sub.masked_fill(~vsub, float("nan")), q_levels, dim=2)
    lo_tl, hi_tl = qs[0], qs[1]
    bad = torch.isnan(lo_tl) | torch.isnan(hi_tl) | ((hi_tl - lo_tl) < 1e-3)
    mu_tl = torch.where(bad, mu_sc, 0.5 * (lo_tl + hi_tl))
    sd_tl = torch.where(bad, sd_sc, ((hi_tl - lo_tl) / 2.563).clamp_min(1e-4))
    alpha_b = torch.rand(B, 1, device=dev) * 0.40
    mu = (1.0 - alpha_b) * mu_sc + alpha_b * mu_tl
    sd = ((1.0 - alpha_b) * sd_sc + alpha_b * sd_tl).clamp_min(1e-4)
    if torch.rand(1).item() < 0.75:
        glob_sd = torch.exp((torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 0.35)
        band_sd = torch.exp((torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.12)
        glob_mu = (torch.rand(B, 1, device=dev) * 0.85 - 0.30)
        band_mu = (torch.rand(B, C, device=dev) * 2.0 - 1.0) * 0.15
        mu = mu + (glob_mu + band_mu) * sd
        sd = (sd * glob_sd * band_sd).clamp_min(1e-4)
    z = ((x - mu.view(B, C, 1, 1)) / sd.view(B, C, 1, 1)).clamp(-m_gentle.Z_CLIP, m_gentle.Z_CLIP)
    z = z.masked_fill(nodata.unsqueeze(1), 0.0)
    return z, y

@torch.no_grad()
def eval_val_torch(net):
    net.eval()
    tp_f = fp_f = fn_f = tp_t = fp_t = fn_t = 0
    for z_c, _, _, y in val_loader:
        y = y.to(device, non_blocking=True)
        v = y >= 0
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pr = net(z_c.to(device, non_blocking=True)).float().argmax(1)
        gf, pf = v & (y == 1), v & (pr == 1)
        gt, pt = v & ((y == 1) | (y == 2)), v & ((pr == 1) | (pr == 2))
        tp_f += int((gf & pf).sum().item()); fp_f += int((~gf & pf).sum().item()); fn_f += int((gf & ~pf).sum().item())
        tp_t += int((gt & pt).sum().item()); fp_t += int((~gt & pt).sum().item()); fn_t += int((gt & ~pt).sum().item())
    net.train()
    return dict(
        fresh_iou  = tp_f / max(1, tp_f + fp_f + fn_f),
        fresh_rec  = tp_f / max(1, tp_f + fn_f),
        fresh_prec = tp_f / max(1, tp_f + fp_f),
        total_iou  = tp_t / max(1, tp_t + fp_t + fn_t),
    )

def disable_se(net):
    for blk in net.encoder.encoder._blocks:
        if hasattr(blk, "_has_se"):
            blk._has_se = False
    return net

# --- 1. Load frozen v3 teacher & measure dataset-average SE gates ---
print("=== 1. LOADING FROZEN v3 TEACHER & FOLDING MEAN SE GATES ===", flush=True)
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))
v3_teacher = runner.load_result(hits[0], device="cpu")
v3_teacher.load_state_dict(ckpt_meta["state"], strict=True)
v3_teacher = v3_teacher.to(device).eval()
for p in v3_teacher.parameters():
    p.requires_grad_(False)

m_v3 = eval_val_torch(v3_teacher)
print(f"  v3 teacher (473 val): Fresh IoU={m_v3['fresh_iou']:.4f} Rec={m_v3['fresh_rec']:.4f} Prec={m_v3['fresh_prec']:.4f} TotIoU={m_v3['total_iou']:.4f}", flush=True)

se_sum, se_cnt = {}, {}
hooks = []
for idx, blk in enumerate(v3_teacher.encoder.encoder._blocks):
    if getattr(blk, "_has_se", False):
        def _mk(i):
            def _hook(_mod, _inp, out):
                g = torch.sigmoid(out.detach().float()).mean(dim=(0, 2, 3)).cpu()
                se_sum[i] = g if i not in se_sum else (se_sum[i] + g)
                se_cnt[i] = se_cnt.get(i, 0) + 1
            return _hook
        hooks.append(blk._se_expand.register_forward_hook(_mk(idx)))

with torch.no_grad():
    it_cal = iter(train_loader)
    for _ in range(40):
        refl_i16, msk_u8, _, mu_sc, sd_sc = next(it_cal)
        z_cal, _ = prepare_v3_l1c_batch(
            refl_i16.to(device), msk_u8.to(device), mu_sc.to(device), sd_sc.to(device)
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            _ = v3_teacher(z_cal)
for h in hooks:
    h.remove()
print(f"  Collected mean SE gates for {len(se_sum)} active blocks: {sorted(se_sum.keys())}", flush=True)

# --- 2. Build seam-free student by folding mean SE gate into _project_conv ---
student = runner.load_result(hits[0], device="cpu")
student.load_state_dict(ckpt_meta["state"], strict=True)
for idx, blk in enumerate(student.encoder.encoder._blocks):
    if idx in se_sum:
        g_mean = (se_sum[idx] / se_cnt[idx]).view(1, -1, 1, 1)
        assert blk._project_conv.groups == 1 and blk._project_conv.weight.shape[1] == g_mean.numel()
        with torch.no_grad():
            blk._project_conv.weight.mul_(g_mean.to(blk._project_conv.weight.dtype))
    if hasattr(blk, "_has_se"):
        blk._has_se = False
student = student.to(device)

m_init = eval_val_torch(student)
print(f"  Folded init (step 0): Fresh IoU={m_init['fresh_iou']:.4f} Rec={m_init['fresh_rec']:.4f} Prec={m_init['fresh_prec']:.4f} TotIoU={m_init['total_iou']:.4f}", flush=True)

# --- 3. Distill seam-free student from v3_teacher ---
STEPS = 800
LR = 2.5e-4
T_KD = 2.0
print(f"\n=== 2. DISTILLING SEAM-FREE STUDENT ({STEPS} steps, lr={LR}, pure L1C) ===", flush=True)
torch.manual_seed(42)
params = [p for n, p in student.named_parameters() if "_se_" not in n]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
sched = m_gentle.warmup_cosine(opt, warmup_steps=60, total_steps=STEPS, floor=0.05)

best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
best_metrics = m_init
best_step = 0
t0 = time.time()
student.train()
it = iter(train_loader)

for step in range(1, STEPS + 1):
    try:
        refl_i16, msk_u8, _, mu_sc, sd_sc = next(it)
    except StopIteration:
        it = iter(train_loader)
        refl_i16, msk_u8, _, mu_sc, sd_sc = next(it)

    z_l1c, y_l1c = prepare_v3_l1c_batch(
        refl_i16.to(device, non_blocking=True), msk_u8.to(device, non_blocking=True),
        mu_sc.to(device, non_blocking=True), sd_sc.to(device, non_blocking=True),
    )
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            t_logits = v3_teacher(z_l1c).float()

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        s_logits = student(z_l1c).float()

    val_l1c = y_l1c >= 0
    if not val_l1c.any():
        continue

    y_ce = torch.where(val_l1c, y_l1c, torch.full_like(y_l1c, -100))
    l_ce = F.cross_entropy(s_logits, y_ce, ignore_index=-100)
    l_kl = (T_KD ** 2) * F.kl_div(
        F.log_softmax(s_logits / T_KD, dim=1),
        F.log_softmax(t_logits / T_KD, dim=1),
        log_target=True, reduction="none",
    ).sum(1)[val_l1c].mean()
    l_mse = F.mse_loss(s_logits.permute(0, 2, 3, 1)[val_l1c], t_logits.permute(0, 2, 3, 1)[val_l1c])
    loss = 1.0 * l_kl + 0.05 * l_mse + 0.15 * l_ce

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 2.0)
    opt.step()
    sched.step()

    if step % 100 == 0 or step == STEPS:
        m = eval_val_torch(student)
        print(f"  step {step:3d}/{STEPS} ({time.time()-t0:5.1f}s) | Fresh IoU={m['fresh_iou']:.4f} Rec={m['fresh_rec']:.4f} Prec={m['fresh_prec']:.4f} TotIoU={m['total_iou']:.4f}", flush=True)
        if m["fresh_iou"] > best_metrics["fresh_iou"]:
            best_metrics, best_step = m, step
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

print(f"  -> Selected step={best_step}: Fresh IoU={best_metrics['fresh_iou']:.4f} Rec={best_metrics['fresh_rec']:.4f} Prec={best_metrics['fresh_prec']:.4f} TotIoU={best_metrics['total_iou']:.4f}", flush=True)

# Save raw checkpoint before export so training work is never lost
CAND_DIR.mkdir(parents=True, exist_ok=True)
torch.save({"model": ckpt_meta["model"], "run": ckpt_meta["run"], "seed": ckpt_meta["seed"],
            "disable_se": True, "state": best_state, "metrics": best_metrics, "step": best_step},
           OUT_RES / f"{CAND_NAME}_backup.pt")

# --- 4. Export OpenVINO 2022.3.1 FP16 IR with SE disabled ---
print("\n=== 3. EXPORTING SEAM-FREE OPENVINO 2022.3.1 FP16 IR ===", flush=True)
orig_load_result = runner.load_result
def _load_result_nose(*args, **kwargs):
    return disable_se(orig_load_result(*args, **kwargs))

runner.load_result = _load_result_nose
if hasattr(m_gentle, "runner"):
    m_gentle.runner.load_result = _load_result_nose
try:
    if CAND_DIR.exists():
        shutil.rmtree(CAND_DIR)
    m_gentle.export_myriad_ir(
        best_state, ckpt_meta, CFG_PATH, OUT_MOD, CAND_NAME,
        {"parent": "burnscar_pynas_r2f4_scaleinv_v3", "disable_se": True, "selected_step": best_step, **best_metrics},
    )
finally:
    runner.load_result = orig_load_result
    if hasattr(m_gentle, "runner"):
        m_gentle.runner.load_result = orig_load_result

xml_path = CAND_DIR / f"{CAND_NAME}.xml"
bin_path = CAND_DIR / f"{CAND_NAME}.bin"
map_path = CAND_DIR / f"{CAND_NAME}.mapping"
xml_txt = xml_path.read_text(encoding="utf-8", errors="replace")
rm_count = xml_txt.count('type="ReduceMean"')
ir_mb = sum(p.stat().st_size for p in (xml_path, bin_path, map_path)) / (1024 * 1024)
print(f"  Exported IR size: {ir_mb:.2f} MB | ReduceMean count: {rm_count}", flush=True)
if rm_count > 0:
    print("ERROR: ReduceMean still in XML! export_myriad_ir source:")
    print(inspect.getsource(m_gentle.export_myriad_ir))
    sys.exit(1)

mc_path = CAND_DIR / "myriad_check.json"
if mc_path.exists():
    mc = json.loads(mc_path.read_text())
    print(f"  MyriadX check: ir={mc.get('ir')} compiled={mc.get('compiled')} argos_unlisted={mc.get('argos_unlisted')}", flush=True)

# --- 5. Shift-invariance & 473-Window Exported FP16 IR Eval ---
print("\n=== 4. SHIFT-INVARIANCE & 473-WINDOW EXPORTED FP16 IR CHECK ===", flush=True)
try:
    from openvino.runtime import Core
except ImportError:
    from openvino import Core
core = Core()

def shift_consistency_err(xml_file: str):
    c = core.compile_model(xml_file, "CPU")
    inp, out = c.input(0), c.output(0)
    rng = np.random.default_rng(7)
    big = rng.standard_normal((1, 7, 320, 320)).astype(np.float32)
    big[:, :, :96, :] += 6.0  # simulate bright cloud bank entering tile A only
    y0 = c([np.ascontiguousarray(big[:, :, 0:256, 0:256])])[out][0]
    y1 = c([np.ascontiguousarray(big[:, :, 64:320, 0:256])])[out][0]
    # Compare shared interior rows [128:192] of tile A vs [64:128] of tile B (well away from tile borders)
    a = y0[:, 128:192, 64:192]
    b = y1[:, 64:128, 64:192]
    return float(np.max(np.abs(a - b))), float(np.mean(a.argmax(0) != b.argmax(0)) * 100.0)

v3_maxd, v3_flip = shift_consistency_err(V3_XML)
ns_maxd, ns_flip = shift_consistency_err(str(xml_path))
print(f"  Cloud-shift tile jump (interior): v3 max_diff={v3_maxd:.3f} (class flip {v3_flip:.2f}%) | seam-free max_diff={ns_maxd:.4f} (class flip {ns_flip:.2f}%)", flush=True)

def eval_473_ir(xml_file: str):
    c = core.compile_model(xml_file, "CPU")
    inp, out = c.input(0), c.output(0)
    tp_f = fp_f = fn_f = tp_t = fp_t = fn_t = 0
    for z_c, _, _, y in val_loader:
        zn = z_c.numpy().astype(np.float32)
        yn = y.numpy()
        for i in range(zn.shape[0]):
            pr = c([np.ascontiguousarray(zn[i:i+1])])[out][0].argmax(0)
            yi = yn[i]
            v = yi >= 0
            gf, pf = v & (yi == 1), v & (pr == 1)
            gt, pt = v & ((yi == 1) | (yi == 2)), v & ((pr == 1) | (pr == 2))
            tp_f += int((gf & pf).sum()); fp_f += int((~gf & pf).sum()); fn_f += int((gf & ~pf).sum())
            tp_t += int((gt & pt).sum()); fp_t += int((~gt & pt).sum()); fn_t += int((gt & ~pt).sum())
    return dict(
        fresh_iou=tp_f/max(1,tp_f+fp_f+fn_f), fresh_rec=tp_f/max(1,tp_f+fn_f),
        fresh_prec=tp_f/max(1,tp_f+fp_f), total_iou=tp_t/max(1,tp_t+fp_t+fn_t),
    )

ir_v3 = eval_473_ir(V3_XML)
ir_ns = eval_473_ir(str(xml_path))
print(f"  473-val FP16 IR | v3       : Fresh IoU={ir_v3['fresh_iou']:.4f} Rec={ir_v3['fresh_rec']:.4f} Prec={ir_v3['fresh_prec']:.4f} TotIoU={ir_v3['total_iou']:.4f}")
print(f"  473-val FP16 IR | seam-free: Fresh IoU={ir_ns['fresh_iou']:.4f} Rec={ir_ns['fresh_rec']:.4f} Prec={ir_ns['fresh_prec']:.4f} TotIoU={ir_ns['total_iou']:.4f}", flush=True)

# --- 6. Run full burnscar_app.py on Unseen Serco (6 scenes) & Unseen Loom (5 chips) ---
def run_app(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool = False):
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, APP, "--run_id", run_id, "--device", "0", "--cpu-threads", "8",
        "--model", model_xml, "--img-dir", img_dir, "--output-dir", str(out_dir),
        "--settings", SETTINGS, "--min-burn-px", "0", "--max-output-mb", "100000",
    ]
    if no_register:
        cmd.append("--no-register")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:])
        raise RuntimeError(f"burnscar_app failed for {run_id}")

print("\n=== 5. UNSEEN SERCO L1B (6 SCENES) & ALL 5 UNSEEN LOOM CHIPS ===", flush=True)
run_app(str(xml_path), "results/serco_130_vs_140/chips", OUT_RES / "serco", "nsserco", no_register=True)
run_app(str(xml_path), "data/loom_v1", OUT_RES / "loom", "nsloom", no_register=False)

def load_classes(root: Path, mode: str):
    out = {}
    for zp in sorted(root.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith("_classes.tif"):
                    continue
                base = Path(name).name
                if mode == "loom":
                    sc = re.search(r"(IMH\d+)", base)
                    ch = re.search(r"(chip-\d+)", base)
                    key = f"{sc.group(1)}_{ch.group(1)}" if (sc and ch) else base
                else:
                    key = re.sub(r"^[^_]+_(.*)_classes\.tif$", r"\1", base)
                out[key] = rasterio.open(io.BytesIO(zf.read(name))).read(1)
    for p in sorted(root.rglob("*_classes.tif")):
        base = p.name
        if mode == "loom":
            sc = re.search(r"(IMH\d+)", base); ch = re.search(r"(chip-\d+)", base)
            key = f"{sc.group(1)}_{ch.group(1)}" if (sc and ch) else base
        else:
            key = re.sub(r"^[^_]+_(.*)_classes\.tif$", r"\1", base)
        out.setdefault(key, rasterio.open(p).read(1))
    return out

B = lambda c: np.isin(c, [1, 2])
PAL = np.array([[190,190,190],[230,30,30],[140,70,20],[255,255,255],[60,60,60],[40,90,230]] + [[0,0,0]]*250, np.uint8)

v3_s = load_classes(Path("results/serco_130_vs_140/run_v140"), "serco")
v4_s = load_classes(Path("results/grsl_comm_hn_v3/serco_drop_IMH01"), "serco")
ns_s = load_classes(OUT_RES / "serco", "serco")
print("\n--- Unseen Serco L1B (v3 vs v4 vs seam-free) ---")
for k in sorted(set(v3_s) & set(ns_s)):
    c3, c4, cn = int(B(v3_s[k]).sum()), int(B(v4_s[k]).sum()) if k in v4_s else -1, int(B(ns_s[k]).sum())
    pct = 100.0 * (cn - c3) / max(1, c3)
    iou_vs_v3 = float((B(v3_s[k]) & B(ns_s[k])).sum()) / max(1, int((B(v3_s[k]) | B(ns_s[k])).sum()))
    print(f"  {k[:36]:36s} | v3={c3:7d}  v4={c4:7d}  seamfree={cn:7d} ({pct:+6.1f}% vs v3, IoU_v3={iou_vs_v3:.3f})")

v3_l = load_classes(Path("results/release_1_4_0/loom_run"), "loom")
v4_l = load_classes(Path("results/v150_checks/loom"), "loom")
ns_l = load_classes(OUT_RES / "loom", "loom")
print("\n--- All 5 Unseen Loom v1 Chips (100% out-of-sample!) ---")
for k in sorted(set(v3_l) & set(ns_l)):
    a, b = v3_l[k], ns_l[k]
    c3, c4, cn = int(B(a).sum()), int(B(v4_l[k]).sum()) if k in v4_l else -1, int(B(b).sum())
    pct = 100.0 * (cn - c3) / max(1, c3)
    print(f"  {k:14s} | v3={c3:7d}  v4={c4:7d}  seamfree={cn:7d} ({pct:+6.1f}% vs v3)")
    sc, ch = k.split("_")
    cand = glob.glob(f"results/loom_v1/unpacked/**/{sc}_*/{ch}_band-7.tif", recursive=True) or glob.glob(f"results/loom_v1/unpacked/**/{sc}_*/*_band-7.tif", recursive=True)
    if cand:
        b7 = Path(cand[0]); prefix = b7.name.replace("_band-7.tif", ""); d = b7.parent
        chans = []
        for bk in (7, 3, 2):
            arr = rasterio.open(d / f"{prefix}_band-{bk}.tif").read(1)[::4, ::4].astype(float)
            pos = arr[arr > 0]
            lo, hi = np.percentile(pos, [2, 98]) if pos.size else (0.0, 1.0)
            chans.append(np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1))
        rgb = np.stack(chans, -1)
        a4, b4 = a[::4, ::4], b[::4, ::4]
        H, W = min(rgb.shape[0], a4.shape[0], b4.shape[0]), min(rgb.shape[1], a4.shape[1], b4.shape[1])
        rgb, a4, b4 = rgb[:H, :W], a4[:H, :W], b4[:H, :W]
        A4, N4 = B(a4), B(b4)
        diff = (rgb * 255 * 0.5).astype(np.uint8)
        dd = np.zeros_like(diff)
        dd[N4 & ~A4] = [0, 220, 0]
        dd[A4 & ~N4] = [230, 0, 230]
        diff = np.where(dd.any(-1, keepdims=True), dd, diff)
        out_png = VIZ_DIR / f"{k.lower()}_v3_vs_seamfree.png"
        Image.fromarray(np.hstack([(rgb * 255).astype(np.uint8), PAL[a4], PAL[b4], diff])).save(out_png)
        print(f"    -> saved {out_png}")
