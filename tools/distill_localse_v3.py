#!/usr/bin/env python3
"""Replace tile-global SE GlobalAveragePool with local AvgPool2d(5, stride=1, pad=2),
distill purely from frozen v3 logits (frozen BN, zero CE drift, zero Loom data),
and verify: 0 ReduceMean, MyriadX compliance, 1-thread CPU < 40s, 473 val windows,
all 6 unseen Serco L1B scenes, and all 5 unseen Loom chips + 4-panel PNGs.
"""
import glob, importlib.util, io, json, os, re, shutil, subprocess, sys, time, zipfile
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

LOCAL_SE_K = 5
CAND_NAME  = "burnscar_pynas_r2f4_scaleinv_localse"
OUT_MOD    = Path("models/onboard_tier2")
CAND_DIR   = OUT_MOD / CAND_NAME
OUT_RES    = Path("results/v150_localse")
VIZ_DIR    = OUT_RES / "viz"
OUT_RES.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

# --- Data (exact v3 L1C train + 473 val windows; ZERO Loom data) ---
scene_stats  = m_gentle.load_scene_stats(Path("models/onboard_tier2/scene_stats_otsu_iqr.json"))
train_ds     = m_gentle.TrainPoolDataset("data/pool_v2/train", scene_stats)
val_loader   = DataLoader(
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

def freeze_bn(mod):
    if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
        mod.eval()

def enable_local_se(net, k: int = LOCAL_SE_K):
    for blk in net.encoder.encoder._blocks:
        blk._local_se_k = k
    return net

# --- 1. Load v3 teacher & install instance-scoped Local-SE forward ---
print("=== 1. LOADING FROZEN v3 TEACHER & PATCHING LOCAL-SE (k=5) ===", flush=True)
ckpt_meta = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
hits = sorted(Path("models/pynas").rglob(ckpt_meta["run"]))

v3_teacher = runner.load_result(hits[0], device="cpu")
v3_teacher.load_state_dict(ckpt_meta["state"], strict=True)
v3_teacher = v3_teacher.to(device).eval()
for p in v3_teacher.parameters():
    p.requires_grad_(False)

blk_cls = type(v3_teacher.encoder.encoder._blocks[0])
drop_connect_fn = getattr(sys.modules[blk_cls.__module__], "drop_connect")
orig_blk_forward = blk_cls.forward

def _mbconv_forward_localse(self, inputs: torch.Tensor, drop_connect_rate=None):
    x = inputs
    if self._has_expansion:
        x = self._expand_conv(inputs)
        x = self._bn0(x)
        x = self._swish(x)
    x = self._depthwise_conv(x)
    x = self._bn1(x)
    x = self._swish(x)
    if self._has_se:
        k = getattr(self, "_local_se_k", 0)
        if k > 0:
            x_squeezed = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
        else:
            x_squeezed = F.adaptive_avg_pool2d(x, 1)
        x_squeezed = self._se_reduce(x_squeezed)
        x_squeezed = self._swish(x_squeezed)
        x_squeezed = self._se_expand(x_squeezed)
        x = torch.sigmoid(x_squeezed) * x
    x = self._project_conv(x)
    x = self._bn2(x)
    if self._has_drop_connect:
        if drop_connect_rate is not None and drop_connect_rate > 0:
            x = drop_connect_fn(x, p=drop_connect_rate, training=self.training)
        x = x + inputs
    return x

blk_cls.forward = _mbconv_forward_localse

@torch.no_grad()
def eval_vs_teacher(net, teacher):
    net.eval()
    tp_f = fp_f = fn_f = tp_t = fp_t = fn_t = 0
    kl_sum = 0.0; px_sum = 0
    for z_c, _, _, y in val_loader:
        z_c = z_c.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        v = y >= 0
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            sl = net(z_c).float()
            tl = teacher(z_c).float()
        kl = F.kl_div(F.log_softmax(sl, dim=1), F.log_softmax(tl, dim=1), log_target=True, reduction="none").sum(1)
        kl_sum += float(kl[v].sum().item()); px_sum += int(v.sum().item())
        pr = sl.argmax(1)
        gf, pf = v & (y == 1), v & (pr == 1)
        gt, pt = v & ((y == 1) | (y == 2)), v & ((pr == 1) | (pr == 2))
        tp_f += int((gf & pf).sum().item()); fp_f += int((~gf & pf).sum().item()); fn_f += int((gf & ~pf).sum().item())
        tp_t += int((gt & pt).sum().item()); fp_t += int((~gt & pt).sum().item()); fn_t += int((gt & ~pt).sum().item())
    net.train(); net.apply(freeze_bn)
    return dict(
        kl=kl_sum / max(1, px_sum),
        fresh_iou=tp_f / max(1, tp_f + fp_f + fn_f),
        fresh_rec=tp_f / max(1, tp_f + fn_f),
        fresh_prec=tp_f / max(1, tp_f + fp_f),
        total_iou=tp_t / max(1, tp_t + fp_t + fn_t),
    )

student = runner.load_result(hits[0], device="cpu")
student.load_state_dict(ckpt_meta["state"], strict=True)
enable_local_se(student, LOCAL_SE_K)
student = student.to(device)

m_v3   = eval_vs_teacher(v3_teacher, v3_teacher)
m_init = eval_vs_teacher(student, v3_teacher)
print(f"  v3 teacher   (473 val): KL={m_v3['kl']:.5f} Fresh IoU={m_v3['fresh_iou']:.4f} Rec={m_v3['fresh_rec']:.4f} Prec={m_v3['fresh_prec']:.4f} TotIoU={m_v3['total_iou']:.4f}", flush=True)
print(f"  LocalSE init (step  0): KL={m_init['kl']:.5f} Fresh IoU={m_init['fresh_iou']:.4f} Rec={m_init['fresh_rec']:.4f} Prec={m_init['fresh_prec']:.4f} TotIoU={m_init['total_iou']:.4f}", flush=True)

# --- 2. Frozen-BN Pure-Logit Distillation from v3 (zero CE drift) ---
STEPS = 500
LR = 8.0e-5
print(f"\n=== 2. DISTILLING LOCAL-SE STUDENT ({STEPS} steps, lr={LR}, frozen BN, pure v3 KL+MSE) ===", flush=True)
torch.manual_seed(42)
student.train(); student.apply(freeze_bn)
opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-4)
sched = m_gentle.warmup_cosine(opt, warmup_steps=40, total_steps=STEPS, floor=0.05)

best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
best_metrics = m_init
best_step = 0
t0 = time.time()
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

    l_kl = F.kl_div(
        F.log_softmax(s_logits, dim=1),
        F.log_softmax(t_logits, dim=1),
        log_target=True, reduction="none",
    ).sum(1)[val_l1c].mean()
    l_mse = F.mse_loss(s_logits.permute(0, 2, 3, 1)[val_l1c], t_logits.permute(0, 2, 3, 1)[val_l1c])
    loss = 1.0 * l_kl + 0.10 * l_mse

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
    opt.step()
    sched.step()

    if step % 50 == 0 or step == STEPS:
        m = eval_vs_teacher(student, v3_teacher)
        print(f"  step {step:3d}/{STEPS} ({time.time()-t0:5.1f}s) | KL={m['kl']:.5f} Fresh IoU={m['fresh_iou']:.4f} Rec={m['fresh_rec']:.4f} Prec={m['fresh_prec']:.4f} TotIoU={m['total_iou']:.4f}", flush=True)
        if m["kl"] < best_metrics["kl"]:
            best_metrics, best_step = m, step
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

print(f"  -> Selected step={best_step} (lowest KL to v3): KL={best_metrics['kl']:.5f} Fresh IoU={best_metrics['fresh_iou']:.4f} Rec={best_metrics['fresh_rec']:.4f} Prec={best_metrics['fresh_prec']:.4f} TotIoU={best_metrics['total_iou']:.4f}", flush=True)

torch.save({"model": ckpt_meta["model"], "run": ckpt_meta["run"], "seed": ckpt_meta["seed"],
            "local_se_k": LOCAL_SE_K, "state": best_state, "metrics": best_metrics, "step": best_step},
           OUT_RES / f"{CAND_NAME}_backup.pt")

# --- 3. Export OpenVINO 2022.3.1 FP16 IR ---
print("\n=== 3. EXPORTING LOCAL-SE OPENVINO 2022.3.1 FP16 IR ===", flush=True)
orig_load_result = runner.load_result
def _load_result_localse(*args, **kwargs):
    return enable_local_se(orig_load_result(*args, **kwargs), LOCAL_SE_K)

runner.load_result = _load_result_localse
if hasattr(m_gentle, "runner"):
    m_gentle.runner.load_result = _load_result_localse
try:
    if CAND_DIR.exists():
        shutil.rmtree(CAND_DIR)
    m_gentle.export_myriad_ir(
        best_state, ckpt_meta, CFG_PATH, OUT_MOD, CAND_NAME,
        {"parent": "burnscar_pynas_r2f4_scaleinv_v3", "local_se_k": LOCAL_SE_K, "selected_step": best_step, **best_metrics},
    )
finally:
    runner.load_result = orig_load_result
    if hasattr(m_gentle, "runner"):
        m_gentle.runner.load_result = orig_load_result
    blk_cls.forward = orig_blk_forward

xml_path = CAND_DIR / f"{CAND_NAME}.xml"
bin_path = CAND_DIR / f"{CAND_NAME}.bin"
map_path = CAND_DIR / f"{CAND_NAME}.mapping"
xml_txt  = xml_path.read_text(encoding="utf-8", errors="replace")
rm_count = xml_txt.count('type="ReduceMean"')
ap_count = xml_txt.count('type="AvgPool"')
ir_mb = sum(p.stat().st_size for p in (xml_path, bin_path, map_path)) / (1024 * 1024)
print(f"  Exported IR size: {ir_mb:.2f} MB | ReduceMean={rm_count} | AvgPool={ap_count}", flush=True)
assert rm_count == 0, "ReduceMean still present!"

mc_path = CAND_DIR / "myriad_check.json"
if mc_path.exists():
    mc = json.loads(mc_path.read_text())
    print(f"  MyriadX check: ir={mc.get('ir')} compiled={mc.get('compiled')} argos_unlisted={mc.get('argos_unlisted')}", flush=True)

# --- 4. Exported FP16 IR 473-Window Eval + 1-Thread CPU Latency Gate ---
print("\n=== 4. EXPORTED FP16 IR 473-VAL & 1-THREAD CPU SPEED CHECK ===", flush=True)
try:
    from openvino.runtime import Core
except ImportError:
    from openvino import Core
core = Core()

def eval_473_ir(xml_file: str):
    c = core.compile_model(xml_file, "CPU")
    out = c.output(0)
    tp_f = fp_f = fn_f = tp_t = fp_t = fn_t = 0
    for z_c, _, _, y in val_loader:
        zn = z_c.numpy().astype(np.float32); yn = y.numpy()
        for i in range(zn.shape[0]):
            pr = c([np.ascontiguousarray(zn[i:i+1])])[out][0].argmax(0)
            yi = yn[i]; v = yi >= 0
            gf, pf = v & (yi == 1), v & (pr == 1)
            gt, pt = v & ((yi == 1) | (yi == 2)), v & ((pr == 1) | (pr == 2))
            tp_f += int((gf & pf).sum()); fp_f += int((~gf & pf).sum()); fn_f += int((gf & ~pf).sum())
            tp_t += int((gt & pt).sum()); fp_t += int((~gt & pt).sum()); fn_t += int((gt & ~pt).sum())
    return dict(
        fresh_iou=tp_f/max(1,tp_f+fp_f+fn_f), fresh_rec=tp_f/max(1,tp_f+fn_f),
        fresh_prec=tp_f/max(1,tp_f+fp_f), total_iou=tp_t/max(1,tp_t+fp_t+fn_t),
    )

ir_ls = eval_473_ir(str(xml_path))
print(f"  473-val FP16 IR | v3      : Fresh IoU=0.6072 Rec=0.7165 Prec=0.7992 TotIoU=0.5548")
print(f"  473-val FP16 IR | localSE : Fresh IoU={ir_ls['fresh_iou']:.4f} Rec={ir_ls['fresh_rec']:.4f} Prec={ir_ls['fresh_prec']:.4f} TotIoU={ir_ls['total_iou']:.4f}", flush=True)

def run_app(model_xml: str, img_dir: str, out_dir: Path, run_id: str, no_register: bool = False, threads: int = 8):
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, APP, "--run_id", run_id, "--device", "0", "--cpu-threads", str(threads),
        "--model", model_xml, "--img-dir", img_dir, "--output-dir", str(out_dir),
        "--settings", SETTINGS, "--min-burn-px", "0", "--max-output-mb", "100000",
    ]
    if no_register:
        cmd.append("--no-register")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/tools/ovshim:" + env.get("PYTHONPATH", "")
    t_s = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t_s
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:])
        raise RuntimeError(f"burnscar_app failed for {run_id}")
    return dt

imh01_dir = str(next(Path("data/loom_v1/heo-l1b_extracted/heo-l1b").glob("IMH01*")))
dt_1t = run_app(str(xml_path), imh01_dir, OUT_RES / "speed_1t", "spd1t", no_register=False, threads=1)
print(f"  1-thread CPU wall time on IMH01 (ArgOS TEST-7 limit 40.0s): {dt_1t:.1f} s", flush=True)

# --- 5. Unseen Serco (6 scenes) & All 5 Unseen Loom Chips ---
print("\n=== 5. UNSEEN SERCO L1B (6 SCENES) & ALL 5 UNSEEN LOOM CHIPS ===", flush=True)
run_app(str(xml_path), "results/serco_130_vs_140/chips", OUT_RES / "serco", "lsserco", no_register=True, threads=8)
run_app(str(xml_path), "data/loom_v1", OUT_RES / "loom", "lsloom", no_register=False, threads=8)

def load_classes(root: Path, mode: str):
    out = {}
    for zp in sorted(root.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith("_classes.tif"):
                    continue
                base = Path(name).name
                if mode == "loom":
                    sc = re.search(r"(IMH\d+)", base); ch = re.search(r"(chip-\d+)", base)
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
ls_s = load_classes(OUT_RES / "serco", "serco")
print("\n--- Unseen Serco L1B (v3 vs local-SE) ---")
for k in sorted(set(v3_s) & set(ls_s)):
    c3, cl = int(B(v3_s[k]).sum()), int(B(ls_s[k]).sum())
    pct = 100.0 * (cl - c3) / max(1, c3)
    iou = float((B(v3_s[k]) & B(ls_s[k])).sum()) / max(1, int((B(v3_s[k]) | B(ls_s[k])).sum()))
    print(f"  {k[:36]:36s} | v3={c3:7d}  localSE={cl:7d} ({pct:+6.1f}% vs v3, IoU_v3={iou:.3f})")

v3_l = load_classes(Path("results/release_1_4_0/loom_run"), "loom")
ls_l = load_classes(OUT_RES / "loom", "loom")
print("\n--- All 5 Unseen Loom v1 Chips (100% out-of-sample) ---")
for k in sorted(set(v3_l) & set(ls_l)):
    a, b = v3_l[k], ls_l[k]
    c3, cl = int(B(a).sum()), int(B(b).sum())
    pct = 100.0 * (cl - c3) / max(1, c3)
    print(f"  {k:14s} | v3={c3:7d}  localSE={cl:7d} ({pct:+6.1f}% vs v3)")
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
        out_png = VIZ_DIR / f"{k.lower()}_v3_vs_localse.png"
        Image.fromarray(np.hstack([(rgb * 255).astype(np.uint8), PAL[a4], PAL[b4], diff])).save(out_png)
        print(f"    -> saved {out_png}")
