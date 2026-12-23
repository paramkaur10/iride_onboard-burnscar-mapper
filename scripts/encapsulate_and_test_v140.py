import hashlib, os, re, shutil, subprocess, sys, zipfile
from datetime import datetime

APP_DIR   = "argos_app/burnscar_l1b"
APP_PY    = os.path.join(APP_DIR, "app", "burnscar_app.py")
CFG_YML   = os.path.join(APP_DIR, "config.yml")
DC_YML    = os.path.join(APP_DIR, "docker-compose.yml")
OLD_DELIV = "deliveries/00_burnt-area-seg_20261212_L1B-onboard"
NEW_DELIV = "deliveries/00_burnt-area-seg_20261213_L1B-onboard"

# 1. Patch argos_app/burnscar_l1b/app/burnscar_app.py to v1.4.0 (stride=224 + cloud-only guard)
code = open(APP_PY).read()
if 'VERSION = "1.3.0"' in code:
    code = code.replace('VERSION = "1.3.0"', 'VERSION = "1.4.0"', 1)
    code = code.replace("import time\n", "import threading\nimport time\n", 1)

    old_store = """    @staticmethod
    def _store(logits, job):
        out, r0, c0, h, w, empty, _ = job
        cls = np.asarray(logits)[0].argmax(0).astype(np.uint8)
        cls[empty] = NODATA_OUT
        out[r0:r0 + h, c0:c0 + w] = cls[:h, :w]"""

    new_store = """    @staticmethod
    def _store(logits, job):
        if job[0] == "blend":
            _, strip, c0, h, w, win, lock, _ = job
            arr = np.asarray(logits, dtype=np.float32)[0][:, :h, :w] * win[:, :h, :w]
            with lock:
                strip[:, :h, c0:c0 + w] += arr
            return
        out, r0, c0, h, w, empty, _ = job
        cls = np.asarray(logits)[0].argmax(0).astype(np.uint8)
        cls[empty] = NODATA_OUT
        out[r0:r0 + h, c0:c0 + w] = cls[:h, :w]"""

    assert old_store in code, "_store anchor not found"
    code = code.replace(old_store, new_store, 1)

    helper = '''
def _dilate3_bool(m):
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] |
        p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
        p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )


def _cloud_halo_guard(cls_map, classes):
    """Suppress burn false positives inside a ~8-12 px halo around cloud edges only."""
    if "cloud" not in classes:
        return cls_map
    c_id = classes.index("cloud")
    b_ids = [classes.index(c) for c in ("fresh", "old") if c in classes]
    if not b_ids:
        return cls_map
    H, W = cls_map.shape
    near_c = np.repeat(np.repeat(_dilate3_bool(cls_map[::4, ::4] == c_id), 4, axis=0), 4, axis=1)[:H, :W]
    is_burn = np.zeros((H, W), dtype=bool)
    for b in b_ids:
        is_burn |= (cls_map == b)
    cls_map[is_burn & near_c] = c_id
    return cls_map


'''
    assert "def classify(" in code, "classify anchor not found"
    code = code.replace("def classify(", helper + "def classify(", 1)

    old_loop = """    for r0 in range(0, H, T):
        h = min(T, H - r0)
        block = img.rows(r0 * S, h * S)[:, :, :W * S]          # (bands, h*S, W*S), as stored
        nod = np.zeros(block.shape[1:], bool)
        for v in nodata:
            nod |= (block == v).all(0)
        if img.last_pad is not None:                            # moved bands: no data where a band has none
            nod |= img.last_pad[:, :W * S] | (block == 0).any(0)
        samples.append(block[:, ::8, ::8][:, ~nod[::8, ::8]])   # every 8th pixel of every 8th row, as stored
        if report:
            dtype = block.dtype
            zeros += (block == 0).sum((1, 2))
            if np.issubdtype(block.dtype, np.integer):
                tops += (block == np.iinfo(block.dtype).max).sum((1, 2))
        if S > 1:                                               # mean of S x S pixels; no data only where all of them are
            block = block.reshape(C, h, S, W, S).mean((2, 4), dtype=np.float32)
            nod = nod.reshape(h, S, W, S).all((1, 3))
        for c0 in range(0, W, T):
            w = min(T, W - c0)
            raw = np.zeros((C, T, T), np.float32)
            raw[:, :h, :w] = block[:, :, c0:c0 + w]
            empty = np.ones((T, T), bool)
            empty[:h, :w] = nod[:, c0:c0 + w]
            if empty.all():
                continue
            if use_otsu_p10_p90:
                x = np.clip(((raw * gain + offset) - n_mu) / n_sd, -z_clip, z_clip)
            else:
                x = (np.clip(raw * gain + offset, 0.0, st["clip"]) - mean) / std
            x[:, empty] = 0.0
            x = np.ascontiguousarray(x[None], dtype=np.float32)
            net.submit(x, (out, r0, c0, h, w, empty, x))
    net.wait()"""

    new_loop = """    stride = max(1, (T * 7) // 8)  # 224 for T=256 (32 px overlap -> 324 tiles; ~15s Myriad X net time)
    num_classes = int(net.out.shape[1])
    w1 = np.maximum(np.hanning(T).astype(np.float32), 1e-3)
    win = (w1[:, None] * w1[None, :])[None, :, :]
    strip = np.zeros((num_classes, T, W), dtype=np.float32)
    nod_mask = np.zeros((H, W), dtype=bool)
    lock = threading.Lock()

    ys = list(range(0, max(1, H - T + 1), stride))
    if H > T and ys[-1] != H - T:
        ys.append(H - T)
    xs = list(range(0, max(1, W - T + 1), stride))
    if W > T and xs[-1] != W - T:
        xs.append(W - T)

    prev_y = 0
    sampled_up_to = 0
    for idx_y, r0 in enumerate(ys):
        if idx_y > 0:
            net.wait()
            dy = r0 - prev_y
            out[prev_y:r0, :] = strip[:, :dy, :].argmax(0).astype(np.uint8)
            rem = T - dy
            if rem > 0:
                strip[:, :rem, :] = strip[:, dy:, :]
            strip[:, rem:, :] = 0.0

        h = min(T, H - r0)
        block = img.rows(r0 * S, h * S)[:, :, :W * S]          # (bands, h*S, W*S), as stored
        nod = np.zeros(block.shape[1:], bool)
        for v in nodata:
            nod |= (block == v).all(0)
        if img.last_pad is not None:                            # moved bands: no data where a band has none
            nod |= img.last_pad[:, :W * S] | (block == 0).any(0)

        new_start = max(0, sampled_up_to - r0) * S
        if new_start < block.shape[1]:
            b_new = block[:, new_start:, :]
            n_new = nod[new_start:, :]
            samples.append(b_new[:, ::8, ::8][:, ~n_new[::8, ::8]])
            if report:
                dtype = block.dtype
                zeros += (b_new == 0).sum((1, 2))
                if np.issubdtype(block.dtype, np.integer):
                    tops += (b_new == np.iinfo(block.dtype).max).sum((1, 2))
            sampled_up_to = r0 + h

        if S > 1:
            block = block.reshape(C, h, S, W, S).mean((2, 4), dtype=np.float32)
            nod = nod.reshape(h, S, W, S).all((1, 3))
        nod_mask[r0:r0 + h, :] |= nod

        for c0 in xs:
            w = min(T, W - c0)
            raw = np.zeros((C, T, T), np.float32)
            raw[:, :h, :w] = block[:, :, c0:c0 + w]
            empty = np.ones((T, T), bool)
            empty[:h, :w] = nod[:, c0:c0 + w]
            if empty.all():
                continue
            if use_otsu_p10_p90:
                x = np.clip(((raw * gain + offset) - n_mu) / n_sd, -z_clip, z_clip)
            else:
                x = (np.clip(raw * gain + offset, 0.0, st["clip"]) - mean) / std
            x[:, empty] = 0.0
            x = np.ascontiguousarray(x[None], dtype=np.float32)
            net.submit(x, ("blend", strip, c0, h, w, win, lock, x))
        prev_y = r0

    net.wait()
    h_last = min(T, H - prev_y)
    out[prev_y:prev_y + h_last, :] = strip[:, :h_last, :].argmax(0).astype(np.uint8)
    out = _cloud_halo_guard(out, st["classes"])
    out[nod_mask] = NODATA_OUT"""

    assert old_loop in code, "tile loop anchor not found"
    code = code.replace(old_loop, new_loop, 1)
    open(APP_PY, "w").write(code)

for yml in (CFG_YML, DC_YML):
    txt = open(yml).read()
    txt = txt.replace("Modified:    2026-12-12", "Modified:    2026-12-13")
    txt = txt.replace("Version:     1.3.0", "Version:     1.4.0")
    open(yml, "w").write(txt)

# 2. Encapsulate via official ArgOS SDK to generate a new Task ID zip
enc_dir = "argos_sdk/encapsulated_apps"
os.makedirs(enc_dir, exist_ok=True)
before_zips = set(os.listdir(enc_dir))
res_enc = subprocess.run(
    [sys.executable, "argos_sdk/application_encapsulator.py",
     "--app_folder_path", os.path.abspath(APP_DIR), "--skip_validation"],
    capture_output=True, text=True, check=True
)
print(res_enc.stdout.strip())
new_zips = sorted(set(os.listdir(enc_dir)) - before_zips)
assert len(new_zips) == 1, f"Expected 1 new zip in {enc_dir}, got {new_zips}"
new_task_zip = new_zips[0]
new_task_id = new_task_zip[:-4]
new_task_zip_path = os.path.join(enc_dir, new_task_zip)
print(f"\nNEW ENCAPSULATED TASK ZIP: {new_task_zip_path}")

# 3. Run the official 8-test ArgOS SDK Docker test suite
app_to_test_zip = "argos_sdk/test_suite/app-to-test/app.zip"
shutil.copy2(new_task_zip_path, app_to_test_zip)
res_suite = subprocess.run(
    [sys.executable, "main.py", "--zip-path", "../app-to-test/app.zip"],
    cwd="argos_sdk/test_suite/src",
    capture_output=True, text=True
)
clean_stdout = res_suite.stdout.replace("\r", "\n")
clean_stderr = res_suite.stderr.replace("\r", "\n")
print("\n=== ARGOS SDK TEST SUITE OUTPUT ===")
print(clean_stdout.strip())
if clean_stderr.strip():
    print("\n=== STDERR ===")
    print(clean_stderr.strip())
assert res_suite.returncode == 0, f"SDK test suite failed (exit code {res_suite.returncode})"

# 4. Build clean 20261213 delivery folder & zip with new task_id, updated docs, performance_report.txt, and SHA256SUMS
shutil.rmtree(NEW_DELIV, ignore_errors=True)
shutil.copytree(OLD_DELIV, NEW_DELIV)
old_task_id = None
for fn in os.listdir(NEW_DELIV):
    if fn.endswith(".zip") and len(fn) == 30:
        old_task_id = fn[:-4]
        os.remove(os.path.join(NEW_DELIV, fn))
shutil.copy2(new_task_zip_path, os.path.join(NEW_DELIV, new_task_zip))

# Update version/date/task_id references in README.md or markdown docs if present
for fn in os.listdir(NEW_DELIV):
    if fn.endswith(".md"):
        p = os.path.join(NEW_DELIV, fn)
        txt = open(p).read()
        txt = txt.replace("1.3.0", "1.4.0").replace("2026-12-12", "2026-12-13").replace("20261212", "20261213")
        if old_task_id:
            txt = txt.replace(old_task_id, new_task_id)
        open(p, "w").write(txt)

now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
sample_files = " ".join(sorted(os.listdir("argos_sdk/test_suite/app-to-test/sample_data")))
perf_header = (
    f"ArgOS SDK test suite, {now_str}, package L1B-onboard 1.4.0, "
    f"application {new_task_zip}, model burnscar_pynas_r2f4_scaleinv_v3\n"
    f"sample: {sample_files}\n"
    f"this machine has no Myriad X: the network ran on the CPU, one inference thread; limit 40 s per chip\n\n"
)
open(os.path.join(NEW_DELIV, "performance_report.txt"), "w").write(perf_header + clean_stdout.strip() + "\n")

sums = []
for root_dir, _, files in os.walk(NEW_DELIV):
    for fn in sorted(files):
        if fn == "SHA256SUMS":
            continue
        full = os.path.join(root_dir, fn)
        rel = os.path.relpath(full, NEW_DELIV)
        h = hashlib.sha256(open(full, "rb").read()).hexdigest()
        sums.append(f"{h}  {rel}")
open(os.path.join(NEW_DELIV, "SHA256SUMS"), "w").write("\n".join(sorted(sums)) + "\n")

outer_zip = NEW_DELIV + ".zip"
if os.path.exists(outer_zip):
    os.remove(outer_zip)
with zipfile.ZipFile(outer_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for root_dir, _, files in os.walk(NEW_DELIV):
        for fn in sorted(files):
            full = os.path.join(root_dir, fn)
            arc = os.path.relpath(full, os.path.dirname(NEW_DELIV))
            zf.write(full, arc)

print(f"\nFINAL VERIFIED DELIVERY READY: {outer_zip} ({os.path.getsize(outer_zip)/1e6:.2f} MB)")
print(f"NEW TASK ID: {new_task_id} ({new_task_zip})")
