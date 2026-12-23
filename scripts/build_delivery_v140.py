import hashlib, json, os, re, shutil, subprocess, sys, time, zipfile

SRC_DELIV = "deliveries/00_burnt-area-seg_20261212_L1B-onboard"
DST_DELIV = "deliveries/00_burnt-area-seg_20261213_L1B-onboard"
DST_ZIP   = DST_DELIV + ".zip"
INNER_ZIP_NAME = "027bac28375e531a1c8766d289.zip"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def patch_burnscar_app(src_code: str) -> str:
    # 1. Bump VERSION to 1.4.0
    code, n = re.subn(r'VERSION\s*=\s*"[^"]+"', 'VERSION = "1.4.0"', src_code, count=1)
    assert n == 1, "Could not find VERSION assignment"

    # 2. Add threading import if missing
    if "import threading" not in code:
        code = code.replace("import time\n", "import threading\nimport time\n", 1)

    # 3. Update Network._store to support both legacy direct-write and blended strip accumulation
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

    assert old_store in code, "Could not find Network._store block"
    code = code.replace(old_store, new_store, 1)

    # 4. Add pure-NumPy 4x cloud/shadow halo guard helper right before classify()
    helper = '''
def _dilate3_bool(m):
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] |
        p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
        p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )


def _cloud_shadow_halo_guard(cls_map, classes):
    """Suppress burn false positives inside a ~8-12 px halo around cloud/shadow (pure NumPy, <0.1s)."""
    if "cloud" not in classes or "shadow" not in classes:
        return cls_map
    c_id = classes.index("cloud")
    s_id = classes.index("shadow")
    b_ids = [classes.index(c) for c in ("fresh", "old") if c in classes]
    if not b_ids:
        return cls_map
    H, W = cls_map.shape
    near_c = np.repeat(np.repeat(_dilate3_bool(cls_map[::4, ::4] == c_id), 4, axis=0), 4, axis=1)[:H, :W]
    near_s = np.repeat(np.repeat(_dilate3_bool(cls_map[::4, ::4] == s_id), 4, axis=0), 4, axis=1)[:H, :W]
    is_burn = np.zeros((H, W), dtype=bool)
    for b in b_ids:
        is_burn |= (cls_map == b)
    cls_map[is_burn & near_c] = c_id
    cls_map[is_burn & (~near_c) & near_s] = s_id
    return cls_map


'''
    assert "def classify(" in code, "Could not find def classify("
    code = code.replace("def classify(", helper + "def classify(", 1)

    # 5. Replace the tile loop in classify() with streaming stride=T//2 Hann blending + halo guard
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

    new_loop = """    stride = max(1, T // 2)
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

        # Sample each row only once for stats & spectral_check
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
    out = _cloud_shadow_halo_guard(out, st["classes"])
    out[nod_mask] = NODATA_OUT"""

    assert old_loop in code, "Could not find classify() tile loop"
    code = code.replace(old_loop, new_loop, 1)
    return code

def main():
    if os.path.exists(DST_DELIV):
        shutil.rmtree(DST_DELIV)
    shutil.copytree(SRC_DELIV, DST_DELIV)

    # Extract inner zip, patch burnscar_app.py, re-zip
    inner_zip = os.path.join(DST_DELIV, INNER_ZIP_NAME)
    tmp_inner = os.path.join(DST_DELIV, "_tmp_inner")
    with zipfile.ZipFile(inner_zip, "r") as zf:
        zf.extractall(tmp_inner)

    app_py = os.path.join(tmp_inner, "app", "burnscar_app.py")
    patched = patch_burnscar_app(open(app_py).read())
    open(app_py, "w").write(patched)

    # Smoke-test patched burnscar_app.py end-to-end on IMH08 chip-1
    import glob
    b7 = [p for p in sorted(glob.glob("results/loom_v1/unpacked/**/*_band-7.tif", recursive=True)) if "IMH08" in p and "chip-1_" in p][0]
    smoke_in = "/tmp/smoke_v140_in"
    smoke_out = "/tmp/smoke_v140_out"
    shutil.rmtree(smoke_in, ignore_errors=True)
    shutil.rmtree(smoke_out, ignore_errors=True)
    os.makedirs(smoke_in, exist_ok=True)
    os.makedirs(smoke_out, exist_ok=True)
    chip_dir = os.path.dirname(b7)
    prefix = os.path.basename(b7).replace("_band-7.tif", "")
    for f in glob.glob(os.path.join(chip_dir, f"{prefix}_band-*.tif")):
        os.symlink(os.path.abspath(f), os.path.join(smoke_in, os.path.basename(f)))

    model_xml = os.path.join(DST_DELIV, "models", "burnscar_pynas_r2f4_scaleinv_v3.xml")
    settings_json = os.path.join(tmp_inner, "app", "model_input.json")
    shim = (
        "import runpy, sys; "
        "import openvino; sys.modules.setdefault('openvino.runtime', openvino); "
        "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    cmd = [
        sys.executable, "-c", shim, app_py,
        "--run_id", "v140test",
        "--device", "0",
        "--cpu-threads", "2",
        "--model", model_xml,
        "--img-dir", smoke_in,
        "--output-dir", smoke_out,
        "--settings", settings_json,
    ]
    print("Running end-to-end CLI smoke test on IMH08 chip-1...")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        sys.exit(res.returncode)
    print(f"Smoke test PASSED in {dt:.2f}s (budget < 40s)")

    # Repack inner zip
    os.remove(inner_zip)
    with zipfile.ZipFile(inner_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for r, _, fs in os.walk(tmp_inner):
            for f in sorted(fs):
                full = os.path.join(r, f)
                zf.write(full, os.path.relpath(full, tmp_inner))
    shutil.rmtree(tmp_inner)

    # Regenerate SHA256SUMS
    sums = []
    for r, _, fs in os.walk(DST_DELIV):
        for f in sorted(fs):
            if f == "SHA256SUMS":
                continue
            full = os.path.join(r, f)
            rel = os.path.relpath(full, DST_DELIV)
            sums.append(f"{sha256_file(full)}  {rel}")
    open(os.path.join(DST_DELIV, "SHA256SUMS"), "w").write("\n".join(sorted(sums)) + "\n")

    # Package final delivery zip
    if os.path.exists(DST_ZIP):
        os.remove(DST_ZIP)
    with zipfile.ZipFile(DST_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        base_name = os.path.basename(DST_DELIV)
        for r, _, fs in os.walk(DST_DELIV):
            for f in sorted(fs):
                full = os.path.join(r, f)
                rel = os.path.join(base_name, os.path.relpath(full, DST_DELIV))
                zf.write(full, rel)

    print(f"\nPACKAGED DELIVERY READY: {DST_ZIP} ({os.path.getsize(DST_ZIP)/1e6:.2f} MB)")

if __name__ == "__main__":
    main()
