#!/usr/bin/env python3
"""Checks for the scale-invariant L1B-onboard app before delivery. Everything it writes stays under --out.

  run      the app on a folder (chips and/or ground products), every class map kept (min burn px 0)
  stretch  each real chip rewritten with per-band on-board-like gain/offset (rounded, clipped to 1..65535),
           the app run on each version, maps compared with the unstretched one        (checks 2, 5)
  compare  two sets of class maps compared where they overlap on the ground (reprojected, nearest)
           e.g. new app on ground L1B vs paper reference maps (1, 4), chip vs its ground frame (3)

Examples (from the project folder, venv active):
  python tools/verify_scaleinv.py stretch --chips results/loom_v1/unpacked --out results/scaleinv_checks/stretch
  python tools/verify_scaleinv.py run --img-dir data/enrico_l1b_2026 --out results/scaleinv_checks/ground
  python tools/verify_scaleinv.py compare --a results/scaleinv_checks/ground/maps --b results/<paper L1C maps> \
         --out results/scaleinv_checks/cmp_ground_vs_paper
"""
import argparse, csv, glob, json, os, re, shutil, subprocess, sys, zipfile
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
APP = os.path.join(ROOT, "argos_app/burnscar_l1b/app/burnscar_app.py")
MODEL = os.path.join(ROOT, "argos_sdk/models/burnscar_pynas_r2f4_scaleinv.xml")
CHIP = re.compile(r"^(chip-\d+)_band-(\d+)\.tif$")


def test_settings(out, layouts):
    s = json.load(open(os.path.join(os.path.dirname(APP), "model_input.json")))
    s["layouts"] = layouts                                    # test copy only; the delivered file is not touched
    p = os.path.join(out, "model_input_test.json"); json.dump(s, open(p, "w"), indent=1)
    return p, s


def run_app(img_dir, out, layouts, device, model=None, settings_edit=None, register=True):
    """Runs the app; returns {image id: class map path} and the run's summary records."""
    os.makedirs(out, exist_ok=True)
    settings, st = test_settings(out, layouts)
    if settings_edit:
        settings_edit(st); json.dump(st, open(settings, "w"), indent=1)
    o = os.path.join(out, "app_out"); shutil.rmtree(o, ignore_errors=True); os.makedirs(o)
    r = subprocess.run([sys.executable, APP, "--run_id", "chk", "--device", str(device), "--model", model or MODEL,
                        "--img-dir", img_dir, "--output-dir", o, "--settings", settings, "--min-burn-px", "0",
                        "--max-output-mb", "100000"] + ([] if register else ["--no-register"]),
                       capture_output=True, text=True)
    open(os.path.join(out, "app_log.txt"), "w").write(r.stdout + r.stderr)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit(f"app failed on {img_dir}")
    maps = os.path.join(out, "maps"); os.makedirs(maps, exist_ok=True)
    recs = []
    for z in glob.glob(os.path.join(o, "**", "*.zip"), recursive=True):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if n.endswith("_classes.tif"):
                with open(os.path.join(maps, os.path.basename(n)), "wb") as f:
                    f.write(zf.read(n))
            elif n.endswith(".json"):
                try:
                    recs += json.loads(zf.read(n)).get("images", [])
                except Exception:
                    pass
    for rec in recs:
        sc = rec.get("spectral_check", {})
        print(f"  {rec['image'][:70]:70s} fresh {rec.get('fresh_px', 0):>9} old {rec.get('old_px', 0):>8} "
              f"water {rec.get('water_px', 0):>9} cloud {rec.get('cloud_px', 0):>8}  check {sc.get('result')} "
              f"maps_valid {rec.get('maps_valid')}  {rec.get('seconds')} s")
    json.dump(recs, open(os.path.join(out, "records.json"), "w"), indent=1)
    return {r_["image"]: os.path.join(maps, r_["map"]) for r_ in recs if r_.get("map")}, recs


def metrics(a, b, classes, valid):
    fresh, old = classes.index("fresh"), classes.index("old")
    def iou(x, y):
        u = (x | y).sum(); return float((x & y).sum() / u) if u else float("nan")
    A, B = a[valid], b[valid]
    return dict(px=int(valid.sum()), same_class=round(float((A == B).mean()), 4) if valid.any() else None,
                fresh_iou=round(iou(A == fresh, B == fresh), 4),
                burn_iou=round(iou(np.isin(A, [fresh, old]), np.isin(B, [fresh, old])), 4),
                fresh_a=int((A == fresh).sum()), fresh_b=int((B == fresh).sum()),
                water_agree=round(iou(A == classes.index("water"), B == classes.index("water")), 4),
                cloud_agree=round(iou(A == classes.index("cloud"), B == classes.index("cloud")), 4))


# ---- stretch -----------------------------------------------------------------------------------------------------
def cases(seed):
    # on-board value = k * radiance + c, measured on IMH05 chip-6 (blue, green, red, NIR; red edge interpolated)
    # and on IMH01 2025 against Sentinel-2: a chip of one acquisition rewritten as if from another
    k05 = np.array([11.80, 14.72, 22.50, 23.5, 25.5, 28.0, 30.32]); c05 = np.array([-234, -305, -586, -620, -700, -760, -812.])
    k01 = np.array([6.79, 7.50, 8.54, 8.92, 9.56, 10.83, 13.77])
    rng = np.random.default_rng(seed)
    c = {"x2": (np.full(7, 2.0), np.zeros(7)), "x0.5": (np.full(7, 0.5), np.zeros(7)),
         "like_IMH01_2025": (k01 / k05, -(k01 / k05) * c05),
         "like_IMH05_from_IMH01": (k05 / k01, c05),
         "offsets_pm500": (np.ones(7), np.array([300, -200, 400, -300, 500, 200, -400.])),
         "x3_plus2000_saturating": (np.full(7, 3.0), np.full(7, 2000.0))}
    for i in range(4):
        c[f"random_{i}"] = (rng.uniform(0.5, 3.0, 7), rng.uniform(-800, 800, 7))
    return c


def stretch(a):
    _, settings = test_settings(os.makedirs(a.out, exist_ok=True) or a.out, ["chips"])
    classes = settings["classes"]
    chips = {}
    for f in glob.glob(os.path.join(a.chips, "**", "chip-*_band-*.tif"), recursive=True):
        m = CHIP.match(os.path.basename(f))
        chips.setdefault((os.path.dirname(f), m.group(1)), []).append(f)
    rows = []
    for (d, cid), files in sorted(chips.items()):
        prod = os.path.basename(d); tag = f"{prod[:5]}_{prod[17:32] if len(prod) > 32 else prod}_{cid}"
        print(f"== {prod} {cid}", flush=True)
        base = None
        for name, (g, b) in [("original", (np.ones(7), np.zeros(7)))] + list(cases(a.seed).items()):
            tmp = os.path.join(a.out, "tmp", tag, name, prod); shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)
            os.makedirs(tmp)
            clip = {}
            for f in files:
                k = int(CHIP.match(os.path.basename(f)).group(2))
                if name == "original" or not 1 <= k <= 7:
                    os.symlink(os.path.abspath(f), os.path.join(tmp, os.path.basename(f))); continue
                with rasterio.open(f) as s:
                    v = s.read(1); prof = s.profile
                nz = v > 0
                w = np.rint(g[k - 1] * v.astype(np.float64) + b[k - 1])
                clip[k] = round(float(((w[nz] < 1) | (w[nz] > 65535)).mean()) * 100, 2)
                with rasterio.open(os.path.join(tmp, os.path.basename(f)), "w", **prof) as t:
                    t.write(np.where(nz, np.clip(w, 1, 65535), 0).astype(np.uint16), 1)
            maps, recs = run_app(os.path.dirname(tmp), os.path.join(a.out, "runs", tag, name), ["chips"], a.device)
            with rasterio.open(list(maps.values())[0]) as s:
                m = s.read(1)
            shutil.rmtree(os.path.dirname(tmp))                 # stretched chips are big: drop them after the run
            if base is None:
                base = m; continue
            valid = (base != 255) & (m != 255)
            row = dict(chip=tag, case=name, max_clipped_pct=max(clip.values()), **metrics(base, m, classes, valid))
            rows.append(row)
            print(f"   {name:24s} same {row['same_class']:.4f} fresh IoU {row['fresh_iou']:.4f} burn IoU "
                  f"{row['burn_iou']:.4f} fresh px {row['fresh_b']} (orig {row['fresh_a']}) clipped {row['max_clipped_pct']}%",
                  flush=True)
    write_rows(rows, os.path.join(a.out, "stretch.csv"))
    for label, sel in (("no clipping (max band <= 1%)", [r for r in rows if r["max_clipped_pct"] <= 1.0]),
                       ("clipped (> 1% of a band at the floor or ceiling)", [r for r in rows if r["max_clipped_pct"] > 1.0])):
        bad = [r for r in sel if r["same_class"] < 0.98 or (r["fresh_a"] > 2000 and r["fresh_iou"] < 0.95)]
        print(f"\nSTRETCH {label}: {len(sel)} runs, {len(bad)} below same-class 0.98 / fresh IoU 0.95"
              + "".join(f"\n  FAIL {r['chip']} {r['case']} clipped {r['max_clipped_pct']}%" for r in bad))


# ---- compare -----------------------------------------------------------------------------------------------------
def compare(a):
    os.makedirs(a.out, exist_ok=True)
    classes = json.load(open(os.path.join(os.path.dirname(APP), "model_input.json")))["classes"]
    A = sorted(glob.glob(os.path.join(a.a, "**", "*.tif"), recursive=True))
    B = sorted(glob.glob(os.path.join(a.b, "**", "*.tif"), recursive=True))
    rows = []
    for fa in A:
        with rasterio.open(fa) as sa:
            ma, ta, ca, ba = sa.read(1), sa.transform, sa.crs, sa.bounds
            for fb in B:
                with rasterio.open(fb) as sb:
                    if sb.crs != ca:
                        continue                              # maps of one area share a CRS (UTM 33N)
                    bb = sb.bounds
                    if bb.left >= ba.right or bb.right <= ba.left or bb.bottom >= ba.top or bb.top <= ba.bottom:
                        continue
                    mb = np.full(ma.shape, 255, np.uint8)
                    reproject(sb.read(1), mb, src_transform=sb.transform, src_crs=sb.crs, dst_transform=ta,
                              dst_crs=ca, resampling=Resampling.nearest, src_nodata=255, dst_nodata=255)
                valid = (ma != 255) & (mb != 255)
                if valid.sum() < 10000:
                    continue
                r = dict(a=os.path.basename(fa), b=os.path.basename(fb), **metrics(mb, ma, classes, valid))
                r["fresh_area_ratio"] = round(r["fresh_b"] / r["fresh_a"], 3) if r["fresh_a"] else None
                rows.append(r)
                print(f"{r['a'][:55]:55s} vs {r['b'][:45]:45s} overlap {r['px']:>9} same {r['same_class']} "
                      f"fresh IoU {r['fresh_iou']} burn IoU {r['burn_iou']} fresh area new/ref {r['fresh_area_ratio']}")
    write_rows(rows, os.path.join(a.out, "compare.csv"))
    if rows:
        fa_, fb_ = sum(r["fresh_a"] for r in rows), sum(r["fresh_b"] for r in rows)
        print(f"\nCOMPARE: {len(rows)} overlapping pairs; pooled fresh px ref {fa_} new {fb_} "
              f"(new/ref {fb_ / max(fa_, 1):.3f})")
    else:
        print("COMPARE: no overlapping maps (check CRS and folders)")


# ---- ground L1B products -> chip folders; new model on DN, validated model on reflectance -------------------------
def ground_to_chips(src, out):
    """Each ground L1B product (IMG_DATA/<name>.B0k.tif) as a chip folder <out>/<name>/chip-0_band-k.tif (DN as
    stored; half-resolution bands repeated 2 x 2 onto the full grid) plus calibration.json from its XML (radiance =
    GAIN (DN - 1) + OFFSET, sun elevation of the XML) so that the validated model gets correct reflectance."""
    sys.path.insert(0, os.getcwd())
    try:
        import l1b_l1c_test as T
    except ImportError:
        raise SystemExit("run from the project folder (needs l1b_l1c_test.py for the ground XML)")
    done = []
    for b7 in sorted(glob.glob(os.path.join(src, "**", "*.B07.tif"), recursive=True)):
        stem = os.path.basename(b7)[:-8]
        d = os.path.dirname(b7)
        xml = [x for dd in (d, os.path.dirname(d)) for x in glob.glob(os.path.join(dd, stem + "*.xml"))]
        if not xml:
            print(f"  {stem}: no XML, skipped"); continue
        md = T.metadata(xml[0])
        if not all(b in md["gain"] for b in range(1, 8)):
            print(f"  {stem}: no GAIN for bands 1-7 in {os.path.basename(xml[0])}, skipped"); continue
        dst = os.path.join(out, stem); os.makedirs(dst, exist_ok=True)
        with rasterio.open(b7) as s:
            H, W = s.height, s.width
        for k in range(0, 8):
            f = os.path.join(d, f"{stem}.B0{k}.tif")
            if not os.path.exists(f):
                continue
            with rasterio.open(f) as s:
                v = s.read(1)
            if v.shape != (H, W):
                fy, fx = round(H / v.shape[0]), round(W / v.shape[1])
                v = np.repeat(np.repeat(v, fy, 0), fx, 1)
                pad = np.zeros((max(H, v.shape[0]), max(W, v.shape[1])), v.dtype); pad[:v.shape[0], :v.shape[1]] = v
                v = pad[:H, :W]
            with rasterio.open(os.path.join(dst, f"chip-0_band-{k}.tif"), "w", driver="GTiff", height=H, width=W,
                               count=1, dtype="uint16", compress="deflate") as t:
                t.write(v.astype(np.uint16), 1)
        cal = dict(gain=[float(md["gain"][b]) for b in range(1, 8)],
                   offset=[float(md["offset"].get(b, 0.0)) for b in range(1, 8)], dn_offset=1.0, provisional=False)
        if md.get("esun"):
            cal["esun"] = [float(md["esun"].get(b, e)) for b, e in zip(range(1, 8), [2081, 1815, 1555, 1424, 1286, 1181, 1027])]
        if md.get("sun_elevation"):
            cal["sun_elevation"] = float(md["sun_elevation"])
        json.dump(cal, open(os.path.join(dst, "calibration.json"), "w"), indent=1)
        print(f"  {stem}: {H} x {W}, sun elevation {cal.get('sun_elevation')}, gain {np.round(cal['gain'], 4).tolist()}")
        done.append(dst)
    return done


def ground(a):
    os.makedirs(a.out, exist_ok=True)
    chips = os.path.join(a.out, "chips")
    if not ground_to_chips(a.ground, chips):
        raise SystemExit(f"no ground L1B products (*.B07.tif) under {a.ground}")
    classes = json.load(open(os.path.join(os.path.dirname(APP), "model_input.json")))["classes"]
    print("-- new model (scale-invariant) on the stored DN")
    new, _ = run_app(chips, os.path.join(a.out, "new"), ["chips"], a.device, register=False)
    print("-- validated model (paper) on TOA reflectance from the product's own calibration")
    def old_settings(st):
        st.pop("norm", None)                                  # the old model: (clip(reflectance) - mean) / std
    ref, _ = run_app(chips, os.path.join(a.out, "validated"), ["chips"], a.device, model=a.ref_model,
                     settings_edit=old_settings, register=False)
    rows = []
    for iid, fn in sorted(new.items()):
        if iid not in ref:
            continue
        with rasterio.open(fn) as s1, rasterio.open(ref[iid]) as s2:
            m1, m2 = s1.read(1), s2.read(1)
        valid = (m1 != 255) & (m2 != 255)
        r = dict(image=iid, **metrics(m2, m1, classes, valid)); rows.append(r)
        print(f"{iid[:60]:60s} same {r['same_class']} fresh IoU {r['fresh_iou']} burn IoU {r['burn_iou']} "
              f"fresh px validated {r['fresh_a']} new {r['fresh_b']} water IoU {r['water_agree']} cloud IoU {r['cloud_agree']}")
    write_rows(rows, os.path.join(a.out, "new_vs_validated.csv"))
    fa_, fb_ = sum(r["fresh_a"] for r in rows), sum(r["fresh_b"] for r in rows)
    print(f"\nGROUND: {len(rows)} products; pooled fresh px validated {fa_} new {fb_} (new/validated {fb_ / max(fa_, 1):.3f})")


# ---- on-board chip vs its ground frame: same pixels found by correlation (orientation + shift) --------------------
def op(x, k):
    if k >= 4:
        x = x[..., ::-1]
    return np.rot90(x, k % 4, axes=(-2, -1))


def match(a):
    import cv2
    os.makedirs(a.out, exist_ok=True)
    classes = json.load(open(os.path.join(os.path.dirname(APP), "model_input.json")))["classes"]
    def nir(folder, cid):
        with rasterio.open(os.path.join(folder, f"{cid}_band-7.tif")) as s:
            return s.read(1).astype(np.float32)
    chip_nir = {}
    for f in glob.glob(os.path.join(a.loom, "**", "chip-*_band-7.tif"), recursive=True):
        prod = os.path.basename(os.path.dirname(f)); cid = os.path.basename(f).split("_band")[0]
        chip_nir[(prod, cid)] = os.path.dirname(f)
    rows = []
    for gdir in sorted(glob.glob(os.path.join(a.ground, "chips", "*"))):
        gprod = os.path.basename(gdir); sat, day = gprod[:5], gprod[17:25]
        gmap = glob.glob(os.path.join(a.ground, "new", "maps", f"*{gprod}*_classes.tif")) or \
               glob.glob(os.path.join(a.ground, "new", "maps", "*_classes.tif"))
        gmap = [m for m in gmap if gprod in m] or gmap[:1]
        if not gmap:
            continue
        G = nir(gdir, "chip-0"); Gs = cv2.resize(G, (G.shape[1] // 8, G.shape[0] // 8), interpolation=cv2.INTER_AREA)
        with rasterio.open(gmap[0]) as s:
            GM = s.read(1)
        for (prod, cid), cdir in sorted(chip_nir.items()):
            if not (prod.startswith(sat) and day in prod):
                continue
            cmap = glob.glob(os.path.join(a.chips_maps, f"*{prod[:40]}*{cid}_classes.tif")) or \
                   glob.glob(os.path.join(a.chips_maps, f"*{cid}_classes.tif"))
            if not cmap:
                print(f"  no map for {prod} {cid}"); continue
            C = nir(cdir, cid)
            best = (-2, None, None, None)
            for frac in (0.75, 0.5, 0.35):
                for k in range(8):
                    t = op(C, k); t = cv2.resize(np.ascontiguousarray(t), (t.shape[1] // 8, t.shape[0] // 8), interpolation=cv2.INTER_AREA)
                    mr, mc = int(t.shape[0] * (1 - frac) / 2), int(t.shape[1] * (1 - frac) / 2)
                    tc = t[mr:t.shape[0] - mr, mc:t.shape[1] - mc]
                    if tc.shape[0] >= Gs.shape[0] or tc.shape[1] >= Gs.shape[1] or tc.std() == 0:
                        continue
                    r = cv2.matchTemplate(Gs, np.ascontiguousarray(tc), cv2.TM_CCOEFF_NORMED)
                    _, p, _, loc = cv2.minMaxLoc(r)
                    if p > best[0]:
                        best = (p, k, (loc[1] - mr) * 8, (loc[0] - mc) * 8)
                if best[0] > 0.8:
                    break
            p, k, R0, C0 = best
            if k is None or p < 0.6:
                print(f"  {prod} {cid} not found in {gprod} (NCC {p:.2f})"); continue
            Co = np.ascontiguousarray(op(C, k))                # fine: a central 1024 block at full resolution
            h, w = Co.shape; tr, tc_ = h // 2 - 512, w // 2 - 512
            tpl = Co[tr:tr + 1024, tc_:tc_ + 1024]
            S = 48; r0, c0 = R0 + tr - S, C0 + tc_ - S
            if r0 < 0 or c0 < 0 or r0 + 1024 + 2 * S > G.shape[0] or c0 + 1024 + 2 * S > G.shape[1]:
                fine_p, dR, dC = p, 0, 0
            else:
                rr = cv2.matchTemplate(G[r0:r0 + 1024 + 2 * S, c0:c0 + 1024 + 2 * S], tpl, cv2.TM_CCOEFF_NORMED)
                _, fine_p, _, l2 = cv2.minMaxLoc(rr); dR, dC = l2[1] - S, l2[0] - S
            R0, C0 = R0 + dR, C0 + dC
            with rasterio.open(cmap[0]) as s:
                CM = np.ascontiguousarray(op(s.read(1), k))
            gr0, gc0 = max(R0, 0), max(C0, 0)                   # overlap in ground pixels
            gr1, gc1 = min(R0 + h, GM.shape[0]), min(C0 + w, GM.shape[1])
            if gr1 <= gr0 or gc1 <= gc0:
                continue
            g = GM[gr0:gr1, gc0:gc1]; c = CM[gr0 - R0:gr1 - R0, gc0 - C0:gc1 - C0]
            valid = (g != 255) & (c != 255)
            r = dict(chip=f"{prod[:32]}_{cid}", ground=gprod[:38], orientation=k, coarse_ncc=round(p, 3),
                     fine_ncc=round(float(fine_p), 3), **metrics(g, c, classes, valid))
            rows.append(r)
            print(f"{r['chip']} vs {r['ground']}: NCC {r['coarse_ncc']}/{r['fine_ncc']}, overlap {r['px']} px, same {r['same_class']}, "
                  f"fresh IoU {r['fresh_iou']}, burn IoU {r['burn_iou']}, fresh px ground {r['fresh_a']} chip {r['fresh_b']}, "
                  f"water IoU {r['water_agree']}, cloud IoU {r['cloud_agree']}")
    write_rows(rows, os.path.join(a.out, "chip_vs_ground.csv"))
    if not rows:
        print("MATCH: no chip found in a ground frame of the same satellite and day")


# ---- how the land mask behaves on each image ------------------------------------------------------------------
def eta(a):
    sys.path.insert(0, os.path.dirname(APP)); import burnscar_app as A
    st = json.load(open(os.path.join(os.path.dirname(APP), "model_input.json")))
    for f in sorted(glob.glob(os.path.join(a.chips, "**", "chip-*_band-7.tif"), recursive=True)):
        with rasterio.open(f) as s:
            v = s.read(1)[::8, ::8].astype(np.float32)
        v = v[v > 0]
        keep, e = A._otsu_land_mask(v, st.get("otsu_eta_thresh", 0.75))
        print(f"{os.path.basename(os.path.dirname(f))[:40]:40s} {os.path.basename(f)[:9]:9s} eta {e:.3f} "
              f"mask {'ON' if keep.mean() < 1 else 'off'}  land kept {keep.mean():.2f}")


def write_rows(rows, path):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("written", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--img-dir", required=True); r.add_argument("--out", required=True)
    r.add_argument("--layouts", default="chips,product"); r.add_argument("--device", type=int, default=0)
    s = sp.add_parser("stretch"); s.add_argument("--chips", required=True); s.add_argument("--out", required=True)
    s.add_argument("--device", type=int, default=0); s.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("compare"); c.add_argument("--a", required=True, help="new maps")
    c.add_argument("--b", required=True, help="reference maps"); c.add_argument("--out", required=True)
    g = sp.add_parser("ground"); g.add_argument("--ground", required=True); g.add_argument("--out", required=True)
    g.add_argument("--ref-model", default="argos_sdk/models/burnscar_pynas_r2f4.xml"); g.add_argument("--device", type=int, default=0)
    m = sp.add_parser("match"); m.add_argument("--loom", required=True); m.add_argument("--chips-maps", required=True)
    m.add_argument("--ground", required=True, help="the --out of the ground step"); m.add_argument("--out", required=True)
    e = sp.add_parser("eta"); e.add_argument("--chips", required=True)
    a = p.parse_args()
    if a.cmd == "ground":
        ground(a)
    elif a.cmd == "match":
        match(a)
    elif a.cmd == "eta":
        eta(a)
    elif a.cmd == "run":
        run_app(a.img_dir, a.out, a.layouts.split(","), a.device)
    elif a.cmd == "stretch":
        stretch(a)
    else:
        compare(a)
