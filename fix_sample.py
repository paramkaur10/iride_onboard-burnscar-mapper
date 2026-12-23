"""Fix the sample stage for the scenes of the L1B test, whose image is an L1C product zip: the tiles were read with
rasterio straight from the zip and failed. The zip is now unpacked once per scene, as the maps stage does.
Run once from the repository root: python fix_sample.py"""
from pathlib import Path

p = Path("paper_fill/sample.py")
s = p.read_text()
if "class SceneTiles" in s:
    raise SystemExit("sample.py already fixed")

old_export = s[s.index("def export_tile(r, img, scale, dst, margin_m=100.0):"):s.index("def stretch(x):")]
assert "rasterio.open(img)" in old_export, "sample.py is not the expected version: send it to me"
new_export = '''class SceneTiles:
    """A reader window -> (reflectance (7, h, w), window transform, crs), boundless, for the image of one scene. For the
    scenes of the L1B test the L1C product (zip) is unpacked once, as in the maps stage."""

    def __init__(self, ctx, r):
        self.ctx, self.r, self.tmp, self.d = ctx, r, None, None

    def __enter__(self):
        import rasterio
        from rasterio.windows import transform as wtransform
        r = self.r
        if getattr(r, "source", "heo") == "l1b_test":
            import l1b_l1c_test as T
            self.tmp = tempfile.TemporaryDirectory(dir=self.ctx.out)
            bc, xc = T.unpack(r.img_path, Path(self.tmp.name, "1C"))
            q = np.float32(T.metadata(xc).get("quantification", 4094.0))
            dn, Tr, crs = T.l1c_stack(bc)

            def read(win):
                c0, r0, w, h = int(win.col_off), int(win.row_off), int(win.width), int(win.height)
                x = np.zeros((dn.shape[0], h, w), dn.dtype)
                R0, R1, C0, C1 = max(r0, 0), min(r0 + h, dn.shape[1]), max(c0, 0), min(c0 + w, dn.shape[2])
                if R1 > R0 and C1 > C0:
                    x[:, R0 - r0:R1 - r0, C0 - c0:C1 - c0] = dn[:, R0:R1, C0:C1]
                return x.astype(np.float32) / q, wtransform(win, Tr), crs
            return read
        self.d = rasterio.open(r.img_path)
        idx = band_indexes(self.d.descriptions, self.d.count)

        def read(win):
            x = self.d.read(idx, window=win, boundless=True, fill_value=0)
            return x.astype(np.float32) / float(r.scale), self.d.window_transform(win), self.d.crs
        return read

    def __exit__(self, *exc):
        if self.d is not None:
            self.d.close()
        if self.tmp is not None:
            self.tmp.cleanup()
        return False


def export_tile(r, read, dst, margin_m=100.0):
    import rasterio
    from rasterio.windows import Window
    mp = int(round(margin_m / r.px))
    win = Window(r.c0 - mp, r.r0 - mp, r.n + 2 * mp, r.n + 2 * mp)
    refl, Tw, crs = read(win)
    arr = np.clip(np.round(refl * 10000), 0, 65535).astype(np.uint16)
    prof = dict(driver="GTiff", count=7, height=arr.shape[1], width=arr.shape[2], dtype="uint16", crs=crs,
                transform=Tw, nodata=0, compress="deflate")
    with rasterio.open(dst / f"{r.tile_id}.tif", "w", **prof) as d:
        d.write(arr)
        for k, name in enumerate(DESC, 1):
            d.set_band_description(k, name)
    quicklook(refl, dst / f"{r.tile_id}.png", (mp, mp, r.n), r.tile_id)


'''
s = s.replace(old_export, new_export)

old_loop = '''    for r in D.itertuples():
        if not (tiles / f"{r.tile_id}.tif").exists():
            export_tile(r, imgs.loc[r.key, "img_path"], imgs.loc[r.key, "scale"], tiles)
'''
assert old_loop in s, "sample.py is not the expected version: send it to me"
new_loop = '''    todo = [r for r in D.itertuples() if not (tiles / f"{r.tile_id}.tif").exists()]
    for key in dict.fromkeys(r.key for r in todo):
        with SceneTiles(ctx, imgs.loc[key]) as read:
            for r in todo:
                if r.key == key:
                    export_tile(r, read, tiles)
        log(f"tiles of {key} written")
'''
s = s.replace(old_loop, new_loop)
p.write_text(s)
print("sample.py fixed")
