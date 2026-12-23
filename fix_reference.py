"""One independent analyst instead of three, and old scars kept apart from this season's burns.

- reference stage: with A.gpkg alone, A's outlines are the reference. A second person (B.gpkg) may outline a check
  subset (sample/analysts/check_tiles.txt): the stage then reports how far A and B agree, and A stays the reference.
  With B on most of the tiles, the stage works as before (A and B, C where they disagree).
- a new class "old" for scars of an earlier year: left out of the comparison when the product maps fresh burns only
  (PAPER_FILL_BURN=1), counted as burnt otherwise.
- new instructions (ANALYSTS.md) and the list of check tiles, written into the analysts' folder.

Run once from the repository root:  python fix_reference.py [--out results/paper_fill_fresh]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/paper_fill_fresh")
ap.add_argument("--check", type=int, default=5, help="check tiles per stratum for the second person")
a = ap.parse_args()

# ---- reference.py -----------------------------------------------------------------------------------------------
p = Path("paper_fill/reference.py")
s = p.read_text()
if "single = " in s:
    print("reference.py already fixed")
else:
    def swap(old, new):
        global s
        assert old in s, f"reference.py is not the expected version (missing: {old[:60]!r}): send it to me"
        s = s.replace(old, new)

    swap('''    if s in ("3", "checked", "done", "tile", "controllato"):
        return 3
    return None''', '''    if s in ("3", "checked", "done", "tile", "controllato"):
        return 3
    if s in ("4", "old", "old burn", "old scar", "vecchio", "vecchia"):
        return 4
    return None''')
    swap('''    for code in (1, 0, 2):''', '''    for code in (1, 4, 0, 2):''')
    swap('''    if A is None or B is None:
        log(f"the outlines of analysts A and B are not in {an} yet (A.gpkg, B.gpkg)")
        return''', '''    if A is None:
        log(f"the outlines of analyst A are not in {an} yet (A.gpkg)")
        return
    single = B is None or B.tile_id.nunique() < 0.5 * A.tile_id.nunique()
    if single:
        log("one analyst: A's outlines are the reference" + ("" if B is None else
            f"; B outlined {B.tile_id.nunique()} tiles as a check of agreement"))
    old_px = 0''')
    swap('''        la, lb = labels_on(A, tid, shape, T, crs), labels_on(B, tid, shape, T, crs)
        if la is None or lb is None:
            missing.append(tid)
            continue
        lc = labels_on(Cc, tid, shape, T, crs) if Cc is not None else None
        ref, dis = combine(la, lb, lc)
        both = (la < 2) & (lb < 2)
        agree.append(dict(tile_id=tid, kind=kind, pixels=int(both.sum()), same=int((both & (la == lb)).sum()),
                          a_burnt=int((la == 1).sum()), b_burnt=int((lb == 1).sum()),
                          both_burnt=int(((la == 1) & (lb == 1)).sum()), disagree=int(dis.sum())))
        if ref is None:
            need_c.append((tid, dis, T, crs))
            continue''', '''        la = labels_on(A, tid, shape, T, crs)
        lb = labels_on(B, tid, shape, T, crs) if B is not None else None
        if la is None or (lb is None and not single):
            missing.append(tid)
            continue
        if single:
            ref, dis = la.copy(), np.zeros(shape, bool)
        else:
            lc = labels_on(Cc, tid, shape, T, crs) if Cc is not None else None
            ref, dis = combine(la, lb, lc)
        if lb is not None:
            both = (la < 2) & (lb < 2)
            agree.append(dict(tile_id=tid, kind=kind, pixels=int(both.sum()), same=int((both & (la == lb)).sum()),
                              a_burnt=int((la == 1).sum()), b_burnt=int((lb == 1).sum()),
                              both_burnt=int(((la == 1) & (lb == 1)).sum()), disagree=int((la != lb).sum())))
        if ref is None:
            need_c.append((tid, dis, T, crs))
            continue
        old_px += int((ref == 4).sum())
        ref = np.where(ref == 4, 1 if tuple(BURN) == (1, 2) else 2, ref).astype(np.uint8)''')
    swap('''    if missing:
        log(f"{len(missing)} tiles or fire areas not done by A or B''', '''    if old_px:
        log(f"old scars outlined: {old_px} pixels, " + ("counted as burnt" if tuple(BURN) == (1, 2)
                                                         else "left out of the comparison (fresh-burn product)"))
        put_numbers(ctx, "Ref", {"OldPx": old_px})
    if missing:
        log(f"{len(missing)} tiles or fire areas not done by A or B''')
    swap('''        log(f"A and B: {same:.2%} of the pixels both mapped alike; Dice of their burnt areas {dice:.3f}")
        put_numbers(ctx, "Ref", {"AgreePct": f"{100 * same:.1f}", "AgreeDice": f"{dice:.2f}"})''',
         '''        log(f"A and B on {len(Ag)} tiles: {same:.2%} of the pixels both mapped alike; Dice of their burnt areas "
            f"{dice:.3f}")
        put_numbers(ctx, "Ref", {"AgreePct": f"{100 * same:.1f}", "AgreeDice": f"{dice:.2f}", "AgreeTiles": len(Ag)})''')
    p.write_text(s)
    print("reference.py fixed")

# ---- instructions ---------------------------------------------------------------------------------------------------
MD = """# Outlining burnt areas on HEO satellite tiles

Thank you for doing this. You will mark where the land has burnt on about 100 square tiles of 1 km, and in three larger
fire areas, from post-fire images of the Italian HEO satellites (pixel about 3 m). It takes roughly a day; most tiles
have no burn at all and take a minute.

## What you get
- tiles/<tile_id>.png   quick looks of each tile: false colour (NIR, red, green: vegetation red, burns dark brown or
                        black) and true colour; the square to judge is outlined in yellow.
- tiles/<tile_id>.tif   the same image with its seven bands, 100 m around the square, to open in QGIS.
- tiles.gpkg            the squares, with tile_id and the date of the image.
- fires/                three larger fire areas (fire_<name>.tif and .png), to be outlined in full.

Work on your own. Do not look at EFFIS, Copernicus EMS, news, other burnt-area maps or anyone else's outlines: the
point is an independent judgement from the image alone.

## For every tile, inside the yellow square only
1. **burnt**: every area burnt by a fire of this season: black or dark char, ash, scorched or dead canopy, often with
   sharp edges, however small.
2. **old**: a scar from an earlier year (regrowing, faded, brownish, no fresh char). If unsure between burnt and old,
   choose burnt and set confidence to unsure.
3. **unmapped**: what you cannot judge (cloud, cloud shadow, haze, no data, too dark).
4. Everything else counts as unburnt: you do not need to draw it. Unburnt islands inside a scar can be outlined as
   **unburnt**.
5. When a tile is done, copy its square from tiles.gpkg into your layer with class **checked**, even if you drew
   nothing in it. A tile without a checked square counts as not done.

The three fire areas: the same, over the whole image (tile_id fire_<name>).

## What to send back
One GeoPackage, A.gpkg, with one polygon layer and these fields:
- tile_id   the name of the tile as in tiles.gpkg, or fire_<name>
- class     burnt, old, unburnt, unmapped or checked
- confidence (optional) sure, fairly sure or unsure

Draw at the pixel scale and snap to the pixels where you can. Any CRS is fine. Do not rename the tiles.

## In QGIS
Open tiles.gpkg and a tile's .tif (Layer > Add Layer > Raster; in Symbology choose bands 7, 3, 2 for false colour or
3, 2, 1 for true colour). Create the layer once: Layer > Create Layer > New GeoPackage Layer, file A.gpkg, geometry
Polygon, fields tile_id (text) and class (text). Toggle editing, draw, type tile_id and class for each polygon, save.

## Second person (check only)
If you were asked to check: outline only the tiles listed in check_tiles.txt, in the same way, without looking at
A.gpkg, and save them as B.gpkg.
"""
an = Path(a.out) / "sample" / "analysts"
if an.is_dir():
    (an / "ANALYSTS.md").write_text(MD)
    d = pd.read_csv(Path(a.out) / "sample" / "design.csv")
    rng = np.random.default_rng(7)
    pick = []
    for st, g in d.groupby("stratum"):
        pick += list(g.tile_id.values[np.sort(rng.choice(len(g), min(a.check, len(g)), replace=False))])
    (an / "check_tiles.txt").write_text("\n".join(map(str, pick)) + "\n")
    print(f"ANALYSTS.md and check_tiles.txt ({len(pick)} tiles) written in {an}")
else:
    print(f"{an} not found: run the sample stage first, then this again")
sp = Path("paper_fill/sample.py")
t = sp.read_text()
i, j = t.index('ANALYSTS_MD = """') + len('ANALYSTS_MD = """'), None
j = t.index('"""', i)
if t[i:j] != MD:
    sp.write_text(t[:i] + MD + t[j:])
    print("sample.py: instructions updated")
