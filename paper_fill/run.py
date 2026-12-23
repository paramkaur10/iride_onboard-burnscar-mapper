#!/usr/bin/env python3
"""Everything still to be computed for the RSE paper, from the repository's data and results.

Put this folder (paper_fill/) in the repository root, next to paper_prep2.py, l1b_l1c_test.py and serco_compare.py,
and run from the root:

    python paper_fill/run.py --stages inspect,scenes,fireref          # 5 min: inputs, scene roles, the three fires
    python paper_fill/run.py --stages heldout,stats                   # GPU      } two windows at the same time
    python paper_fill/run.py --stages maps,effis,l1b,flatsat          # CPU      }
    python paper_fill/run.py --stages s2,viirs,screen,fireref,s408diff  # internet (Sentinel-2 from AWS; FIRMS key)
    python paper_fill/run.py --stages figures,tables --draft ~/rse    # writes tables/, figures/, numbers.tex

Without --stages every stage runs in that order, except the interpreted sample (sample, reference), which runs only
when named; a stage whose inputs are missing says so and is skipped. Every stage
keeps what it has finished and carries on where it stopped (--force redoes). Results: results/paper_fill/.
The README.md next to this file says what fills what in the paper.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

ORDER = ["inspect", "heldout", "stats", "scenes", "maps", "effis", "sample", "l1b", "flatsat", "s2", "viirs", "screen", "reference",
         "fireref", "s408diff", "geoloc", "upsample", "nullrate", "nullrate_dark", "e6sheet", "figures", "tables"]   # maps and the analysts' tiles before l1b: the critical path


def stages():
    import heldout, stats, l1b, flatsat, effis, sample, s2, reference, fireref, s408diff, figures, texout, extra  # noqa: E401
    S = {"inspect": inspect}
    for m in (heldout, stats, l1b, flatsat, effis, sample, s2, reference, fireref, s408diff, figures, texout, extra):
        S.update(m.STAGES)
    return S


def inspect(ctx):
    """What the other stages will find, without computing anything."""
    import pandas as pd
    a, R = ctx.a, ctx.root
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        lines.append(s)
        print(s, flush=True)
    say(f"repository {R}")
    for what, p in [("scene table", a.scenes), ("pool", a.pool), ("EFFIS 2026", a.effis), ("L1B/L1C zips", a.l1b_folder),
                    ("maps of the L1B test", a.l1b_maps), ("stress test", a.stress), ("flatsat run", a.flatsat),
                    ("S4-08 products", a.product), ("PyNAS output", a.pynas_out), ("CORINE raster", a.clc),
                    ("analysts' outlines", a.analysts)]:
        if p:
            q = ctx.p(p)
            say(f"  {what:22s} {'ok     ' if q.exists() else 'MISSING'} {q}")
    s = ctx.p(a.scenes)
    if s.exists():
        d = pd.read_csv(s)
        say(f"\nscenes.csv: {len(d)} rows, columns {list(d.columns)}")
        for c in ("source", "split"):
            if c in d:
                say(f"  {c}: {d[c].value_counts().to_dict()}")
        say(d.head(3).to_string())
    pool = ctx.p(a.pool)
    for n in ("train", "heo_search", "heo_val", "phisat2_val", "heo_test", "phisat2_test", "s2_test"):
        f = pool / f"{n}_windows.csv"
        if f.exists():
            w = pd.read_csv(f, nrows=200000)
            say(f"  pool {n:13s} {len(w):6d} windows; columns {list(w.columns)[:10]}; "
                f"{w['scene'].nunique() if 'scene' in w else '?'} scenes")
    e = ctx.p(a.effis)
    if e.exists():
        try:
            g = C.load_effis(e, a.year)
            say(f"\nEFFIS: {len(g)} fires in {a.year}; columns {list(g.columns)}")
            say(g.drop(columns="geometry").head(3).to_string())
        except Exception as ex:
            say(f"EFFIS could not be read: {ex}")
    (ctx.out / "inspect.txt").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(s for s in ORDER if s not in ("sample", "reference")),
                    help="default: every stage but the interpreted sample (sample, reference)")
    ap.add_argument("--root", default=".", help="the repository")
    ap.add_argument("--out", default="results/paper_fill")
    ap.add_argument("--draft", help="folder of the LaTeX draft: tables/, figures/ and numbers.tex are written there "
                                    "(default <out>/draft)")
    ap.add_argument("--force", action="store_true", help="redo what is already done")
    ap.add_argument("--quick", action="store_true", help="a short trial: few windows, scenes and tiles")
    g = ap.add_argument_group("inputs (defaults: the repository layout)")
    g.add_argument("--config", default="configs/burnscar.ini")
    g.add_argument("--pynas-out", default="models/pynas")
    g.add_argument("--pool", default="data/pool_v2")
    g.add_argument("--scenes", default="data/tables/scenes.csv")
    g.add_argument("--effis", default="data/effis/effis_IT_2026-03-01_2026-10-05.json")
    g.add_argument("--l1b-folder", default="data/new_test_serco", help="the L1B and L1C zips")
    g.add_argument("--l1b-maps", default="results/paper_prep", help="maps and summary.csv of the L1B test")
    g.add_argument("--stress", default="results/paper_prep2/l1b_flown/stress.csv")
    g.add_argument("--flatsat", default="results/flatsat_20261123")
    g.add_argument("--product", default="data/s408_v0/08-03_HAWK", help="the S4-08 products (V0 from ASI, 4 Dec)")
    g.add_argument("--clc", help="CORINE Land Cover 2018 raster (U2018_CLC2018_V2020_20u1.tif), for land cover")
    g.add_argument("--borders", help="a country boundary file for the map (default: Natural Earth, downloaded)")
    g.add_argument("--regions", help="a region boundary file (default: Natural Earth admin-1, downloaded)")
    g.add_argument("--analysts", default="results/paper_fill/analysts",
                   help="folder with the outlines A.gpkg, B.gpkg and C.gpkg")
    g.add_argument("--fire-reference", default="data/s408_v0/08-03_Reference_S2_SuperResolution",
                   help="the S4-08 provider's reference areas of the three fires (folder)")
    g.add_argument("--model", help="the IR (.xml); default the delivered burnscar_pynas_r2f4.xml")
    g.add_argument("--settings", help="model_input.json; default the one of the L1C delivery")
    p = ap.add_argument_group("choices of the analysis")
    p.add_argument("--gpu", type=int)
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--use", default="test,val,search,l1btest",
                   help="scenes that may enter Tables 4-5: roles among train, search, val, test, unused, l1btest "
                        "(the acquisitions of the L1B test that scenes.csv does not list); default: every scene not "
                        "used for training, except 'unused' (the scenes scenes.csv excludes for image defects)")
    p.add_argument("--max-delay", type=int, default=60, help="days from the fire to the HEO image, at most")
    p.add_argument("--detect-ha", type=float, default=3.0, help="Table 5: detected with at least this much burn inside")
    p.add_argument("--ratio-buffer", type=float, default=200.0, help="Table 5: burn within this many m of the perimeter")
    p.add_argument("--min-seen", type=float, default=0.5, help="Table 5: share of the perimeter observed (no cloud)")
    p.add_argument("--mmu", type=float, default=3.0, help="minimum mapping unit, ha")
    p.add_argument("--near", type=float, default=1000.0, help="m around the EFFIS perimeters: stratum 'near'")
    p.add_argument("--tile", type=float, default=1000.0, help="side of the reference tiles, m")
    p.add_argument("--per-stratum", type=int, default=30, help="tiles drawn per stratum")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dnbr", type=float, default=0.1, help="dNBR threshold of burnt (Key and Benson: 0.1)")
    p.add_argument("--worldcover", default="https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                                           "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif",
                   help="ESA WorldCover tiles ({tile} = N39E015 ...), the land cover of the screen stage when --clc "
                        "is not given; '' for none")
    p.add_argument("--firms-key", default="", help="NASA FIRMS MAP_KEY for the viirs stage (or FIRMS_MAP_KEY in the "
                                                   "environment); free at https://firms.modaps.eosdis.nasa.gov/api/map_key/")
    p.add_argument("--viirs-buffer", type=float, default=500.0, help="m: a VIIRS 375 m active fire this close counts")
    p.add_argument("--viirs-days", type=int, default=60,
                   help="days before the HEO image in which an active fire counts for a burn outside EFFIS")
    p.add_argument("--s2-pre-days", type=int, default=30,
                   help="Sentinel-2 pre-fire image at most this many days before the fire (or before HEO date - 30 d)")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap replicates")
    a = ap.parse_args()
    ctx = C.Ctx(a)
    S = stages()
    todo = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in todo if s not in S]
    if bad:
        raise SystemExit(f"unknown stages {bad}; known: {ORDER}")
    done = []
    for s in sorted(todo, key=ORDER.index):
        C.log(f"======== {s}")
        t0 = time.time()
        try:
            S[s](ctx)
            done.append((s, "done", time.time() - t0))
        except Exception as e:
            traceback.print_exc()
            done.append((s, f"FAILED: {e}", time.time() - t0))
            C.log(f"{s} failed; going on with the next stage")
    print("\n" + "\n".join(f"  {s:10s} {r} ({t / 60:.1f} min)" for s, r, t in done), flush=True)


if __name__ == "__main__":
    main()
