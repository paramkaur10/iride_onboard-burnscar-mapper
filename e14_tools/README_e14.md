# E1–E6 for the JAG revision

Run from the repository root (`~/projects/iride_onboard-burnscar-mapper`), CPU only, in the paper_fill environment.

```bash
cd ~/projects/iride_onboard-burnscar-mapper
unzip -o ~/e14_tools.zip -d e14_tools
tmux new -s e14
source .venv/bin/activate
bash e14_tools/run_e14.sh
# detach: Ctrl-b d     come back: tmux attach -t e14
```

The run needs no input from you. When it ends, send back `~/e14_results.zip`. The log is `results/run_e14.log`.

| Step | What | Time (CPU) | Output |
|---|---|---|---|
| 0 | `patch_extra.py`: copies `extra.py` into `paper_fill/` and registers its 4 stages. It also makes the `l1b` stage score its round trips with fresh burn. | seconds | — |
| 1 | **E2 geoloc**: burn IoU when a map is moved by 0–50 m in 8 directions, from L1C and from L1B, plus the shift that best aligns the L1B map | ~15 min | `geoloc/`, `fig_geoloc.pdf`, `\nGeo…` |
| 1 | **E4 upsample**: flatsat vs ground. Checks that the IR here reproduces the ground run, then computes the final ×2 upsampling 4 ways, at FP16 and at the CPU default precision, plus the top-2 logit margin where flatsat ≠ ground | 30–60 min | `upsample/`, `\nUps…` |
| 1 | **E6 e6sheet**: one page per burn outside EFFIS and per missed fire (≥ 5 ha) | minutes | `e6/sheet_*.pdf`, `e6/items.csv` |
| 1 | **E3 nullrate**: 10 copies of each burn outside EFFIS, placed on unburnt and observed ground of the same land cover and screened by the same Sentinel-2 rule. Needs the network (STAC + WorldCover). | ~1 h | `nullrate/`, `\nNull…` |
| 2 | **E1** `e1_fresh_l1b.py`: the L1B test again with burn = fresh, plus the RPC-only geolocation error of each L1B | several hours | `results/l1b_fresh/` (`summary.csv`, `stress.csv`, `placement_rpc.csv`) |
| 3 | `l1b`, `figures` and `tables` stages on the E1 results → Table 7 and Table A.1 with fresh burn | ~1 h | `~/jag_e14/` |
| 4 | zip | seconds | `~/e14_results.zip` |

If a step fails, the error is logged and the next step runs. If a stage is stopped or rerun, it picks up where it left off. E3 keeps the copies it has already screened.

**E6 needs you, about 20 minutes.** Open `e6/sheet_outside.pdf` and `e6/sheet_missed.pdf`. In `e6/items.csv`, write one word per row in `your_verdict`: *burn*, *harvest*, *other* or *can't tell*.

**E5** (`e5_contacts.py`, run later, by hand) needs the HEO TLEs and the ground stations (name, lat, lon, alt_m, min_elev_deg). See the header of the script. `pip install sgp4` first.

Internal: keep these tools and their outputs out of the public repository.
