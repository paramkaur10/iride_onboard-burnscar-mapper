"""E5: when could the burn map of each HEO acquisition reach the ground? From the orbits (TLEs) and the ground
stations: acquisition -> on-board processing -> first contact with a station after it. Optionally against the time
the L1C/S4-08 products of the same acquisitions were actually delivered.

    pip install sgp4
    python e14_tools/e5_contacts.py --tle heo_tles.txt --stations stations.csv \
        --scenes results/paper_fill_fresh/scenes/scenes.csv --proc-min 12 [--delivered delivered.csv] \
        --out results/e5

  heo_tles.txt   TLEs of the HEO satellites, 3 lines each; the name line must contain the satellite code (IMH03, ...)
                 or give --names IMH03=<name in the file>,IMH08=... . TLEs close to the acquisition dates are best
                 (a TLE weeks away from the date shifts the passes by minutes).
  stations.csv   name,lat,lon,alt_m,min_elev_deg  (X-band and/or S-band/TT&C stations that HEO uses)
  scenes.csv     the acquisitions: a column key (IMH03_20260824T122543) or columns sat,time (UTC)
  --proc-min     minutes from the end of the acquisition until the map is ready on board (flatsat: chips x s/chip)
  delivered.csv  key,delivered (UTC): when the L1C or S4-08 product of the acquisition reached the user
Writes contacts.csv (every pass over every station in the 48 h after each acquisition) and latency.csv (per
acquisition: first pass that can carry the map, its wait, and the delivered product's time if given).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

A_WGS84, F_WGS84 = 6378.137, 1 / 298.257223563


def station_ecef(lat, lon, alt_m):
    la, lo = math.radians(lat), math.radians(lon)
    e2 = F_WGS84 * (2 - F_WGS84)
    n = A_WGS84 / math.sqrt(1 - e2 * math.sin(la) ** 2)
    h = alt_m / 1000.0
    r = np.array([(n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
                  (n * (1 - e2) + h) * math.sin(la)])
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    return r, up


def gmst(jd_ut1):
    t = (jd_ut1 - 2451545.0) / 36525.0
    g = 67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t * t - 6.2e-6 * t ** 3
    return math.radians((g % 86400) / 240.0)


def sat_ecef(sat, times):
    """ECEF (km) of the satellite at pandas UTC times (TEME rotated by GMST; polar motion left out)."""
    from sgp4.api import jday
    out = np.zeros((len(times), 3))
    for i, t in enumerate(times):
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
        e, r, _ = sat.sgp4(jd, fr)
        if e:
            out[i] = np.nan
            continue
        th = gmst(jd + fr)
        c, s = math.cos(th), math.sin(th)
        out[i] = (c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2])
    return out


def passes(sat, st, t0, hours=48, step_s=10):
    times = pd.date_range(t0, t0 + pd.Timedelta(hours=hours), freq=f"{step_s}s")
    p = sat_ecef(sat, times)
    rs, up = station_ecef(st.lat, st.lon, st.alt_m)
    d = p - rs
    el = np.degrees(np.arcsin(np.clip((d @ up) / np.linalg.norm(d, axis=1), -1, 1)))
    vis = el >= st.min_elev_deg
    out, i = [], 0
    while i < len(vis):
        if vis[i]:
            j = i
            while j + 1 < len(vis) and vis[j + 1]:
                j += 1
            out.append(dict(station=st["name"], start=times[i], end=times[j], max_elev_deg=float(el[i:j + 1].max()),
                            minutes=(times[j] - times[i]).total_seconds() / 60))
            i = j + 1
        else:
            i += 1
    return out


def read_tles(path, names):
    from sgp4.api import Satrec
    lines = [ln.rstrip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    sats = {}
    for k in range(len(lines) - 2):
        if lines[k + 1].startswith("1 ") and lines[k + 2].startswith("2 "):
            sats[lines[k].lstrip("0 ").strip()] = Satrec.twoline2rv(lines[k + 1], lines[k + 2])
    pick = {}
    for code in names:
        want = names[code]
        hit = [n for n in sats if want.upper() in n.upper()]
        if hit:
            pick[code] = sats[hit[0]]
    return pick, list(sats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tle", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--scenes", default="results/paper_fill_fresh/scenes/scenes.csv")
    ap.add_argument("--names", default="", help="IMH03=<TLE name>,... when the TLE names do not contain the codes")
    ap.add_argument("--proc-min", type=float, default=12.0)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--delivered")
    ap.add_argument("--out", default="results/e5")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(a.scenes)
    if "key" in S:
        m = S.key.astype(str).str.extract(r"(IM[A-Z]\d{2})_(\d{8}T\d{6})")
        S = pd.DataFrame(dict(key=S.key, sat=m[0], time=pd.to_datetime(m[1], format="%Y%m%dT%H%M%S")))
    else:
        S["time"] = pd.to_datetime(S.time)
        S["key"] = S.sat + "_" + S.time.dt.strftime("%Y%m%dT%H%M%S")
    S = S.dropna().drop_duplicates("key")
    names = {c: c for c in S.sat.unique()}
    for kv in filter(None, a.names.split(",")):
        k, v = kv.split("=", 1)
        names[k.strip()] = v.strip()
    sats, have = read_tles(a.tle, names)
    miss = sorted(set(S.sat) - set(sats))
    if miss:
        print(f"no TLE for {miss} (names in the file: {have[:10]}...): give --names {miss[0]}=<name>")
    ST = pd.read_csv(a.stations)
    D = pd.read_csv(a.delivered, parse_dates=["delivered"]).set_index("key").delivered if a.delivered else None
    allp, lat = [], []
    for r in S[S.sat.isin(list(sats))].itertuples():
        ready = r.time + pd.Timedelta(minutes=a.proc_min)
        P = []
        for _, st in ST.iterrows():
            P += [dict(key=r.key, sat=r.sat, acquired=r.time, **p) for p in passes(sats[r.sat], st, r.time, a.hours)]
        allp += P
        usable = sorted([p for p in P if p["end"] >= ready + pd.Timedelta(seconds=30)], key=lambda p: max(p["start"], ready))
        rec = dict(key=r.key, sat=r.sat, acquired=r.time, map_ready=ready)
        if usable:
            p = usable[0]
            arr = max(p["start"], ready)
            rec.update(first_station=p["station"], first_pass_start=p["start"], map_down=arr,
                       hours_to_ground=(arr - r.time).total_seconds() / 3600, pass_minutes=p["minutes"],
                       passes_in_24h=sum(1 for q in P if q["start"] < r.time + pd.Timedelta(hours=24)))
        if D is not None and r.key in D.index:
            rec.update(product_delivered=D[r.key], product_hours=(D[r.key] - r.time).total_seconds() / 3600)
        lat.append(rec)
        print(f"{r.key}: map on the ground after {rec.get('hours_to_ground', float('nan')):.1f} h "
              f"({rec.get('first_station', 'no pass')})"
              + (f"; product delivered after {rec['product_hours']:.1f} h" if "product_hours" in rec else ""))
    pd.DataFrame(allp).to_csv(out / "contacts.csv", index=False)
    L = pd.DataFrame(lat)
    L.to_csv(out / "latency.csv", index=False)
    if len(L) and "hours_to_ground" in L:
        print(f"\nmap on the ground: median {L.hours_to_ground.median():.1f} h, max {L.hours_to_ground.max():.1f} h "
              f"over {len(L)} acquisitions" + (f"; products delivered: median {L.product_hours.median():.1f} h"
                                               if "product_hours" in L else ""))


if __name__ == "__main__":
    main()
