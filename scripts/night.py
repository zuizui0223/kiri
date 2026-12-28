"""Night-time low cloud (about 01:30 JST) from the 375 m thermal bands of VIIRS (docs/NIGHT_PLAN.md). extract YYYY-MM [days] | metar | observers K N | ..."""
import glob, io, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj
B = {"npp": "noaa-nesdis-snpp-pds", "j01": "noaa-nesdis-n20-pds", "j02": "noaa-nesdis-n21-pds"}
PR = {"GITCO": "VIIRS-IMG-GEO-TC", "SVI04": "VIIRS-I4-SDR", "SVI05": "VIIRS-I5-SDR"}
LV = (500, 550, 600, 650, 700, 750, 800, 850, 900, 925, 950, 1000)
NCH = sj.NCH


def get(u, tries=5, **k):
    import requests
    for n in range(tries):
        try:
            r = requests.get(u, timeout=180, **k)
            if r.status_code == 404: return None
            r.raise_for_status(); return r
        except Exception as e: err = e; time.sleep(3 * (n + 1))  # noqa: BLE001
    raise IOError(str(err)[:100])


def keys(sat, day):
    """{start time: {tag: key}} of the granules between 15:00 and 18:45 UTC."""
    G = {}
    def ls(a): tag, h = a; r = get(f"https://{B[sat]}.s3.amazonaws.com/", params={"list-type": 2, "prefix": f"{PR[tag]}/{day:%Y/%m/%d}/{tag}_{sat}_d{day:%Y%m%d}_t{h}"}); return tag, re.findall(r"<Key>([^<]+)</Key>", r.text)
    with ThreadPoolExecutor(12) as ex:
        for tag, K in ex.map(ls, [(t, h) for t in PR for h in (15, 16, 17, 18)]):
            for k in sorted(K): G.setdefault(re.search(r"_t(\d{7})", k)[1], {})[tag] = k          # a later creation time replaces an earlier one
    return {t: g for t, g in sorted(G.items()) if len(g) == 3 and t < "1845000"}


def centre(sat, k):
    import fsspec, h5py
    for n in range(3):
        try:
            with fsspec.filesystem("http", block_size=2 ** 16, skip_instance_cache=True).open(f"https://{B[sat]}.s3.amazonaws.com/{k}") as fh, h5py.File(fh) as f:
                a = f["Data_Products/VIIRS-IMG-GEO-TC/VIIRS-IMG-GEO-TC_Gran_0"].attrs; return [float(np.ravel(a[c + "_Bounding_Coordinate"])[0]) for c in ("South", "North", "West", "East")]
        except Exception as e: err = e; time.sleep(2)  # noqa: BLE001
    print("OUT head", k[-70:], type(err).__name__, str(err)[:80], flush=True); return None


def granule(sat, g):
    import fsspec, h5py
    u = f"https://{B[sat]}.s3.amazonaws.com/"
    def geo():
        with fsspec.filesystem("http", block_size=2 ** 23, skip_instance_cache=True).open(u + g["GITCO"]) as fh, h5py.File(fh) as f: a = f["All_Data/VIIRS-IMG-GEO-TC_All"]; return a["Latitude"][:], a["Longitude"][:], a["SatelliteZenithAngle"][:]
    def bt(tag, n):
        with h5py.File(io.BytesIO(get(u + g[tag]).content)) as f: a = f[f"All_Data/VIIRS-{n}-SDR_All"]; v = a["BrightnessTemperature"][:]; s = np.ravel(a["BrightnessTemperatureFactors"][:]); return np.where(v >= 65528, np.nan, v * s[0] + s[1]).astype(np.float32) if v.dtype.kind == "u" else np.where(v < 0, np.nan, v).astype(np.float32)
    with ThreadPoolExecutor(3) as ex: a, b, c = ex.submit(geo), ex.submit(bt, "SVI04", "I4"), ex.submit(bt, "SVI05", "I5"); return (*a.result(), b.result(), c.result())


class Grid:
    """Swath pixels to the 500 m land pixels: mean of the pixels in a cell, else of the 3 x 3 cells around."""
    def __init__(s):
        q = np.load("p/px.npz"); i, j = q["i"].astype(int), q["j"].astype(int); s.P = len(i); near = np.zeros((sj.NR, sj.NC), bool)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1): near[np.clip(i + a, 0, sj.NR - 1), np.clip(j + b, 0, sj.NC - 1)] = True
        s.id = np.full(sj.NR * sj.NC, -1, np.int32); f = np.flatnonzero(near); s.id[f] = np.arange(len(f)); s.K = len(f); s.nb = np.stack([s.id[np.clip(i + a, 0, sj.NR - 1) * sj.NC + np.clip(j + b, 0, sj.NC - 1)] for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)

    def add(s, S, la, lo, vz, t4, t5, zmax=55):
        k = (vz < zmax) & (vz >= 0) & np.isfinite(t4) & np.isfinite(t5) & (t5 > 150) & (la < sj.N) & (la > sj.N - sj.NR * sj.D) & (lo > sj.W) & (lo < sj.W + sj.NC * sj.D)
        if not k.any(): return
        c = s.id[((sj.N - la[k]) / sj.D).astype(int) * sj.NC + ((lo[k] - sj.W) / sj.D).astype(int)]; o = c >= 0; c = c[o]
        for n, v in enumerate((None, t4[k][o] - t5[k][o], t5[k][o], vz[k][o])): S[n] += np.bincount(c, v, s.K)

    def out(s, S):
        n = S[0]; c = s.nb[:, 4]; m = n[c]; w = m == 0; X = []; nn = n[s.nb[w]].sum(1)
        for v in S[1:]: x = v[c] / np.maximum(m, 1); x[w] = np.where(nn > 0, v[s.nb[w]].sum(1) / np.maximum(nn, 1), np.nan); X.append(x.astype(np.float32))
        return X


def night(sat, day, gr):
    """Best pass (smallest zenith angle) of one satellite in one night. D = (I4 - I5) / 0.1 K, T = (I5 - 190 K) / 0.5 K, V = zenith angle, K = pass number."""
    G = keys(sat, day)
    if not G: return None
    with ThreadPoolExecutor(16) as ex: C = dict(zip(G, ex.map(lambda t: centre(sat, G[t]["GITCO"]), G)))
    use = {}
    for t, c in C.items():
        if c is None or c[0] > 46 or c[1] < 24 or c[3] - c[2] > 180 or c[3] - c[2] < 0: continue
        if 110 < (c[2] + c[3]) / 2 < 160: use.setdefault(re.search(r"_b(\d+)", G[t]["GITCO"])[1], []).append(t)
    D, T, V, K = np.full(gr.P, -128, np.int8), np.full(gr.P, 255, np.uint8), np.full(gr.P, 255, np.uint8), np.full(gr.P, 255, np.uint8); best = np.full(gr.P, 99, np.float32); tm = []
    for n, (orb, ts) in enumerate(sorted(use.items())):
        S = [np.zeros(gr.K) for _ in range(4)]; done = 0
        with ThreadPoolExecutor(3) as ex:
            for r in ex.map(lambda t: safe(sat, G[t]), ts):
                if r is not None: gr.add(S, *r); done += 1
        d, t5, vz = gr.out(S); k = np.isfinite(d) & (vz < best); best[k] = vz[k]; D[k] = np.clip(np.round(d[k] * 10), -127, 127); T[k] = np.clip(np.round((t5[k] - 190) * 2), 0, 254); V[k] = np.round(vz[k]); K[k] = n; tm.append((n, orb, ts[0], ts[-1], done, len(ts), int(k.sum())))
    return D, T, V, K, tm


def safe(sat, g):
    try: return granule(sat, g)
    except Exception as e: print("OUT FAIL", g["SVI05"][-70:], type(e).__name__, str(e)[:80], flush=True); return None  # noqa: BLE001


def era(ds, day):
    """ERA5 profiles over Japan at 17 UTC (02 JST)."""
    t = np.datetime64(f"{day:%Y-%m-%d}T17:00"); s = dict(latitude=slice(46.25, 23.75), longitude=slice(121.75, 147.25))
    for n in range(4):
        try: return {v: np.asarray(ds[k].sel(time=t).sel(level=list(LV), **s).values if n_ else ds[k].sel(time=t).sel(**s).values, np.float32) for v, k, n_ in (("T", "temperature", 1), ("Z", "geopotential", 1), ("t2", "2m_temperature", 0), ("sk", "skin_temperature", 0), ("w", "total_column_water_vapour", 0))}
        except Exception as e: err = e; time.sleep(4)  # noqa: BLE001
    print("OUT ERAFAIL", day, str(err)[:80], flush=True); return None


def extract(month, days=None):
    gr = Grid(); dd = pd.date_range(month + "-01", periods=pd.Period(month).days_in_month); dd = dd[:int(days)] if days else dd; Path("n").mkdir(exist_ok=True); ds = sj.zarr(); print("OUT land pixels", gr.P, "cells", gr.K, flush=True)
    with ThreadPoolExecutor(4) as ex: E = list(ex.map(lambda d: era(ds, d), dd))
    ok = [e is not None for e in E]; e0 = next((e for e in E if e is not None), None); print("OUT ERA5 nights", sum(ok), "of", len(dd), flush=True)
    if e0: np.savez_compressed(f"n/era_{month}.npz", d=np.array([f"{d:%Y%m%d}" for d in dd]), **{k: np.stack([(np.full_like(e0[k], np.nan) if e is None else e[k]) for e in E]).astype(np.float32 if k == "Z" else np.float16) for k in e0})
    for sat in B:
        O, U, M, t0 = [], [], [], time.time()
        for d in dd:
            r = night(sat, d, gr)
            if r is None: print("OUT", sat, f"{d:%m-%d}", "no files", flush=True); continue
            O.append(r[:4]); U.append(f"{d:%Y%m%d}"); M += [(U[-1], *x) for x in r[4]]; v = (r[2] <= 50); print("OUT", sat, U[-1], "passes", [(x[2], x[4], x[5]) for x in r[4]], "within 50 deg %.2f" % v.mean(), "I4-I5 quantiles", np.round(np.quantile(r[0][v], [.05, .25, .5, .75, .95]) / 10, 1).tolist() if v.any() else "", "%.0f s" % (time.time() - t0), flush=True)
        if not O: continue
        for c, k in enumerate(np.array_split(np.arange(gr.P), NCH)): np.savez_compressed(f"n/n{c}_{sat}_{month}.npz", d=np.array(U), **{n: np.stack([o[i][k] for o in O]) for i, n in enumerate("DTVK")})
        pd.DataFrame(M, columns="day pass orbit first last read listed pixels".split()).to_csv(f"n/pass_{sat}_{month}.csv", index=False)


def metar():
    """Airport reports: 15-19 UTC (night) and 23, 0, 1, 2, 3, 6 UTC (day), May to October 2023-2026."""
    H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); r = get(H[0] + "/geojson/network/JP__ASOS.geojson"); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lat=f["geometry"]["coordinates"][1], lon=f["geometry"]["coordinates"][0], elev=f["properties"].get("elevation", f["properties"].get("elev"))) for f in r.json()["features"]]); S["elev"] = pd.to_numeric(S.elev, errors="coerce"); S = S[S.lat.between(24, 46) & S.lon.between(122, 147)].dropna(); Path("mt").mkdir(exist_ok=True); S.to_csv("mt/meta.csv", index=False); D = []
    for y in range(2023, 2027):
        for m in range(5, 11):
            a0 = pd.Timestamp(y, m, 1) - pd.Timedelta(days=1); e = pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1); p = [("network", "JP__ASOS"), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4", "vsby")], ("year1", a0.year), ("month1", a0.month), ("day1", a0.day), ("year2", e.year), ("month2", e.month), ("day2", e.day), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", "3")]
            for k in range(6):
                try: t = get(H[k % 2] + "/cgi-bin/request/asos.py", tries=1, params=p).text; a = pd.read_csv(io.StringIO(t), comment="#", dtype=str); a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.station.isin(S.station) & a.t.dt.hour.isin([15, 16, 17, 18, 19, 23, 0, 1, 2, 3, 6]) & a.t.dt.minute.isin([0, 30])]; assert len(a) > 500, len(a); D.append(a.drop(columns="valid")); n = a[a.t.dt.hour.isin([16, 17])]; print("OUT", y, m, len(a), "airports", a.station.nunique(), "with reports at 16-17 UTC", n.station.nunique(), flush=True); break
                except Exception as x: print("OUT retry", y, m, str(x)[:80], flush=True); time.sleep(20 * (k + 1))  # noqa: BLE001
            else: raise SystemExit("no data")
            time.sleep(5)
    pd.concat(D).drop_duplicates(["station", "t"]).to_pickle("mt/mt.pkl")


def observers(k, n):
    """Weather observers' low cloud at 21, 00, 03 and 06 JST: 1991-2019 for all stations, from 1973 for stations at 400 m or higher."""
    U = "https://noaa-global-hourly-pds.s3.amazonaws.com"; h = pd.read_csv(io.StringIO(get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv").text), dtype=str); h["e"] = pd.to_numeric(h["ELEV(M)"], errors="coerce"); h = h[h.USAF.str.match(r"47[4-9]\d{3}0?$", na=False) & (h.WBAN == "99999") & h.CTRY.eq("JA")]; hi = {int(u[:5]) for u, e in zip(h.USAF, h.e) if u[5:] == "0" and 400 <= e <= 3000}
    def one(a):
        y, s = a; r = get(f"{U}/{y}/{s}099999.csv")
        if r is None: return None
        d = pd.read_csv(io.StringIO(r.text), dtype=str, low_memory=False, usecols=lambda c: c in ("STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "GF1"))
        if "GF1" not in d: return None
        t = pd.to_datetime(d.DATE); d = d[t.dt.month.isin([4, 5, 6, 7, 8, 9, 10, 11]) & (t.dt.minute == 0) & t.dt.hour.isin([12, 15, 18, 21]) & d.REPORT_TYPE.str.startswith("FM-12", na=False) & d.GF1.notna()].copy(); d["t"] = pd.to_datetime(d.DATE) + pd.Timedelta(hours=9); d = d[d.t.dt.month.between(5, 10)]
        if not len(d): return None
        g = d.GF1.str.split(",", expand=True); d["N"], d["Nh"], d["cl"], d["cm"], d["ch"] = (pd.to_numeric(g[i], errors="coerce") for i in (0, 3, 5, 9, 11)); return d.drop_duplicates("t")[["STATION", "LATITUDE", "LONGITUDE", "ELEVATION", "t", "N", "Nh", "cl", "cm", "ch"]]
    L = [(y, s) for s in range(47401, 47992) for y in range(1973 if s in hi else 1991, 2020)][int(k)::int(n)]
    with ThreadPoolExecutor(12) as ex: D = [x for x in ex.map(one, L) if x is not None]
    d = pd.concat(D, ignore_index=True); Path("on").mkdir(exist_ok=True); d.to_pickle(f"on/on_{k}.pkl"); print("OUT", k, "files", len(D), "reports", len(d), "by hour", d.t.dt.hour.value_counts().to_dict(), "stations", d.STATION.nunique())


if __name__ == "__main__": dict(extract=extract, metar=metar, observers=observers)[sys.argv[1]](*sys.argv[2:])
