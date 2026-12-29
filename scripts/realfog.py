"""Real fog (visibility below 1 km = slope inside cloud) on mountains: many stations of East Asia with Himawari (docs/REALFOG_PLAN.md). inventory | ..."""
import io, sys, glob, time, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
U = "https://noaa-global-hourly-pds.s3.amazonaws.com"


def isd(a):
    import requests
    y, s = a
    for k in range(4):
        try:
            r = requests.get(f"{U}/{y}/{s}.csv", timeout=120)
            if r.status_code in (403, 404): return None
            r.raise_for_status(); break
        except Exception as e: err = e; time.sleep(3 * (k + 1))  # noqa: BLE001
    else: print("OUT FAIL", y, s, str(err)[:80]); return None
    return parse_isd(r.text, s)


def parse_isd(text, s):
    try:
        d = pd.read_csv(io.StringIO(text), dtype=str, low_memory=False,
                        usecols=lambda c: c in ("DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "VIS", "MW1", "AW1", "TMP", "DEW"))
    except pd.errors.EmptyDataError:
        return None
    if d.empty or not {"VIS", "DATE"}.issubset(d):
        return None
    t = pd.to_datetime(d.DATE, errors="coerce", format="mixed")
    d = d.loc[(t.dt.minute <= 5) | (t.dt.minute >= 55)].copy()
    if d.empty:
        return None
    d["t"] = t.loc[d.index].dt.round("h")
    v = d.VIS.astype("string").str.split(",", n=2, expand=True).reindex(columns=[0, 1])
    vis = pd.to_numeric(v[0], errors="coerce").astype(float)
    d["vis"] = vis.where(vis.between(0, 999998) & v[1].isin(["0", "1", "4", "5", "9"]))
    for c, n in (("TMP", "tt"), ("DEW", "td")):
        if c in d:
            q = pd.to_numeric(d[c].astype("string").str.split(",").str[0], errors="coerce").astype(float) / 10
            d[n] = q.where(abs(q) < 90)
        else:
            d[n] = np.nan
    for c, n in (("MW1", "ww"), ("AW1", "aw")):
        d[n] = d[c].str[:2] if c in d else None
    d["s"] = s
    return d.reindex(columns=["s", "t", "vis", "ww", "aw", "tt", "td", "REPORT_TYPE", "LATITUDE", "LONGITUDE", "ELEVATION"])


def terrain(lat, lon):
    """Elevation of the point and height above the mean and position between lowest and highest within 5 km, from the 90 m DEM."""
    import rasterio as rio, stewartia_species as ss
    from rasterio.windows import from_bounds
    o = []; r = .045; P = {}
    for la in {int(np.floor(lat - r)), int(np.floor(lat + r))}:
        for lo in {int(np.floor(lon - r / np.cos(np.radians(lat)))), int(np.floor(lon + r / np.cos(np.radians(lat))))}:
            try:
                with rio.open(ss.glo90(lo, la)) as f: w = from_bounds(max(lon - r / np.cos(np.radians(lat)), lo), max(lat - r, la), min(lon + r / np.cos(np.radians(lat)), lo + 1), min(lat + r, la + 1), f.transform); z = f.read(1, window=w); tr = f.window_transform(w)
            except Exception: continue  # noqa: BLE001
            i, j = np.indices(z.shape); x, y = tr.c + (j + .5) * tr.a, tr.f + (i + .5) * tr.e; o.append(np.stack([z.ravel(), np.hypot((y - lat) * 111.2, (x - lon) * 111.2 * np.cos(np.radians(lat))).ravel()]))
    if not o: return (np.nan,) * 5
    z, d = np.concatenate(o, 1); n = z[np.argmin(d)]; k = d <= 5; k1 = d <= 1; return float(n), float(z[k].mean()), float(z[k].min()), float(z[k].max()), float(z[k1].max())


def inventory():
    import requests
    h = pd.read_csv(io.StringIO(requests.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv", timeout=120).text), dtype=str); h.columns = [c.strip() for c in h.columns]; h["e"], h["la"], h["lo"] = (pd.to_numeric(h[c], errors="coerce") for c in ("ELEV(M)", "LAT", "LON")); h = h[h.la.between(18, 46) & h.lo.between(97, 146) & (h.e >= 400) & (h.END >= "20240601")]; print("OUT stations in the list", len(h), h.CTRY.value_counts().to_dict(), flush=True); h["id"] = h.USAF + h.WBAN
    with ThreadPoolExecutor(16) as ex: D = [x for x in ex.map(isd, [(y, s) for s in h.id for y in (2023, 2024, 2025)]) if x is not None and len(x)]
    d = pd.concat(D, ignore_index=True); Path("rf").mkdir(exist_ok=True); d.to_pickle("rf/obs.pkl"); w = d[d.vis.notna() & d.t.dt.hour.isin([3, 6]) & (d.t >= "2023-08-01")].drop_duplicates(["s", "t"]); g = w.groupby("s").agg(n=("vis", "size"), fog=("vis", lambda v: (v < 1000).mean()), last=("t", "max")); g = g[g.n >= 300].join(h.set_index("id")[["STATION NAME", "CTRY", "la", "lo", "e"]]); print("OUT stations with visibility", len(g), flush=True)
    with ThreadPoolExecutor(8) as ex: T = list(ex.map(lambda r: terrain(r.la, r.lo), g.itertuples()))
    g[["z", "zm", "zlo", "zhi", "z1"]] = T; g["above"] = g.e - g.zm; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo).clip(lower=1); g.to_pickle("rf/st.pkl"); k = g[(g.zhi - g.zlo >= 300) & ((g.above >= 100) | (g.fog >= .05))].sort_values("fog", ascending=False); print("OUT hill or foggy", len(k)); print(k.drop(columns=["last"]).round(2).to_string()); a = g[g.above >= 150]; print("OUT well above surroundings", len(a), "with fog >= 3 %", int((a.fog >= .03).sum()), a.CTRY.value_counts().to_dict())



TW = {"466910": (25.1826, 121.5297, 837.6), "466930": (25.1621, 121.5445, 607.1), "467530": (23.5082, 120.8132, 2413.4), "467550": (23.4876, 120.9595, 3844.8), "467650": (23.8813, 120.9081, 1017.5)}
LV = (500, 550, 600, 650, 700, 750, 800, 850, 875, 900, 925, 950, 975, 1000)
SL = {"t2m": "2m_temperature", "d2m": "2m_dewpoint_temperature", "lcc": "low_cloud_cover", "cbh": "cloud_base_height", "blh": "boundary_layer_height", "sp": "surface_pressure", "tp": "total_precipitation", "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind", "mcc": "medium_cloud_cover", "hcc": "high_cloud_cover"}
PL = {"t": "temperature", "q": "specific_humidity", "z": "geopotential", "cc": "fraction_of_cloud_cover", "lw": "specific_cloud_liquid_water_content"}


def place(lat, lon, e):
    """The published position moved to the nearest DEM cell within 3 km that has the station's elevation (or the highest cell when the DEM is lower)."""
    import rasterio as rio, stewartia_species as ss
    from rasterio.windows import from_bounds
    r = .03; k = np.cos(np.radians(lat)); L = []
    for la in {int(np.floor(lat - r)), int(np.floor(lat + r))}:
        for lo in {int(np.floor(lon - r / k)), int(np.floor(lon + r / k))}:
            try:
                with rio.open(ss.glo90(lo, la)) as f: w = from_bounds(max(lon - r / k, lo), max(lat - r, la), min(lon + r / k, lo + 1), min(lat + r, la + 1), f.transform); z = f.read(1, window=w); tr = f.window_transform(w)
            except Exception: continue  # noqa: BLE001
            i, j = np.indices(z.shape); L.append(np.stack([z.ravel(), tr.f + (i.ravel() + .5) * tr.e, tr.c + (j.ravel() + .5) * tr.a]))
    z, y, x = np.concatenate(L, 1); d = np.hypot((y - lat) * 111.2, (x - lon) * 111.2 * k); g = d <= 3; z, y, x, d = z[g], y[g], x[g], d[g]; c = abs(z - e) <= 15; n = np.flatnonzero(c)[np.argmin(d[c])] if c.any() else np.argmax(z) if e > z.max() else np.argmin(abs(z - e)); return float(y[n]), float(x[n]), float(z[n]), float(d[n])


def prep():
    from mountain_truth import CODIS, codis_block, _val
    import requests
    g = pd.read_pickle(glob.glob("rf/**/st.pkl", recursive=True)[0]); o = pd.read_pickle(glob.glob("rf/**/obs.pkl", recursive=True)[0]); g = g[(g.la.between(21.9, 41)) & (g.lo >= 102) & (g.zhi - g.zlo >= 300)].reset_index()[["s", "STATION NAME", "CTRY", "la", "lo", "e"]].rename(columns={"STATION NAME": "name"}); g = pd.concat([g, pd.DataFrame([dict(s=k, name="TW" + k, CTRY="TW", la=v[0], lo=v[1], e=v[2]) for k, v in TW.items()])], ignore_index=True); P = [place(r.la, r.lo, r.e) for r in g.itertuples()]; g[["lat", "lon", "zd", "moved"]] = P; T = [terrain(r.lat, r.lon) for r in g.itertuples()]; g[["z", "zm", "zlo", "zhi", "z1"]] = T
    def month(a):
        s, p = a; ses = requests.Session(); ses.headers.update({"Referer": CODIS + "/StationData", "Origin": CODIS}); return [dict(s=s, t0=b.get("DataTime"), vis=1000 * _val(b, "Visibility", "Instantaneous"), rh=_val(b, "RelativeHumidity", "Instantaneous"), rain=_val(b, "Precipitation", "Accumulation")) for b in codis_block(ses, s, p.year, p.month, 1)]
    with ThreadPoolExecutor(3) as ex: C = pd.DataFrame([r for x in ex.map(month, [(s, p) for s in TW for p in pd.period_range("2023-08", "2025-08", freq="M")]) for r in x])
    print("OUT Taiwan reports", len(C), "example time", C.t0.iloc[:2].tolist()); tt = pd.to_datetime(C.t0, errors="coerce"); C["t"] = (tt.dt.tz_convert("UTC").dt.tz_localize(None) if tt.dt.tz is not None else tt - pd.Timedelta("8h")); C["tt"] = np.nan
    o = pd.concat([o[o.s.isin(g.s)][["s", "t", "vis", "ww", "aw", "tt", "td"]], C[["s", "t", "vis", "rh", "rain"]]], ignore_index=True); w = o[o.vis.notna() & o.t.dt.hour.isin([3, 6]) & (o.t >= "2023-08-01") & (o.t < "2025-09-01")].drop_duplicates(["s", "t"]); f = w.assign(fog=w.vis < 1000, warm=(w.t + pd.Timedelta("8h")).dt.month.between(5, 10)).groupby(["s", "warm"]).fog.agg(["size", "mean"]).unstack(); g = g.set_index("s"); g["n"] = w.groupby("s").size(); g["fog_c"], g["fog_w"] = f[("mean", False)], f[("mean", True)]; g = g[g.n >= 250].reset_index(); Path("ps").mkdir(exist_ok=True); g.to_pickle("ps/st.pkl"); w[w.s.isin(g.s)].to_pickle("ps/obs.pkl"); print("OUT stations", len(g), "hours", len(w)); print(g.assign(rel=g.zhi - g.zlo, pos=(g.e - g.zlo) / (g.zhi - g.zlo), above=g.e - g.zm)[["name", "CTRY", "e", "zd", "moved", "rel", "pos", "above", "n", "fog_c", "fog_w"]].sort_values("fog_w", ascending=False).round(2).to_string())


def extract(month, hours="3,6"):
    """Himawari-9 patches and ERA5 columns at the stations, one month."""
    import re, xarray as xr, sat_contact as sc, slope_japan as sj, slope_v1 as sv
    from satpy import Scene
    from datetime import datetime, timezone
    g = pd.read_pickle(glob.glob("ps/**/st.pkl", recursive=True)[0]); sc.H9 = sv.B[9]; R0, C0 = sj.nav(g.lat.to_numpy(), g.lon.to_numpy(), g.e.to_numpy()); T_ = pd.read_csv(next(Path("geo").rglob("geo_offsets.csv"))); T_ = T_[T_.sat == 9]; T_["m"] = T_.month.str[5:].astype(int); p = pd.Period(month, "M"); T = [datetime(p.year, p.month, d, h, tzinfo=timezone.utc) for d in range(1, p.days_in_month + 1) for h in map(int, hours.split(","))]; ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); ei = [abs(ds.latitude.values - y).argmin() for y in g.lat]; ej = [abs(ds.longitude.values - x).argmin() for x in g.lon]; lv = [list(ds.level.values).index(v) for v in LV]; tmp = Path("tmp"); tmp.mkdir(exist_ok=True); X = []
    k3, k2 = np.arange(-7, 8), np.arange(-2, 3)
    def sat(t):
        x = T_[T_.m == t.month].assign(h=lambda q: q.hour.map({23: -1, 1: 1.5, 3: 3, 6: 6})).groupby("h")[["drow", "dcol"]].mean(); hh = t.hour - 24 if t.hour > 12 else t.hour; dr, dc = (float(np.interp(hh, x.index, x[c])) / 4 for c in ("drow", "dcol")); R, C = R0 + dr, C0 + dc; ks = [k for k in sc.s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/") if re.search(r"_B0(3_FLDK_R05|5_FLDK_R20|7_FLDK_R20)_S0(2|3)10\.DAT|_B1(3|5)_FLDK_R20_S0(2|3)10\.DAT", k)]
        if len(ks) != 10: raise IOError(f"L1b files {len(ks)}")
        def dl(k): r = sc.get(f"{sc.H9}/{k}"); q = tmp / Path(k).name; q.write_bytes(r.content); return str(q)
        with ThreadPoolExecutor(5) as ex: fs = list(ex.map(dl, ks))
        s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B03", "B05", "B07", "B13", "B15"]); r0, r1, c0, c1 = int(R.min()) - 5, int(R.max()) + 6, int(C.min()) - 5, int(C.max()) + 6; o = {}; mu = np.maximum(sj.cosz(t, g.lat.to_numpy(), g.lon.to_numpy()), .1); o["mu"] = mu.astype(np.float32)
        for b in ("B03", "B05", "B07", "B13", "B15"):
            f = 4 if b == "B03" else 1; q = s[b]; y0 = 0 if q.shape[0] == 5500 * f else 550 * f; a = np.asarray(q[r0 * f - y0:r1 * f - y0, c0 * f:c1 * f].values, np.float32)
            i, j = (np.round((v + .5) * f - .5).astype(int) for v in (R, C)); k = k3 if f == 4 else k2; o[b] = a[(i[:, None, None] + k[None, :, None]) - r0 * f, (j[:, None, None] + k[None, None, :]) - c0 * f]
        for q in fs: Path(q).unlink()
        import fsspec, h5py
        keys = sc.s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/"); i, j = np.round(R).astype(int), np.round(C).astype(int)
        for prod, vs in {"CMSK": ["CloudMask"], "CPHS": ["CloudPhase"], "CHGT": ["CldTopHght", "CldTopTemp"]}.items():
            kk = [x for x in keys if f"AHI-{prod}_" in x or dict(CMSK="CLOUD_MASK", CPHS="CLOUD_PHASE", CHGT="CLOUD_HEIGHT")[prod] in x]
            if not kk: continue
            with fsspec.filesystem("http", block_size=2 ** 20, skip_instance_cache=True).open(f"{sc.H9}/{kk[0]}") as fh, h5py.File(fh) as f:
                for v in vs:
                    if v in f: a = np.asarray(f[v][r0:r1, c0:c1], np.float32); o[v] = a[(i[:, None, None] + k2[None, :, None]) - r0, (j[:, None, None] + k2[None, None, :]) - c0]
        return o
    def era(t):
        o = {}
        def f(a):
            n, v, pl = a
            for k in range(4):
                try: x = ds[v].sel(time=np.datetime64(t.replace(tzinfo=None))); return n, (np.asarray(x.values, np.float32)[lv][:, ei, ej].T if pl else np.asarray(x.values, np.float32)[ei, ej])
                except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
            print("OUT ERAFAIL", t, n, str(err)[:60]); return n, np.full((len(g), len(LV)) if pl else len(g), np.nan, np.float32)
        with ThreadPoolExecutor(3) as ex: o = dict(ex.map(f, [*((n, v, 0) for n, v in SL.items()), *((n, v, 1) for n, v in PL.items())]))
        return o
    end = ds.attrs.get("valid_time_stop_era5t") or ds.attrs.get("valid_time_stop"); print("OUT ERA5 to", ds.attrs.get("valid_time_stop"), "first version to", end, flush=True); full = era
    def era(t): return full(t) if t.replace(tzinfo=None) < pd.Timestamp(str(end)) + pd.Timedelta("1D") else {n: np.full((len(g), len(LV)) if n in PL else len(g), np.nan, np.float32) for n in (*SL, *PL)}
    t0 = time.time()
    for t in T:
        try:
            with ThreadPoolExecutor(2) as ex: a, b = ex.submit(sat, t), ex.submit(era, t); o = {**a.result(), **{"e_" + k: v for k, v in b.result().items()}}
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        o["t"] = t.replace(tzinfo=None); X.append(o); print("TIME", t, "%.0f" % (time.time() - t0), flush=True)
    N = sorted(set().union(*(x.keys() for x in X)) - {"t"}); ref = {n: next(x[n] for x in X if n in x) for n in N}; Path("rx").mkdir(exist_ok=True); np.savez_compressed(f"rx/x_{month}.npz", t=np.array([x["t"] for x in X], "datetime64[s]"), s=g.s.to_numpy().astype(str), **{n: np.stack([x.get(n, np.full_like(ref[n], np.nan)) for x in X]).astype(np.float32) for n in N}); print("OUT", month, len(X), "of", len(T), {n: ref[n].shape for n in N})



def sites():
    """The summits seen by the cameras of Kyushu (named summits, docs/CAMERA_PLAN.md) as a station table."""
    import contact_camera as cc
    g = pd.DataFrame([dict(s=f"C{i:02d}", name=m, CTRY="KY", e=float(cc.ZS[m]), lat=float(cc.LP[m][0]), lon=float(cc.LP[m][1])) for i, m in enumerate(cc.ZS)]); g[["z", "zm", "zlo", "zhi", "z1"]] = [terrain(r.lat, r.lon) for r in g.itertuples()]; Path("ps").mkdir(exist_ok=True); g.to_pickle("ps/st.pkl"); print(g.round(2).to_string())



def japan(y0="1991", y1="2023"):
    """Japanese stations at 400 m or higher with visibility reports in 1991-2022: truth in Japan that no fit has seen."""
    import requests
    h = pd.read_csv(io.StringIO(requests.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv", timeout=120).text), dtype=str); h.columns = [c.strip() for c in h.columns]; h["e"], h["la"], h["lo"] = (pd.to_numeric(h[c], errors="coerce") for c in ("ELEV(M)", "LAT", "LON")); h = h[(h.CTRY == "JA") & (h.e >= 400) & (h.END >= y0) & h.USAF.str.startswith("47")]; h["id"] = h.USAF + h.WBAN; print(h[["id", "STATION NAME", "e", "BEGIN", "END"]].to_string())
    with ThreadPoolExecutor(12) as ex: D = [x for x in ex.map(isd, [(y, r.id) for r in h.itertuples() for y in range(int(y0), int(y1)) if int(r.BEGIN[:4]) <= y <= int(r.END[:4])]) if x is not None and len(x)]
    d = pd.concat(D, ignore_index=True); d = d[d.vis.notna()].drop_duplicates(["s", "t"]); h = h.drop_duplicates("id").set_index("id"); d["y"] = d.t.dt.year; d["h"] = d.t.dt.hour; g = d.groupby("s").agg(n=("vis", "size"), fog=("vis", lambda v: (v < 1000).mean()), first=("y", "min"), last=("y", "max")).join(h[["STATION NAME", "e", "la", "lo"]]); P = [place(r.la, r.lo, r.e) for r in g.itertuples()]; g[["lat", "lon", "zd", "moved"]] = P; g[["z", "zm", "zlo", "zhi", "z1"]] = [terrain(r.lat, r.lon) for r in g.itertuples()]; g["hours"] = [sorted(x.h.value_counts()[lambda v: v > len(x) / 30].index.tolist()) for _, x in d.groupby("s")]; Path("jp").mkdir(exist_ok=True); g.to_pickle("jp/st.pkl"); d.to_pickle("jp/obs.pkl"); print("OUT Japan"); print(g.assign(rel=g.zhi - g.zlo, pos=(g.e - g.zlo) / (g.zhi - g.zlo), above=g.e - g.zm)[["STATION NAME", "e", "zd", "moved", "rel", "pos", "above", "n", "fog", "first", "last", "hours"]].sort_values("fog", ascending=False).round(2).to_string()); q = d[d.s.isin(g.index[g.fog >= .05])]; print("OUT reports a year"); print(q.groupby(["s", "y"]).size().unstack(0).to_string())



H5 = (0, 3, 6, 12, 18)                                                                      # hours (UTC) of the second stage


def prep2():
    """Stations and visibility at the five hours: East Asia 2023-08 to 2025-08 and the mountain stations of Japan since 1991 (docs/REALFOG2_PLAN.md)."""
    from mountain_truth import CODIS, codis_block, _val
    import requests
    g = pd.read_pickle(glob.glob("ps/**/st.pkl", recursive=True)[0]); g["s"] = g.s.astype(str); o = pd.read_pickle(glob.glob("rf/**/obs.pkl", recursive=True)[0]); o["s"] = o.s.astype(str)
    def month(a):
        s, p = a; ses = requests.Session(); ses.headers.update({"Referer": CODIS + "/StationData", "Origin": CODIS}); return [dict(s=s, t0=b.get("DataTime"), vis=1000 * _val(b, "Visibility", "Instantaneous")) for b in codis_block(ses, s, p.year, p.month, 1)]
    with ThreadPoolExecutor(3) as ex: C = pd.DataFrame([r for x in ex.map(month, [(s, p) for s in TW for p in pd.period_range("2023-08", "2025-08", freq="M")]) for r in x])
    C["t"] = pd.to_datetime(C.t0) - pd.Timedelta("8h"); T = pd.concat([o[o.s.isin(g.s)][["s", "t", "vis"]], C[["s", "t", "vis"]]]); T = T[(T.t >= "2023-08-01") & (T.t < "2025-09-01")].assign(set="train"); j = pd.read_pickle(glob.glob("jp/**/st.pkl", recursive=True)[0]).reset_index(); j["s"] = j.s.astype(str); j = j[(j.n >= 200)].rename(columns={"STATION NAME": "name"}).assign(CTRY="JA"); q = pd.read_pickle(glob.glob("jp/**/obs.pkl", recursive=True)[0]); q["s"] = q.s.astype(str); q = q[q.s.isin(j.s)][["s", "t", "vis"]].assign(set="old"); c = ["s", "name", "CTRY", "e", "lat", "lon", "z", "zm", "zlo", "zhi"]; S = pd.concat([g[c], j.loc[~j.s.isin(g.s), c]], ignore_index=True); D = pd.concat([T, q]); D = D[D.vis.notna() & D.t.dt.hour.isin(H5)].drop_duplicates(["s", "t"]); Path("p2").mkdir(exist_ok=True); S.to_pickle("p2/st.pkl"); D.to_pickle("p2/obs.pkl"); print("OUT stations", len(S)); print(D.assign(h=D.t.dt.hour, fog=D.vis < 1000).groupby(["set", "h"]).fog.agg(["size", "mean"]).round(3).to_string()); x = D[D.set == "old"].assign(fog=lambda v: v.vis < 1000, h=lambda v: v.t.dt.hour); print(x.groupby(["s", "h"]).fog.agg(["size", "mean"]).unstack().round(2).to_string())


def slots(part, n):
    import os
    if os.environ.get("RF_SLOTS") == "six": import realfog6; return realfog6.times()[int(part)::int(n)]
    if os.environ.get("RF_SLOTS") == "old": return [d + pd.Timedelta(hours=h) for d in [*pd.date_range("1979-01-01", "1990-12-31", freq="4D"), *pd.date_range("1991-01-01", "2022-12-31", freq="8D")] for h in H5][int(part)::int(n)]
    if os.environ.get("RF_SLOTS") == "day": return [d + pd.Timedelta(hours=h) for d in pd.date_range("2020-08-01", "2026-11-30", freq="D") for h in (3, 6)][int(part)::int(n)]
    a = [d + pd.Timedelta(hours=h) for d in pd.date_range("2023-08-01", "2025-08-31", freq="4D") for h in (0, 12, 18)]; b = [d + pd.Timedelta(hours=h) for d in pd.date_range("1991-01-01", "2022-12-31", freq="4D") for h in H5]; return sorted(a + b)[int(part)::int(n)]


def columns(part, n):
    """ERA5 at the stations and in the box of Kyushu for one share of the times."""
    import xarray as xr
    g = pd.read_pickle(glob.glob("p2/**/st.pkl", recursive=True)[0]); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; ei, ej = [abs(la - y).argmin() for y in g.lat], [abs(lo - x).argmin() for x in g.lon]; lv = [list(ds.level.values).index(v) for v in LV]; I, J = np.flatnonzero((la >= 30) & (la <= 34.5)), np.flatnonzero((lo >= 128.75) & (lo <= 132.5)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); T = slots(part, n); t0 = time.time(); V = [*((k, v, 0) for k, v in SL.items()), *((k, v, 1) for k, v in PL.items())]; pool = ThreadPoolExecutor(8)
    def one(a):
        t, (k, v, pl) = a
        for r in range(4):
            try: x = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (x[lv][:, ei, ej].T.copy(), x[lv][:, bi, bj].copy()) if pl else (x[ei, ej].copy(), x[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60], flush=True); return None
    S, B, K = {k: [] for k, _, _ in V}, {k: [] for k, _, _ in V}, []
    for c in range(0, len(T), 2):
        U = T[c:c + 2]; R = list(pool.map(one, [(t, v) for t in U for v in V]))
        for i, t in enumerate(U):
            r = R[i * len(V):(i + 1) * len(V)]
            if any(x is None for x in r): continue
            K.append(np.datetime64(t, "s"))
            for (k, _, _), x in zip(V, r): S[k].append(x[0]); B[k].append(x[1])
        if c % 40 == 0: print("TIME", c, "of", len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("ex").mkdir(exist_ok=True); np.savez_compressed(f"ex/st_{int(part):02d}.npz", t=np.array(K), s=g.s.to_numpy().astype(str), **{"e_" + k: np.stack(v) for k, v in S.items()}); np.savez_compressed(f"ex/box_{int(part):02d}.npz", t=np.array(K), la=la[bi], lo=lo[bj], **{"e_" + k: np.stack(v) for k, v in B.items()}); print("OUT part", part, "times", len(K), "of", len(T), "%.0f s" % (time.time() - t0))



def cells(S, N, W, E):
    """Mean elevation in 0.005 degree cells from the 90 m DEM (sea = 0), whole degrees; row 0 is the north."""
    import rasterio as rio, stewartia_species as ss
    H = np.zeros(((N - S) * 200, (E - W) * 200), np.float32)
    def one(a):
        y, x = a
        try:
            with rio.open(ss.glo90(x, y)) as f: t = f.read(1)
        except Exception: return  # noqa: BLE001
        h, w = t.shape; t = t[:1200, :w - w % 200]; k = t.shape[1] // 200; r = (N - 1 - y) * 200; H[r:r + 200, (x - W) * 200:(x - W + 1) * 200] = t.reshape(200, 6, 200, k).mean((1, 3))
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, [(y, x) for y in range(S, N) for x in range(W, E)]))
    return H


def kernels(lat):
    """Weights on the 0.005 degree grid: 16 upwind sectors (direction the wind comes from, 0 = north, clockwise) at 5-25 km, and the plane slope within 10 km (east, north; m per m)."""
    k = np.cos(np.radians(lat)); ny, nx = 46, int(np.ceil(25 / (.556 * k))) + 1; y, x = np.mgrid[ny:-ny - 1:-1, -nx:nx + 1]; X, Y = x * .556 * k, y * .556; d = np.hypot(X, Y); az = np.degrees(np.arctan2(X, Y)) % 360; S = np.stack([(d >= 5) & (d <= 25) & (abs((az - c + 180) % 360 - 180) <= 22.5) for c in np.arange(16) * 22.5]).astype(float); S /= S.sum((1, 2), keepdims=True); m = d <= 10; return S, np.where(m, X, 0) / (X[m] ** 2).sum() / 1000, np.where(m, Y, 0) / (Y[m] ** 2).sum() / 1000


def prep3():
    """Terrain by direction at the stations of the second stage, and weather codes of all reports."""
    g = pd.read_pickle(glob.glob("p2/**/st.pkl", recursive=True)[0]); R = []
    for r in g.itertuples():
        S, gx, gy = kernels(r.lat); ny, nx = S.shape[1] // 2, S.shape[2] // 2; pad = max(ny, nx) * .005 + .01; b = (int(np.floor(r.lat - pad)), int(np.floor(r.lat + pad)) + 1, int(np.floor(r.lon - pad)), int(np.floor(r.lon + pad)) + 1); H = cells(*b); i, j = int(round((b[1] - r.lat) / .005 - .5)), int(round((r.lon - b[2]) / .005 - .5)); w = H[i - ny:i + ny + 1, j - nx:j + nx + 1]; R.append([*(S * w).sum((1, 2)), (gx * w).sum(), (gy * w).sum(), H[i, j]])
    R = np.array(R); Path("p3").mkdir(exist_ok=True); np.savez("p3/sec.npz", s=g.s.to_numpy().astype(str), sec=R[:, :16], gx=R[:, 16], gy=R[:, 17]); print("OUT stations", len(R), "cell minus station elevation, quantiles", np.quantile(R[:, 18] - g.e, [.05, .5, .95]).round(0)); o = [pd.read_pickle(f)[["s", "t", "ww", "aw"]] for p in ("rf", "jp") for f in glob.glob(p + "/**/obs.pkl", recursive=True)]; c = pd.read_pickle(glob.glob("ch/**/hill.pkl", recursive=True)[0]); num = lambda v: v.str.split(",").str[0]; c = pd.DataFrame(dict(s=c.s.astype(str).str[:5] + "099999", t=c.t, ww=num(c.MW1) if "MW1" in c else None, aw=num(c.AW1) if "AW1" in c else None)); W = pd.concat([*o, c]); W["s"] = W.s.astype(str); W["t"] = W.t.astype("datetime64[ns]"); W["ww"], W["aw"] = pd.to_numeric(W.ww, errors="coerce"), pd.to_numeric(W.aw, errors="coerce"); W["snow"] = W.ww.isin([36, 37, 38, 39]) | W.ww.between(70, 79) | W.ww.between(83, 88) | W.aw.between(70, 78) | W.aw.between(85, 87); W["wet"] = W.ww.between(50, 69) | W.ww.between(80, 82) | W.aw.between(40, 68) | W.aw.between(80, 84); W = W.groupby(["s", "t"])[["snow", "wet"]].any().reset_index(); W[W.s.isin(g.s)].to_pickle("p3/wx.pkl"); print("OUT reports", len(W), "snow %.3f" % W.snow.mean())



def sector(g):
    """Mean elevation of 16 upwind sectors and the mean slope at the points of a table with lat, lon."""
    R = []
    for r in g.itertuples():
        S, gx, gy = kernels(r.lat); ny, nx = S.shape[1] // 2, S.shape[2] // 2; pad = max(ny, nx) * .005 + .01; b = (int(np.floor(r.lat - pad)), int(np.floor(r.lat + pad)) + 1, int(np.floor(r.lon - pad)), int(np.floor(r.lon + pad)) + 1); H = cells(*b); i, j = int(round((b[1] - r.lat) / .005 - .5)), int(round((r.lon - b[2]) / .005 - .5)); w = H[i - ny:i + ny + 1, j - nx:j + nx + 1]; R.append([*(S * w).sum((1, 2)), (gx * w).sum(), (gy * w).sum()])
    R = np.array(R); return R[:, :16], R[:, 16], R[:, 17]



def oldlist():
    """Mountain stations of East Asia that no fit has used: high above their surroundings, with visibility reports in 1979-2022 (sample years only)."""
    import requests
    h = pd.read_csv(io.StringIO(requests.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv", timeout=120).text), dtype=str); h.columns = [c.strip() for c in h.columns]; h["e"], h["la"], h["lo"] = (pd.to_numeric(h[c], errors="coerce") for c in ("ELEV(M)", "LAT", "LON")); h["id"] = h.USAF + h.WBAN; h = h[h.la.between(20, 46) & h.lo.between(100, 146) & (h.e >= 400) & (h.END >= "19800101")]; g = h.groupby("id").agg(name=("STATION NAME", "first"), CTRY=("CTRY", "first"), la=("la", "last"), lo=("lo", "last"), e=("e", "last"), b=("BEGIN", "min"), en=("END", "max")).reset_index(); u = set(pd.read_pickle(glob.glob("ps/**/st.pkl", recursive=True)[0]).s.astype(str)); print("OUT candidates", len(g), g.CTRY.value_counts().to_dict(), flush=True)
    with ThreadPoolExecutor(10) as ex: T = list(ex.map(lambda r: terrain(r.la, r.lo), g.itertuples()))
    g[["z", "zm", "zlo", "zhi", "z1"]] = T; g["above"], g["pos"] = g.e - g.zm, (g.e - g.zlo) / (g.zhi - g.zlo).clip(lower=1); g = g[(g.above >= 200) & (g.pos >= .4) & (g.zhi - g.zlo >= 300)]; print("OUT high above the surroundings", len(g), flush=True); Y = [1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020]
    with ThreadPoolExecutor(16) as ex: D = [x for x in ex.map(isd, [(y, r.id) for r in g.itertuples() for y in Y if int(r.b[:4]) <= y <= int(r.en[:4])]) if x is not None and len(x)]
    d = pd.concat(D, ignore_index=True); d = d[d.vis.notna()].drop_duplicates(["s", "t"]); d["y"] = d.t.dt.year; d["h"] = d.t.dt.hour; q = d.groupby("s").agg(n=("vis", "size"), fog=("vis", lambda v: (v < 1000).mean())); q["years"] = d.groupby("s").y.agg(lambda v: ",".join(f"{k % 100:02d}:{n}" for k, n in v.value_counts().sort_index().items())); q["hours"] = d.groupby("s").h.agg(lambda v: len(v.value_counts()[lambda c: c > len(v) / 30])); q["wx"] = d.assign(w=d.ww.notna() | d.aw.notna()).groupby("s").w.mean(); g = g.set_index("id").join(q, how="inner"); g["used"] = g.index.isin(u); Path("ol").mkdir(exist_ok=True); g.to_pickle("ol/st.pkl"); print("OUT list"); print(g[g.n >= 100].sort_values(["CTRY", "fog"], ascending=False)[["name", "CTRY", "la", "lo", "e", "above", "pos", "n", "fog", "hours", "wx", "used", "years"]].round(2).to_string())


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; dict(inventory=inventory, prep=prep, extract=extract, sites=sites, japan=japan, prep2=prep2, columns=columns, prep3=prep3, oldlist=oldlist)[c](*a)
