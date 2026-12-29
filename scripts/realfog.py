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
    d = pd.read_csv(io.StringIO(r.text), dtype=str, low_memory=False, usecols=lambda c: c in ("STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "VIS", "MW1", "AW1", "AU1", "TMP", "DEW", "AA1"))
    if "VIS" not in d: return None
    t = pd.to_datetime(d.DATE); d = d[(t.dt.minute <= 5) | (t.dt.minute >= 55)].copy(); d["t"] = pd.to_datetime(d.DATE).dt.round("h"); v = d.VIS.str.split(",", expand=True); d["vis"] = pd.to_numeric(v[0], errors="coerce"); d.loc[(d.vis >= 999999) | ~v[1].isin(["0", "1", "4", "5", "9"]), "vis"] = np.nan
    for c, n in (("TMP", "tt"), ("DEW", "td")): x = d[c].str.split(",", expand=True); q = pd.to_numeric(x[0], errors="coerce") / 10; d[n] = q.where(abs(q) < 90) if c in d else np.nan
    d["ww"] = d.MW1.str[:2] if "MW1" in d else None; d["aw"] = d.AW1.str[:2] if "AW1" in d else None; d["s"] = s; return d[["s", "t", "vis", "ww", "aw", "tt", "td", "REPORT_TYPE", "LATITUDE", "LONGITUDE", "ELEVATION"]]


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


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; dict(inventory=inventory)[c](*a)
