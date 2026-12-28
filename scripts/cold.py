"""Cold half-year (November to April): observers' and airport reports for all hours (docs/COLDSEASON_PLAN.md). observers K N | metar"""
import io, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import night as nt
CM = (11, 12, 1, 2, 3, 4)


def observers(k, n):
    """Observers' cloud reports at 0, 3, 6, 9, 12, 15, 18 and 21 JST in November-April: 1991-2019 for all stations, from 1973 for stations at 400 m or higher."""
    U = "https://noaa-global-hourly-pds.s3.amazonaws.com"; h = pd.read_csv(io.StringIO(nt.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv").text), dtype=str); h["e"] = pd.to_numeric(h["ELEV(M)"], errors="coerce"); h = h[h.USAF.str.match(r"47[4-9]\d{3}0?$", na=False) & (h.WBAN == "99999") & h.CTRY.eq("JA")]; hi = {int(u[:5]) for u, e in zip(h.USAF, h.e) if u[5:] == "0" and 400 <= e <= 3000}
    def one(a):
        y, s = a; r = nt.get(f"{U}/{y}/{s}099999.csv")
        if r is None: return None
        d = pd.read_csv(io.StringIO(r.text), dtype=str, low_memory=False, usecols=lambda c: c in ("STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "GF1"))
        if "GF1" not in d: return None
        t = pd.to_datetime(d.DATE); d = d[(t.dt.minute == 0) & (t.dt.hour % 3 == 0) & d.REPORT_TYPE.str.startswith("FM-12", na=False) & d.GF1.notna()].copy(); d["t"] = pd.to_datetime(d.DATE) + pd.Timedelta(hours=9); d = d[d.t.dt.month.isin(CM)]
        if not len(d): return None
        g = d.GF1.str.split(",", expand=True); d["N"], d["Nh"], d["cl"], d["cm"], d["ch"] = (pd.to_numeric(g[i], errors="coerce") for i in (0, 3, 5, 9, 11)); return d.drop_duplicates("t")[["STATION", "LATITUDE", "LONGITUDE", "ELEVATION", "t", "N", "Nh", "cl", "cm", "ch"]]
    L = [(y, s) for s in range(47401, 47992) for y in range(1973 if s in hi else 1991, 2020)][int(k)::int(n)]
    with ThreadPoolExecutor(12) as ex: D = [x for x in ex.map(one, L) if x is not None]
    d = pd.concat(D, ignore_index=True); Path("oc").mkdir(exist_ok=True); d.to_pickle(f"oc/oc_{k}.pkl"); print("OUT", k, "files", len(D), "reports", len(d), "by hour", d.t.dt.hour.value_counts().sort_index().to_dict(), "by month", d.t.dt.month.value_counts().sort_index().to_dict(), "stations", d.STATION.nunique())


def metar():
    """Airport reports at 15-19 UTC (night) and 6 UTC (15:00 JST), November to April 2023-2026 (one connection, pauses)."""
    H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); r = nt.get(H[0] + "/geojson/network/JP__ASOS.geojson"); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lat=f["geometry"]["coordinates"][1], lon=f["geometry"]["coordinates"][0], elev=f["properties"].get("elevation", f["properties"].get("elev"))) for f in r.json()["features"]]); S["elev"] = pd.to_numeric(S.elev, errors="coerce"); S = S[S.lat.between(24, 46) & S.lon.between(122, 147)].dropna(); Path("mc").mkdir(exist_ok=True); S.to_csv("mc/meta.csv", index=False); D = []
    for y in range(2023, 2027):
        for m in (1, 2, 3, 4, 11, 12):
            if (y, m) == (2026, 12): continue
            a0 = pd.Timestamp(y, m, 1) - pd.Timedelta(days=1); e = pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1); p = [("network", "JP__ASOS"), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4", "vsby")], ("year1", a0.year), ("month1", a0.month), ("day1", a0.day), ("year2", e.year), ("month2", e.month), ("day2", e.day), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", "3")]
            for k in range(6):
                try: a = pd.read_csv(io.StringIO(nt.get(H[k % 2] + "/cgi-bin/request/asos.py", tries=1, params=p).text), comment="#", dtype=str); a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.station.isin(S.station) & a.t.dt.hour.isin([15, 16, 17, 18, 19, 1, 3, 5, 6]) & a.t.dt.minute.isin([0, 30])]; assert len(a) > 500, len(a); D.append(a.drop(columns="valid")); print("OUT", y, m, len(a), "airports", a.station.nunique(), "with reports at 16-17 UTC", a[a.t.dt.hour.isin([16, 17])].station.nunique(), flush=True); break
                except Exception as x: print("OUT retry", y, m, str(x)[:80], flush=True); time.sleep(20 * (k + 1))  # noqa: BLE001
            else: raise SystemExit("no data")
            time.sleep(6)
    pd.concat(D).drop_duplicates(["station", "t"]).to_pickle("mc/mt.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
