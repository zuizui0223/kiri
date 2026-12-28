"""Morning and afternoon totals with the V1.7 mean kept, against airport reports of 2020-2025 (docs/KYUSHU2_PLAN.md, G). fetch | score | build OUT. Aggregates only."""
import io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
MON = [(2020,5),(2020,6),(2020,7)]


def fetch():
    import requests
    H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lat=f["geometry"]["coordinates"][1], lon=f["geometry"]["coordinates"][0], elev=f["properties"].get("elevation", f["properties"].get("elev"))) for f in r.json()["features"]]); S["elev"] = pd.to_numeric(S.elev, errors="coerce"); S = S[S.lat.between(24, 46) & S.lon.between(122, 147)].dropna(); Path("ap").mkdir(exist_ok=True); S.to_csv("ap/meta.csv", index=False); print("OUT airports listed", len(S)); D = []
    for y, m in MON:
        e = pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1); p = [("network", "JP__ASOS"), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4")], ("year1", y), ("month1", m), ("day1", 1), ("year2", e.year), ("month2", e.month), ("day2", 1), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", "3")]
        for k in range(6):
            try:
                r = requests.get(H[k % 2] + "/cgi-bin/request/asos.py", params=p, timeout=240); r.raise_for_status(); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str); a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.station.isin(S.station) & a.t.dt.hour.isin([0, 6]) & (a.t.dt.minute == 0)]; assert len(a) > 500, len(a); D.append(a.drop(columns="valid")); print("OUT", y, m, len(a), "airports", a.station.nunique(), flush=True); break
            except Exception as x: print("OUT retry", y, m, str(x)[:80], flush=True); time.sleep(20 * (k + 1))  # noqa: BLE001
        else: raise SystemExit("no data")
        time.sleep(5)
    pd.concat(D).to_pickle("ap/ap.pkl")



fetch()
