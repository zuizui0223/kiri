"""Is the summit inside the cloud: kiri, airport cloud base, MSM humidity, against the camera truth (docs/CONTACT_CAMERA_PLAN.md). fetch | score. Aggregates only."""
import io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera as cm
ZS = {"九重山": 1750, "阿蘇・高岳": 1592, "阿蘇・杵島岳と烏帽子岳": 1330, "雲仙・平成新山": 1483, "新燃岳": 1421, "韓国岳": 1700, "高千穂峰": 1574, "桜島": 1117, "薩摩硫黄島": 704, "口永良部島": 657, "中之島": 979, "諏訪之瀬島": 796, "伽藍岳": 1045}
DAYS = pd.date_range("2026-12-21", "2026-12-28")
LP = {m: np.mean(L, 0) for m, L in cm.SUM.items()}


def fetch():
    import requests
    Path("cc").mkdir(exist_ok=True); H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok)
    S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation")) for f in r.json()["features"]]); S = S[S.lat.between(27, 35) & S.lon.between(127.5, 133)]; print("OUT stations in the area", len(S))
    p = [("network", "JP__ASOS"), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4", "vsby")], ("year1", 2026), ("month1", 12), ("day1", 20), ("year2", 2026), ("month2", 12), ("day2", 29), ("tz", "UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
    for k in range(6):
        try: r = requests.get(H[k % 2] + "/cgi-bin/request/asos.py", params=p, timeout=240); r.raise_for_status(); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str); break
        except Exception as x: print("OUT retry", str(x)[:100]); time.sleep(20)  # noqa: BLE001
    else: raise SystemExit("no METAR")
    a = a[a.station.isin(S.station)]; a["t"] = pd.to_datetime(a.valid, errors="coerce"); a.to_pickle("cc/metar.pkl"); S.to_pickle("cc/st.pkl"); print("OUT reports", len(a), "stations with reports", a.station.nunique())
    import xarray as xr
    R = []
    for d in DAYS:
        u = f"http://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/netcdf/MSM-P/{d:%Y}/{d:%m%d}.nc"; f = Path("cc/msm.nc")
        with requests.get(u, stream=True, timeout=300) as q:
            print("OUT MSM", d.date(), q.status_code, q.headers.get("Content-Length")); q.raise_for_status(); f.write_bytes(b"".join(q.iter_content(1 << 20)))
        with xr.open_dataset(f) as x:
            if d == DAYS[0]: print("OUT", dict(x.sizes), list(x.data_vars), x["p"].values.tolist())
            for m, (la, lo) in LP.items():
                g = x[["z", "rh", "temp"]].sel(lat=slice(la + .1, la - .1), lon=slice(lo - .125, lo + .125)); w = g.isel(time=slice(0, 4)).load(); la_, lo_ = w.lat.values, w.lon.values; ia, io_ = np.argsort(abs(la_ - la))[:2], np.argsort(abs(lo_ - lo))[:2]
                for k in range(w.sizes["time"]):
                    v = []
                    for i in ia:
                        for j in io_: z, h = w.z.values[k, :, i, j], w.rh.values[k, :, i, j]; o = np.isfinite(h) & np.isfinite(z); v.append(np.interp(ZS[m], z[o], h[o])) if z[o][0] < z[o][-1] else v.append(np.interp(ZS[m], z[o][::-1], h[o][::-1]))
                    R.append(dict(m=m, t=pd.Timestamp(w.time.values[k]), rh=float(np.mean(v))))
        f.unlink(); time.sleep(5)
    pd.DataFrame(R).to_pickle("cc/msm.pkl"); print("OUT MSM values", len(R))


def airport(cov=3.5):
    """Share of nearby airports with a cloud base at or below the summit."""
    a, S = pd.read_pickle("cc/metar.pkl"), pd.read_pickle("cc/st.pkl").set_index("station"); clr = a.metar.str.contains(r"\b(?:CAVOK|SKC|NCD|CLR|NSC)\b", na=False); b = np.full(len(a), np.nan); any_ = clr.to_numpy().copy()
    for i in range(1, 5): c = a[f"skyc{i}"].map(dict(FEW=1.5, SCT=3.5, BKN=6, OVC=8, VV=8)); h = pd.to_numeric(a[f"skyl{i}"], errors="coerce") * .3048; any_ |= c.notna().to_numpy(); b = np.fmin(b, np.where((c >= cov) & h.notna(), h, np.nan))
    a = a.assign(b=np.where(np.isfinite(b), b, 1e5), any=any_); a = a[a["any"]]; a["hr"] = (a.t + pd.Timedelta("30min")).dt.floor("h"); a["g"] = (a.t - a.hr).abs(); a = a.sort_values("g").drop_duplicates(["station", "hr"]); a["base"] = a.b + a.station.map(pd.to_numeric(S.elev, errors="coerce")).fillna(0); R = []
    for m, (la, lo) in LP.items():
        d = np.hypot((S.lat - la) * 111.2, (S.lon - lo) * 111.2 * np.cos(np.radians(la))); w = (1 / np.maximum(d, 5) ** 2)[d <= 120]
        for h, g in a[a.station.isin(w.index)].groupby("hr"): v = w.reindex(g.station).to_numpy(); R.append(dict(m=m, t=h, air=float(((g.base <= ZS[m]) * v).sum() / v.sum()), nair=len(g)))
    return pd.DataFrame(R)


def kap(y, p): n = len(y); a = (y == p).mean(); e = y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean()); return (a - e) / (1 - e) if e < 1 else np.nan


def score():
    from sklearn.metrics import roc_auc_score as auc
    T = cm.table(); T["t"] = pd.to_datetime([f"2026-12-{d:02d}" for d in T.day]) + pd.to_timedelta(T.hour - 9, unit="h"); A = airport(); Hm = pd.read_pickle("cc/msm.pkl"); P = []
    for m, g in Hm.groupby("m"): s = g.set_index("t").rh.sort_index(); s = s[~s.index.duplicated()]; i = pd.date_range(s.index.min(), s.index.max(), freq="h"); P.append(pd.DataFrame(dict(m=m, t=i, rh=np.interp(i.asi8.astype(float), s.index.asi8.astype(float), s.values))))
    T = T.merge(A, on=["m", "t"], how="left").merge(pd.concat(P), on=["m", "t"], how="left"); print("OUT hours with a truth", (T.state < 9).sum(), "airport value", T.air.notna().sum(), "airports used, median", T.nair.median(), "MSM value", T.rh.notna().sum()); K = T[(T.state < 9) & T.air.notna() & T.rh.notna()].copy(); y = (K.state > 0).to_numpy().astype(int); print("OUT compared", len(K), "in cloud", y.mean().round(3))
    k, kh, b, h = (K.sat == 1).to_numpy(), (K.sat > 0).to_numpy(), (K.air >= .5).to_numpy(), (K.rh >= 95).to_numpy(); RU = {"K": k, "Kh": kh, "B": b, "H": h, "B&Kh": b & kh, "H&Kh": h & kh, "(B|H)&Kh": (b | h) & kh, "2 of K,B,H": (k.astype(int) + b + h) >= 2, "B&K": b & k, "H&K": h & k, "H90": (K.rh >= 90).to_numpy(), "H90&Kh": (K.rh >= 90).to_numpy() & kh}
    rng = np.random.default_rng(0); D = K.day.to_numpy(); u = np.unique(D); ix = {d: np.flatnonzero(D == d) for d in u}; BS = [np.concatenate([ix[d] for d in rng.choice(u, len(u))]) for _ in range(5000)]; base = np.array([kap(y[i], k[i]) for i in BS])
    for n, p in RU.items(): q = np.array([kap(y[i], p[i]) for i in BS]); d = q - base; g = pd.DataFrame(dict(m=K.m, y=y, p=p)).groupby("m").mean(); print("OUT %-11s kappa %.3f (%.3f to %.3f) minus K %+.3f (%+.3f to %+.3f) hit %.2f false %.2f share %.2f; mountains: bias %+.3f, rank correlation %.2f" % (n, kap(y, p), *np.nanquantile(q, [.025, .975]), kap(y, p) - kap(y, k), *np.nanquantile(d, [.025, .975]), p[y == 1].mean(), 1 - y[p].mean() if p.any() else np.nan, p.mean(), (g.p - g.y).mean(), g.p.corr(g.y, method="spearman")))
    print("OUT AUC airport %.3f MSM %.3f" % (auc(y, K.air), auc(y, K.rh)), "brightness %.3f" % auc(y, K.bright)); K["y"], K["kh"] = y, kh
    print(K.groupby("m").agg(n=("y", "size"), cam=("y", "mean"), K=("sat", lambda v: (v == 1).mean()), B=("air", lambda v: (v >= .5).mean()), air=("air", "mean"), H=("rh", lambda v: (v >= 95).mean()), rh=("rh", "mean")).round(2).to_string()); print(K.groupby("day").agg(n=("y", "size"), cam=("y", "mean"), K=("sat", lambda v: (v == 1).mean()), B=("air", lambda v: (v >= .5).mean()), H=("rh", lambda v: (v >= 95).mean())).round(2).to_string())
    print("OUT table for later work (named summits, classes and model values only)"); print("OUT T " + K[["m", "day", "hour", "state", "sat", "bright", "top", "air", "rh"]].round(2).to_csv(index=False).replace("\n", ";"))


if __name__ == "__main__": dict(fetch=fetch, score=score)[sys.argv[1]]()
