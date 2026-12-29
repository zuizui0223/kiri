"""Airport cloud base against the visibility at two staffed mountain stations of Kyushu, many years (docs/CONTACT_CAMERA_PLAN.md, second check). fetch | score. Aggregates only."""
import io, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ST = {"阿蘇山": 47821, "雲仙岳": 47818}; AP = ("RJFT", "RJFU", "RJFS", "RJFF", "RJFO", "RJFM", "RJFK", "RJFR"); Y0, Y1 = 2001, 2025
U = "https://noaa-global-hourly-pds.s3.amazonaws.com"


def isd(a):
    import requests
    y, s = a
    for k in range(4):
        try:
            r = requests.get(f"{U}/{y}/{s}099999.csv", timeout=120)
            if r.status_code in (403, 404): return None
            r.raise_for_status(); break
        except Exception as e: err = e; time.sleep(3 * (k + 1))  # noqa: BLE001
    else: print("OUT FAIL", y, s, str(err)[:80]); return None
    d = pd.read_csv(io.StringIO(r.text), dtype=str, low_memory=False, usecols=lambda c: c in ("STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "VIS", "MW1", "AW1", "AU1", "TMP", "DEW")); d["s"] = s; return d


def fetch():
    import requests
    Path("ch").mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as ex: D = [x for x in ex.map(isd, [(y, s) for s in ST.values() for y in range(Y0, Y1 + 1)]) if x is not None]
    d = pd.concat(D, ignore_index=True); d["t"] = pd.to_datetime(d.DATE); v = d.VIS.str.split(",", expand=True); d["vis"] = pd.to_numeric(v[0], errors="coerce"); d.loc[(d.vis >= 999999) | ~v[1].isin(["0", "1", "4", "5", "9"]), "vis"] = np.nan; d.to_pickle("ch/hill.pkl")
    for n, s in ST.items(): g = d[(d.s == s) & d.vis.notna()]; print("OUT", n, "elevation", g.ELEVATION.mode().tolist(), "reports with visibility", len(g), "types", g.REPORT_TYPE.value_counts().to_dict(), "by year", g.groupby(g.t.dt.year).size().to_dict())
    H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation")) for f in r.json()["features"]]); S[S.station.isin(AP)].to_pickle("ch/st.pkl"); A = []
    for s in AP:
        for y in range(Y0, Y1 + 1, 5):
            p = [("station", s), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4", "vsby")], ("year1", y), ("month1", 1), ("day1", 1), ("year2", min(y + 5, Y1 + 1)), ("month2", 1), ("day2", 1), ("tz", "UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
            for k in range(6):
                try: r = requests.get(H[k % 2] + "/cgi-bin/request/asos.py", params=p, timeout=400); r.raise_for_status(); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str); break
                except Exception as x: print("OUT retry", s, y, str(x)[:80], flush=True); time.sleep(20 * (k + 1))  # noqa: BLE001
            else: continue
            if len(a): a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.t.dt.hour.isin([0, 3, 6, 12, 18, 23, 2, 5, 11, 17])]; A.append(a)
            time.sleep(3)
    a = pd.concat(A, ignore_index=True); a.to_pickle("ch/metar.pkl"); print("OUT airport reports", len(a), a.groupby("station").t.agg(["size", "min", "max"]).to_string())


def base(a, cov=3.5):
    clr = a.metar.str.contains(r"\b(?:CAVOK|SKC|NCD|CLR|NSC)\b", na=False); b = np.full(len(a), np.nan); any_ = clr.to_numpy().copy()
    for i in range(1, 5): c = a[f"skyc{i}"].map(dict(FEW=1.5, SCT=3.5, BKN=6, OVC=8, VV=8)); h = pd.to_numeric(a[f"skyl{i}"], errors="coerce") * .3048; any_ |= c.notna().to_numpy(); b = np.fmin(b, np.where((c >= cov) & h.notna(), h, np.nan))
    return np.where(any_, np.where(np.isfinite(b), b, 1e5), np.nan)


def kap(y, p): a = (y == p).mean(); e = y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean()); return (a - e) / (1 - e) if e < 1 else np.nan


def score():
    d, a, S = pd.read_pickle("ch/hill.pkl"), pd.read_pickle("ch/metar.pkl"), pd.read_pickle("ch/st.pkl").set_index("station"); a["b"] = base(a); a = a[a.b.notna()]; a["hr"] = (a.t + pd.Timedelta("30min")).dt.floor("h"); a["g"] = (a.t - a.hr).abs(); a = a.sort_values("g").drop_duplicates(["station", "hr"]); a["base"] = a.b + a.station.map(pd.to_numeric(S.elev, errors="coerce")).fillna(0); W = a.pivot(index="hr", columns="station", values="base"); rng = np.random.default_rng(0); ok = []
    for n, s in ST.items():
        g = d[(d.s == s) & d.vis.notna() & (d.t.dt.minute == 0)].drop_duplicates("t").set_index("t"); la, lo, z = float(g.LATITUDE.iloc[-1]), float(g.LONGITUDE.iloc[-1]), float(g.ELEVATION.astype(float).median()); q = np.hypot((S.lat - la) * 111.2, (S.lon - lo) * 111.2 * np.cos(np.radians(la))); q = q[q <= 120]; w = (1 / np.maximum(q, 5) ** 2).reindex(W.columns).fillna(0); print("OUT", n, "elevation %.0f m, airports" % z, q.round(0).sort_values().to_dict()); X = W[w > 0] if False else W; V = X.notna().mul(w, axis=1); p = (X.le(z).mul(w, axis=1).sum(axis=1) / V.sum(axis=1)).where(V.sum(axis=1) > .5 * w.sum()); k = g.join(p.rename("p"), how="inner").dropna(subset=["p"]); k["y"], k["b"] = (k.vis < 1000).astype(int), (k.p >= .5).astype(int); k["h"] = (k.index.hour + 9) % 24; k["mo"] = (k.index + pd.Timedelta("9h")).month; k["warm"] = k.mo.between(5, 10); k["day"] = (k.index + pd.Timedelta("9h")).normalize()
        for nm, m in (("warm daytime", k.warm & k.h.isin([9, 12, 15])), ("cold daytime", ~k.warm & k.h.isin([9, 12, 15])), ("9h", k.h == 9), ("12h", k.h == 12), ("15h", k.h == 15), ("21h", k.h == 21), ("3h", k.h == 3)):
            x = k[m]
            if len(x) < 100: print("OUT  ", n, nm, "n", len(x)); continue
            D = x.day.dt.to_period("M"); u = D.unique(); ix = {c: np.flatnonzero(D == c) for c in u}; y, b = x.y.to_numpy(), x.b.to_numpy(); K = [kap(y[i], b[i]) for i in (np.concatenate([ix[c] for c in rng.choice(u, len(u))]) for _ in range(500))]; print("OUT  ", n, nm, "n", len(x), "fog %.3f rule %.3f" % (y.mean(), b.mean()), "kappa %.3f (%.3f to %.3f)" % (kap(y, b), *np.quantile(K, [.025, .975])), "hit %.2f false %.2f" % (b[y == 1].mean(), 1 - y[b == 1].mean() if b.any() else np.nan), "fog by share of airports", x.groupby(pd.cut(x.p, [-.01, .1, .3, .5, .7, .9, 1])).y.agg(["size", "mean"]).round(2).values.tolist())
            if "daytime" in nm: ok.append(kap(y, b) >= .4)
        x = k[k.h.isin([9, 12, 15])]; f = x.groupby(["mo", "h"])[["y", "b"]].mean(); r, bi = float(f.y.corr(f.b)), float((f.b - f.y).mean()); ok += [r >= .8, abs(bi) <= .1]; fm = x.groupby("mo")[["y", "b"]].mean(); print("OUT  ", n, "month x hour correlation %.2f bias %+.3f; by month correlation %.2f" % (r, bi, fm.y.corr(fm.b)), "years", k.index.year.min(), k.index.year.max()); yr = x.groupby(x.index.year)[["y", "b"]].mean(); print("OUT  ", n, "year to year correlation %.2f" % yr.y.corr(yr.b))
    print("OUT gate", ok, all(ok))


if __name__ == "__main__": dict(fetch=fetch, score=score)[sys.argv[1]]()
