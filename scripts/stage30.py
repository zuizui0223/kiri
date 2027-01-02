"""Stage 30 (docs/REALFOG30_PLAN.md): cloud height reported by airports and humidity from weather balloons, added to RealFog v1.1; photographs are not used. inventory | metar | sonde | test"""
import glob, io, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]; H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); IG = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/"  # noqa: E731
km = lambda la, lo, a, b: np.hypot((a - la) * 111.2, (b - lo) * 111.3 * np.cos(np.radians(la)))  # noqa: E731


def truth():
    """Mountain stations with visibility: fog (below 1 km, no snow), time, and the prediction of v1.1's formula with that mountain left out."""
    S = pd.concat([pd.read_pickle(G1(f"{a}/**/st.pkl")).assign(src=a) for a in ("p3s", "p5", "p6") if glob.glob(f"{a}/**/st.pkl", recursive=True)]); S["s"] = S.s.astype(str); S = S.drop_duplicates("s"); P = pd.read_pickle(G1("f6/**/any_pred.pkl")); P["s"] = P.s.astype(str); return S, P


def inventory():
    import requests
    S, P = truth(); print("OUT stations", len(S), S.src.value_counts().to_dict(), "| prediction columns", list(P.columns), len(P)); N = pd.read_pickle(G1("t5/**/new.pkl")); print("OUT t5", list(N.columns), len(N)); A = []
    for c in ("JP", "KR", "CN", "TW", "HK"):
        r = requests.get(f"{H[0]}/geojson/network/{c}__ASOS.geojson", timeout=90)
        if r.ok: A += [dict(ap=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation"), c=c, beg=str(f["properties"].get("archive_begin"))[:10]) for f in r.json()["features"]]
        else: print("OUT network", c, r.status_code)
        time.sleep(1)
    A = pd.DataFrame(A).drop_duplicates("ap"); print("OUT airports", A.c.value_counts().to_dict()); r = requests.get(IG + "doc/igra2-station-list.txt", timeout=120).text; B = pd.DataFrame([dict(id=l[:11], lat=float(l[12:20]), lon=float(l[21:30]), elev=float(l[31:37]), name=l[41:71].strip(), y0=int(l[72:76]), y1=int(l[77:81]), n=int(l[82:88])) for l in r.splitlines() if l[12:20].strip() and l[21:30].strip() and l[31:37].strip() and l[82:88].strip()]); B = B[(B.y1 >= 1990) & B.lat.between(15, 50) & B.lon.between(95, 150) & (B.n > 3000)]; print("OUT sondes in the region", len(B)); o = []
    P["y"] = P["any"]; n = P.groupby("s").agg(n=("y", "size"), fog=("y", "mean"), pred=("p0", "mean"), a=("t", "min"), b=("t", "max")).reset_index().merge(S[["s", "name", "CTRY", "e", "lat", "lon", "src"]], on="s", how="left")
    for _, x in n.iterrows():
        d = km(x.lat, x.lon, A.lat.to_numpy(), A.lon.to_numpy()); q = km(x.lat, x.lon, B.lat.to_numpy(), B.lon.to_numpy()); k = d <= 120; i = np.argmin(q); o.append(dict(name=str(x["name"])[:16], c=x.CTRY, e=x.e, n=x.n, fog=100 * x.fog, pred=100 * x.pred, years=f"{str(x.a)[:4]}-{str(x.b)[:4]}", airports=int(k.sum()), nearest=round(d.min()), ids=" ".join(A.ap[np.argsort(d)[:4]]) if k.any() else "", sonde=B.name.iloc[i][:12], sonde_km=round(q[i])))
    T = pd.DataFrame(o).sort_values("fog", ascending=False); print(T.round(1).to_string(index=False)); Path("inv").mkdir(exist_ok=True); A.to_pickle("inv/ap.pkl"); B.to_pickle("inv/sonde.pkl")


KY = ("47821099999", "47818099999", "47800099999", "477800")


def need():
    """Mountain stations with fog (3 % or more) and the three of Kyushu."""
    S, P = truth(); n = P.groupby("s")["any"].mean(); ky = S[S.name.astype(str).str.contains("ASOSAN|UNZENDAKE|SEFURI")].s; k = set(n.index[n >= .03]) | set(ky); return S[S.s.isin(k)].reset_index(drop=True), P[P.s.isin(k)].copy()


def kyobs():
    """Aso and Unzen: visibility and the prediction of the formula learned without Kyushu."""
    N = pd.read_pickle(G1("t5/**/new.pkl")); N["s"] = N.s.astype(str); return N


def sonde():
    """IGRA 2 soundings near the mountains at 00 and 12 UTC: humidity and lifted condensation level on fixed heights."""
    import requests, zipfile
    S, P = need(); B = pd.read_pickle(G1("inv/**/sonde.pkl")).reset_index(drop=True); ids = set()
    for _, x in S.iterrows(): d = km(x.lat, x.lon, B.lat.to_numpy(), B.lon.to_numpy()); ids |= set(B.id[np.argsort(d)[:4]][np.sort(d)[:4] <= 200])
    ids |= {"JAM00047827", "JAM00047807", "JAM00047909"}; print("OUT balloon stations", len(ids)); Z = np.arange(0, 5001, 50.); Path("so").mkdir(exist_ok=True)
    for c in sorted(ids):
        r = None
        for k in range(4):
            try: r = requests.get(IG + f"access/data-por/{c}-data.txt.zip", timeout=300); break
            except Exception: time.sleep(10 * (k + 1))  # noqa: BLE001
        if r is None or not r.ok: print("OUT no file", c, None if r is None else r.status_code); continue
        L = zipfile.ZipFile(io.BytesIO(r.content)); L = L.read(L.namelist()[0]).decode("latin1").split("\n"); i, T, R, C = 0, [], [], []
        while i < len(L) and L[i][:1] == "#":
            h = L[i]; n = int(h[32:36]); b = L[i + 1:i + 1 + n]; i += n + 1; y = int(h[13:17]); hr = int(h[24:26])
            if y < 1979 or hr not in (0, 11, 12, 23): continue
            z, t, rh = [], [], []
            for l in b:
                p_, g, tt, u, dd = int(l[9:15]), int(l[16:21]), int(l[22:27]), int(l[28:33]), int(l[34:39])
                if tt < -8000 or p_ < 50000: continue
                T_ = tt / 10
                if u >= 0: q = u / 10
                elif dd >= 0: Td = T_ - dd / 10; q = 100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T_ / (243.04 + T_))
                else: continue
                z.append(g if g > -8000 else np.nan); t.append((T_, p_ / 100)); rh.append(q)
            if len(z) < 4: continue
            z = np.array(z, float); t = np.array(t); rh = np.array(rh); o = np.argsort(-t[:, 1]); z, t, rh = z[o], t[o], rh[o]; k = np.flatnonzero(np.isfinite(z))
            if not len(k): continue
            tv = t[:, 0] + 273.15; zz = np.empty(len(z)); zz[k[0]] = z[k[0]]                          # hypsometric heights where the report gives none
            for j in range(k[0] + 1, len(z)): zz[j] = z[j] if np.isfinite(z[j]) else zz[j - 1] + 29.27 * .5 * (tv[j] + tv[j - 1]) * np.log(t[j - 1, 1] / t[j, 1])
            for j in range(k[0] - 1, -1, -1): zz[j] = zz[j + 1] - 29.27 * .5 * (tv[j] + tv[j + 1]) * np.log(t[j, 1] / t[j + 1, 1])
            o = np.argsort(zz, kind="stable"); zz, rh_, t_ = zz[o], rh[o], t[o, 0]
            if zz[-1] < 2500: continue
            q = np.interp(Z, zz, rh_); q[Z < zz[0] - 60] = np.nan; gap = np.diff(zz); w = np.searchsorted(zz, Z).clip(1, len(zz) - 1) - 1; q[(gap[w] > 1600)] = np.nan; u0, T0 = max(rh_[0], 1), t_[0]; a = np.log(u0 / 100) + 17.625 * T0 / (243.04 + T0); Td = 243.04 * a / (17.625 - a)
            T.append(pd.Timestamp(y, int(h[18:20]), int(h[21:23])) + pd.Timedelta(hours=24 if hr == 23 else 12 if hr == 11 else hr)); R.append(q.astype(np.float32)); C.append(zz[0] + 125 * (T0 - Td))
        np.savez_compressed(f"so/{c}.npz", t=np.array([v.value for v in T]), rh=np.array(R, np.float32), lcl=np.array(C, np.float32), z=Z); print("OUT", c, len(T), str(min(T))[:10] if T else "", str(max(T))[:10] if T else "", "levels below 3 km with humidity %.2f" % np.isfinite(np.array(R)[:, 2:60]).mean() if T else "", flush=True); time.sleep(1)


def metar():
    """Airport reports around the mountains at the hours of the visibility reports."""
    import requests
    S, P = need(); A = pd.read_pickle(G1("inv/**/ap.pkl")).reset_index(drop=True); P["y"] = P.t.dt.year; J = {}
    for _, x in S.iterrows():
        if x.s in set(S[S.name.astype(str).str.contains("ASOSAN|UNZENDAKE|SEFURI")].s): continue
        d = km(x.lat, x.lon, A.lat.to_numpy(), A.lon.to_numpy()); k = np.argsort(d)[:5]; k = k[d[k] <= 120]; ys = sorted(set(P.y[P.s == x.s]) & set(range(1998, 2026)))
        for a in A.ap.iloc[k]: J.setdefault(a, set()).update(ys)
    print("OUT airports", len(J), "airport-years", sum(map(len, J.values()))); Path("ap").mkdir(exist_ok=True); O = []; W = set(P.t.dt.hour.unique())
    for a, ys in sorted(J.items()):
        ys = sorted(ys); runs = []
        for y in ys:
            if runs and y == runs[-1][1] + 1 and y - runs[-1][0] < 4: runs[-1][1] = y
            else: runs.append([y, y])
        for y0, y1 in runs:
            p = [("station", a), *[("data", f) for f in ("metar", "tmpf", "dwpf", "wxcodes", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4")], ("year1", y0), ("month1", 1), ("day1", 1), ("year2", y1 + 1), ("month2", 1), ("day2", 1), ("tz", "UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
            for k in range(5):
                try: r = requests.get(H[k % 2] + "/cgi-bin/request/asos.py", params=p, timeout=400); r.raise_for_status(); q = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str); break
                except Exception as e: print("OUT retry", a, y0, str(e)[:70], flush=True); time.sleep(20 * (k + 1)); q = None  # noqa: BLE001
            if q is not None and len(q): q["t"] = pd.to_datetime(q.valid, errors="coerce"); h = (q.t + pd.Timedelta("30min")).dt.floor("h"); q["hr"] = h; q = q[h.dt.hour.isin(W)]; q["g"] = (q.t - q.hr).abs(); O.append(q.sort_values("g").drop_duplicates(["station", "hr"]))
            time.sleep(3)
        if O: print("OUT", a, runs, sum(len(x) for x in O), flush=True)
    pd.concat(O, ignore_index=True).to_pickle("ap/metar.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
