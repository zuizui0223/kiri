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


def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def balloon(P, S):
    """Five humidity variables at the height of each mountain from the nearest two balloons (200 km) that flew within an hour."""
    B = pd.read_pickle(G1("inv/**/sonde.pkl")).reset_index(drop=True); F = {Path(f).stem: np.load(f) for f in glob.glob("so/**/*.npz", recursive=True)}; B = B[B.id.isin(F)].reset_index(drop=True); X = np.full((len(P), 5), np.nan); at = dict(zip(S.s, zip(S.lat, S.lon, S.e))); D = np.full(len(P), np.nan)
    for s, ix in P.groupby("s").indices.items():
        la, lo, z = at[s]; d = km(la, lo, B.lat.to_numpy(), B.lon.to_numpy()); k = np.argsort(d)[:4]; k = k[d[k] <= 200]; T = P.t.to_numpy()[ix].astype("datetime64[ns]").astype(np.int64); use, w, x, far = np.zeros(len(ix)), np.zeros(len(ix)), np.zeros((len(ix), 5)), np.zeros(len(ix))
        for j in k:
            f = F[B.id[j]]; t = f["t"].astype(np.int64); o = np.argsort(t, kind="stable"); t = t[o]; R, L, Z = f["rh"][o], f["lcl"][o], f["z"]
            if not len(t): continue
            a = np.clip(np.searchsorted(t, T), 0, len(t) - 1); b = np.maximum(a - 1, 0); a = np.where(abs(t[b] - T) < abs(t[a] - T), b, a); hit = (abs(t[a] - T) <= 3.6e12) & (use < 2); q = R[a]; lev = lambda h: q[:, int(np.clip(round(h / 50), 0, len(Z) - 1))]; near = q[:, (Z >= z - 225) & (Z <= z + 225)]; v = np.c_[lev(z), lev(z - 300), lev(z + 500), np.where(np.isfinite(near).all(1), near.max(1), np.nan), np.clip((z - L[a]) / 1000, -3, 3)]; hit &= np.isfinite(v).all(1); g = 1 / max(d[j], 5) ** 2; x[hit] += g * v[hit]; w[hit] += g; far[hit] = np.where(use[hit] == 0, d[j], far[hit]); use += hit  # noqa: E731
        ok = w > 0; X[ix[ok]] = x[ok] / w[ok, None]; D[ix[ok]] = far[ok]
    return X, D


def airport(P, S):
    """Five variables of cloud height reported by the nearest five airports (120 km), as in scripts/incloud.py."""
    import incloud as ic
    A = pd.read_pickle(G1("inv/**/ap.pkl")).rename(columns={"ap": "station"}); A["elev"] = pd.to_numeric(A.elev, errors="coerce"); A["elev"] = A.station.map(ic.ELEV).fillna(A.elev).fillna(0); a = pd.concat([pd.read_pickle(f) for f in (G1("ap/**/metar.pkl"), G1("ch/**/metar.pkl"))], ignore_index=True); a = a[a.station.isin(A.station) & a.metar.notna()].reset_index(drop=True); X = np.full((len(P), 5), np.nan)
    for s, ix in P.groupby("s").indices.items():
        x = S[S.s == s].iloc[0]; d = km(x.lat, x.lon, A.lat.to_numpy(), A.lon.to_numpy()); k = np.argsort(d)[:5]; k = k[d[k] <= 120]; N = A.iloc[k]; b = a[a.station.isin(N.station)].reset_index(drop=True)
        if not len(b): continue
        O = ic.tables(b, N, P.t.to_numpy()[ix])
        if O: X[ix] = ic.feats(O, ic.weights(N, x.lat, x.lon), float(x.e))[0]
    return X


def test():
    """Stage 30: does the formula get better when balloons (S) or airports (A) are added; every mountain left out in turn."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score as auc
    S, P = need(); P = P.reset_index(drop=True); P["t"] = pd.to_datetime(P.t).astype("datetime64[ns]"); j = P.t + pd.Timedelta("9h"); P["h"], P["half"] = j.dt.hour, j.dt.month.between(5, 10).astype(int); P["y"] = (P["any"] > 0).astype(int); nm = dict(zip(S.s, S.name.astype(str))); KYU = set(S[S.name.astype(str).str.contains("ASOSAN|UNZENDAKE|SEFURI")].s); JA = set(S[(S.CTRY == "JA")].s) - KYU; fit_ = lambda X, y, w: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000)).fit(X, y, logisticregression__sample_weight=w / w.mean()); XS, D = balloon(P, S); XA = airport(P, S) if glob.glob("ap/**/metar.pkl", recursive=True) else None; print("OUT nearest balloon km, median", np.nanmedian(D)); ok = {}; Path("o30").mkdir(exist_ok=True)  # noqa: E731
    for tag, X in (("S balloons", XS), ("A airports", XA), ("S+A", None if XA is None else np.c_[XS, XA])):
        if X is None: print("OUT", tag, "airports not read yet"); continue
        g = np.isfinite(X).all(1); Q = P[g].reset_index(drop=True); X = np.c_[logit(Q.p0.to_numpy()), X[g]]; n = Q.groupby(["s", "half"]).y.transform("size"); Q["w"] = 1 / n; keep = n >= 40; X, Q = X[keep], Q[keep].reset_index(drop=True); M = [s for s in Q.s.unique() if s not in KYU]; print("OUT ====", tag, "rows", len(Q), "stations", len(M), "+ Kyushu", sorted(nm[s] for s in Q.s.unique() if s in KYU))
        if len(M) < 8: print("OUT fewer than 8 foggy stations: not judged"); ok[tag] = None; continue
        y, w = Q.y.to_numpy(), Q.w.to_numpy(); b, p = np.full(len(Q), np.nan), np.full(len(Q), np.nan)
        for s in M:
            tr = (Q.s != s).to_numpy() & ~Q.s.isin(KYU).to_numpy(); te = (Q.s == s).to_numpy()
            b[te] = fit_(X[tr, :1], y[tr], w[tr]).predict_proba(X[te, :1])[:, 1]; p[te] = fit_(X[tr], y[tr], w[tr]).predict_proba(X[te])[:, 1]
        tr = ~Q.s.isin(KYU).to_numpy(); m0, m1 = fit_(X[tr, :1], y[tr], w[tr]), fit_(X[tr], y[tr], w[tr]); te = ~tr
        if te.any(): b[te], p[te] = m0.predict_proba(X[te, :1])[:, 1], m1.predict_proba(X[te])[:, 1]
        Q["b"], Q["p"] = b, p; r = Q[tr].groupby(["s", "half"])[["y", "b", "p"]].mean(); e0, e1 = 100 * (r.b - r.y).abs(), 100 * (r.p - r.y).abs(); a = pd.DataFrame([dict(s=nm[s][:18], n=len(x), obs=100 * x.y.mean(), B0=100 * x.b.mean(), new=100 * x.p.mean(), auc0=auc(x.y, x.b), auc1=auc(x.y, x.p)) for s, x in Q[tr].groupby("s") if 0 < x.y.sum() < len(x)]); print(a.round(3).to_string(index=False)); N1 = e1.mean() <= .85 * e0.mean(); N2 = a.auc1.mean() - a.auc0.mean() >= .005; rng = np.random.default_rng(0); u = r.reset_index(); u["d"] = (e1 - e0).to_numpy(); c = u.groupby("s").d.mean().to_numpy(); bs = [rng.choice(c, len(c)).mean() for _ in range(2000)]
        print("OUT N1 error of station x half-year %.2f -> %.2f points (ratio %.2f), change %.2f (%.2f to %.2f)" % (e0.mean(), e1.mean(), e1.mean() / e0.mean(), c.mean(), *np.quantile(bs, [.025, .975])), bool(N1)); print("OUT N2 AUC %.4f -> %.4f" % (a.auc0.mean(), a.auc1.mean()), bool(N2)); print("OUT coefficients (standardised)", m1[-1].coef_[0].round(2).tolist())
        from scipy.optimize import brentq
        q = Q.s.isin(JA).to_numpy() & tr; sh = {}
        for c_ in ("b", "p"): L = logit(Q[c_].to_numpy()); sh[c_] = brentq(lambda v: np.average(1 / (1 + np.exp(-L[q] - v)), weights=w[q]) - np.average(y[q], weights=w[q]), -8, 8) if q.any() and y[q].any() else 0.; Q[c_ + "k"] = 1 / (1 + np.exp(-L - sh[c_]))
        print("OUT level from Japanese stations outside Kyushu", sorted({nm[s][:14] for s in Q.s[q]}), {k: round(v, 2) for k, v in sh.items()}); N3 = []
        for s in sorted(KYU):
            x = Q[Q.s == s]
            if len(x) < 100: print("OUT  ", nm[s], "rows", len(x)); continue
            f = x.groupby(["half", "h"]).agg(n=("y", "size"), y=("y", "mean"), b=("bk", "mean"), p=("pk", "mean")); f = f[f.n >= 30]; ll = lambda v: float(-(x.y * np.log(v) + (1 - x.y) * np.log(1 - v)).mean()); E0, E1 = 100 * (f.b - f.y).abs().mean(), 100 * (f.p - f.y).abs().mean(); print("OUT N3", nm[s], "rows", len(x), str(x.t.min())[:4], str(x.t.max())[:4], "error by half-year x hour %.2f -> %.2f" % (E0, E1), "log loss %.4f -> %.4f" % (ll(x.bk), ll(x.pk)), "AUC %.3f -> %.3f" % ((auc(x.y, x.bk), auc(x.y, x.pk)) if 0 < x.y.sum() < len(x) else (np.nan,) * 2)); print((100 * f[["y", "b", "p"]]).round(1).assign(n=f.n).to_string())  # noqa: E731
            if "SEFURI" not in nm[s]: N3.append(E1 <= E0 + .5 and ll(x.pk) < ll(x.bk))
        ok[tag] = dict(N1=bool(N1), N2=bool(N2), N3=bool(N3) and all(N3)); Q.drop(columns=["lat", "lon"], errors="ignore").to_pickle(f"o30/{tag[0]}{len(tag)}.pkl")
    print("OUT judged", ok)


def eracheck():
    """Balloons of Kagoshima and Fukuoka against ERA5 at the same hours (those the 1991-2020 map was made from): share of high humidity by height, half-year, hour, period. ERA5 uses these balloons, so this is no independent test."""
    import xarray as xr, realfog6 as r6
    from concurrent.futures import ThreadPoolExecutor
    B = pd.read_pickle(G1("inv/**/sonde.pkl")).set_index("id"); T = [t for t in r6.mapslots() if t.hour in (0, 12)]; T = sorted(set(T)); print("OUT hours", len(T), T[0], T[-1]); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; L = ds.level.values.astype(float); k = np.flatnonzero(L >= 600); C = {"Kagoshima": "JAM00047827", "Fukuoka": "JAM00047807"}; Z = np.array([600, 900, 1200, 1500, 1900, 2500.]); at = {}
    for n, c in C.items(): y, x = (la[0] - B.lat[c]) * 4, (B.lon[c] - lo[0]) * 4; at[n] = (int(y), int(x), y % 1, x % 1)
    def rd(a):
        t, v = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values[k], np.float32); return {n: (q[:, i, j] * (1 - fy) * (1 - fx) + q[:, i, j + 1] * (1 - fy) * fx + q[:, i + 1, j] * fy * (1 - fx) + q[:, i + 1, j + 1] * fy * fx) for n, (i, j, fy, fx) in at.items()}
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT fail", t, v, str(err)[:60]); return None
    V = ("specific_humidity", "temperature", "geopotential"); R = []
    with ThreadPoolExecutor(6) as ex: O = list(ex.map(rd, [(t, v) for t in T for v in V]))
    for n, c in C.items():
        f = np.load(next(iter(glob.glob(f"so/**/{c}.npz", recursive=True)))); tt = f["t"].astype(np.int64); rh = f["rh"]; zz = f["z"]
        for a, t in enumerate(T):
            q, te, g = O[3 * a:3 * a + 3]; i = np.argmin(abs(tt - pd.Timestamp(t).value))
            if q is None or te is None or g is None or abs(tt[i] - pd.Timestamp(t).value) > 3.6e12: continue
            e = q[n] * L[k] / (.622 + .378 * q[n]); es = 6.112 * np.exp(17.62 * (te[n] - 273.15) / (243.12 + te[n] - 273.15)); h = 100 * e / es; zg = g[n] / 9.80665; o = np.argsort(zg); R += [dict(n=n, t=t, z=z, era=float(np.interp(z, zg[o], h[o])), son=float(rh[i][int(z / 50)])) for z in Z]
    R = pd.DataFrame(R).dropna(); R["jst"] = (R.t + pd.Timedelta("9h")).dt.hour; R["half"] = np.where((R.t + pd.Timedelta("9h")).dt.month.between(5, 10), "May-Oct", "Nov-Apr"); R["era_"] = pd.cut(R.t.dt.year, [1990, 2000, 2010, 2020], labels=["1991-2000", "2001-2010", "2011-2020"]).astype(str); Path("o30e").mkdir(exist_ok=True); R.to_pickle("o30e/era.pkl")
    for th in (90, 95): R[f"e{th}"], R[f"s{th}"] = 100 * (R.era >= th), 100 * (R.son >= th)
    for by in (["n", "z"], ["n", "half", "jst", "z"], ["n", "era_", "z"]): print("OUT", by); print(R.groupby(by).agg(hours=("t", "size"), balloon=("son", "mean"), era5=("era", "mean"), b90=("s90", "mean"), e90=("e90", "mean"), b95=("s95", "mean"), e95=("e95", "mean")).round(1).to_string())


def takapos():
    """Position of the forest office from its public address (GSI address search), with the elevation there; only the elevation is printed."""
    import requests
    for q in ("鹿児島県垂水市海潟3237", "垂水市海潟3237", "鹿児島大学農学部附属高隈演習林"):
        r = requests.get("https://msearch.gsi.go.jp/address-search/AddressSearch", params=dict(q=q), timeout=60).json(); time.sleep(1)
        for f in r[:8]:
            lo, la = f["geometry"]["coordinates"]; e = requests.get("https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php", params=dict(lon=lo, lat=la, outtype="JSON"), timeout=60).json().get("elevation"); time.sleep(1); print("OUT address", q, "->", f["properties"].get("title"), "elevation", e)
            if isinstance(e, (int, float)) and abs(e - 542) <= 60: return la, lo, 542.
    raise SystemExit("position not found")


def points(part, n):
    """v1.1 (frozen) at the Takakuma forest at 9 h of every day with an observation; the code of realfog6.natmap for a few pixels."""
    import joblib, realfog as r, realfog_fit2 as r2, realfog6 as r6, xarray as xr
    from concurrent.futures import ThreadPoolExecutor
    TAKA = takapos(); D = pd.read_pickle(G1("fo/**/days.pkl")); D = D[D.y >= 2011]; T = sorted(pd.to_datetime(dict(year=D.y, month=D.m, day=D.d)))[int(part)::int(n)]; G = pd.read_pickle(G1("land/**/jp.pkl")); d = km(TAKA[0], TAKA[1], G.la.to_numpy(), G.lo.to_numpy()); k = np.flatnonzero(d <= 2.5); k = k[np.argsort(abs(G.z.to_numpy()[k] - TAKA[2]) + 40 * d[k])[:6]]; G = G.iloc[k].reset_index(drop=True)
    if int(part) == 0: print("OUT pixels: height", G.z.round(0).tolist(), "distance km", d[k].round(1).tolist())
    M, Q = joblib.load("frozen/models.joblib"), joblib.load("frozen/dry.joblib"); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo_ = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lo_[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; z = G.z.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(np.float32); off = r6.ramp(z, "c").astype(np.float32); V = [*((k_, v, 0) for k_, v in r.SL.items()), *((k_, v, 1) for k_, v in r.PL.items())]; O = []
    def rd(a):
        t, (k_, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); q = q[lv] if pl else q; q = np.nan_to_num(q, nan=9e3) if k_ == "cbh" else q; return (q[..., i, j] * (1 - fy) * (1 - fx) + q[..., i, j + 1] * (1 - fy) * fx + q[..., i + 1, j] * fy * (1 - fx) + q[..., i + 1, j + 1] * fy * fx).astype(np.float32)
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT fail", t, k_, str(err)[:60]); return None
    with ThreadPoolExecutor(8) as ex:
        for c, t in enumerate(T):
            R = list(ex.map(rd, [(t, v) for v in V]))
            if any(q is None for q in R): continue
            Y = {"e_" + k_: (q.T if pl else q) for (k_, _, pl), q in zip(V, R)}; f = r2.era(Y, z); P = pd.DataFrame({k_: np.asarray(v, np.float32) for k_, v in f.items()}); P["elev"], P["above"], P["pos"] = G.elev.to_numpy(), G.above.to_numpy(), G.pos.to_numpy(); P["lift"], P["rise"] = r2.wind(P.u.to_numpy(float), P.v.to_numpy(float), K[:, :16], K[:, 16], K[:, 17], z); p1, p2 = r2.ens(M, P), r2.ens(Q, P); g = r6.si(r6.lo(p1) + off); O += [dict(t=t, pix=a, z=z[a], raw=float(p1[a]), fog=float(g[a]), dry=float(min(p2[a], g[a]))) for a in range(len(G))]
            if c % 50 == 0: print("TIME", c, len(T), flush=True)
    Path("tk").mkdir(exist_ok=True); pd.DataFrame(O).to_pickle(f"tk/tk{int(part):02d}.pkl"); print("OUT part", part, "days", len(O) // max(len(G), 1), "of", len(T))


def taka():
    """T1 to T3 of the plan."""
    from sklearn.metrics import roc_auc_score as auc
    D = pd.read_pickle(G1("fo/**/days.pkl")); D = D[D.y >= 2011]; D["t"] = pd.to_datetime(dict(year=D.y, month=D.m, day=D.d)); n = D.groupby(["y", "m"]).d.transform("size"); D = D[n >= 28]; D["f"] = D.w.isin(["◉", "霧"]).astype(int); D["r"] = (D.w == "●").astype(int); P = pd.concat([pd.read_pickle(f) for f in glob.glob("tk/**/tk*.pkl", recursive=True)]); print("OUT by pixel\n" + P.groupby("pix").agg(z=("z", "first"), raw=("raw", "mean"), fog=("fog", "mean"), dry=("dry", "mean")).round(3).to_string()); A = P[P.pix == 0].merge(D[["t", "w", "f", "r", "y", "m"]], on="t"); A["half"] = np.where(A.m.between(5, 10), "May-Oct", "Nov-Apr"); g = A.groupby("half").agg(days=("f", "size"), fog_written=("f", "sum"), share=("f", "mean"), rain=("r", "mean"), dry=("dry", "mean"), fog=("fog", "mean"), raw=("raw", "mean")); print("OUT\n" + (100 * g.assign(days=g.days / 100, fog_written=g.fog_written / 100)).round(1).to_string()); q = A[A.r == 0]; a = auc(q.f, q.dry); a2 = auc(q.f, q.fog); print("OUT T1", ((g.dry - g.share).abs() * 100).round(1).to_dict(), bool(((g.dry - g.share).abs() <= .03).all()), "T2", bool((g.fog <= g.share + g.rain).all()), "T3 AUC %.3f (all fog %.3f)" % (a, a2), a >= .8); print("OUT years\n" + (100 * A.groupby("y")[["f", "r", "dry", "fog"]].mean()).round(1).to_string()); print("OUT mean predicted on days written as: " + str({w: (len(x), round(100 * x.dry.mean(), 1), round(100 * x.fog.mean(), 1)) for w, x in A.groupby("w")})); A.to_pickle("tk/all.pkl")


def road():
    """Closures of the Oita expressway by fog against the published v1.2 map (30c of the plan)."""
    import rasterio, requests
    d = pd.read_pickle(G1("ch/**/hill.pkl")); d = d[d.vis.notna()]; rr = {}
    for n, s in (("Unzen", "47818"), ("Aso", "47821")): v = d[d.s.astype(str).str.startswith(s)].vis; f = v[v < 1000]; print("OUT", n, "reports", len(v), "below 1 km", len(f), "most common values (m)", f.value_counts().head(12).to_dict()); rr[n] = {k: float((f <= k).mean()) for k in (50, 100, 200)}; print("OUT   share of fog at or below 50, 100, 200 m", {k: round(x, 3) for k, x in rr[n].items()})
    r = requests.get("https://msearch.gsi.go.jp/address-search/AddressSearch", params=dict(q="大分県由布市湯布院町塚原"), timeout=60).json(); lo, la = r[0]["geometry"]["coordinates"]; print("OUT address", r[0]["properties"].get("title")); G = pd.read_pickle(G1("land/**/jp.pkl")); q = G[(km(la, lo, G.la, G.lo) <= 4) & G.z.between(600, 760)]; i, j = q.i.to_numpy(int), q.j.to_numpy(int); A = {}
    for h in ("nov-apr", "may-oct"):
        with rasterio.open(G1(f"new/**/RealFog_Japan_v1.2_fog_by_hour_{h}.tif")) as g: a = g.read(); A[h] = a[:, i, j].astype(float) * .01; A[h][a[:, i, j] == 65535] = np.nan
    print("OUT pixels", len(q), "height %.0f" % q.z.mean(), {h: np.nanmean(x, 1).round(1).tolist() for h, x in A.items()}); y = np.nanmean([np.nanmean(x) for x in A.values()]); print("OUT v1.2 year %.1f %% of hours, between pixels %.1f to %.1f" % (y, *np.nanquantile(np.nanmean([x.mean(0) for x in A.values()], 0), [.1, .9]))); print("OUT R1", y >= 3.6, "(closures 2.5 to 3.6 %)"); t = {(n, k): round(87.6 * y * v) for n, x in rr.items() for k, v in x.items()}; print("OUT expected hours of dense fog a year", t, "closures 217 to 314 hours"); print("OUT R2", bool(145 <= t["Unzen", 100] <= 471))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
