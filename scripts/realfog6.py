"""Real fog, sixth stage: rain split that cannot contradict the fog, hours that no fit has used, all stations of Japan, monthly maps (docs/REALFOG6_PLAN.md)."""
import sys, glob, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
G1 = lambda p: glob.glob(p, recursive=True)[0]; YEARS = (1996, 2001, 2005, 2009, 2012, 2015, 2018, 2021); H8 = (0, 3, 6, 9, 12, 15, 18, 21); NEW = (9, 15, 21)  # noqa: E731


def times():
    a = [d + pd.Timedelta(hours=h) for d in pd.date_range("2023-08-01", "2025-08-31", freq="6D") for h in NEW]; b = [d + pd.Timedelta(hours=h) for d in pd.date_range("1979-01-01", "2022-12-31", freq="12D") for h in NEW]; c = [d + pd.Timedelta(hours=h) for y in YEARS for d in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="8D") for h in H8]; return sorted(set(a + b + c))


def prep():
    """Station table (third and fifth stage, and every station of Japan) with terrain, and visibility with rain and snow codes at the sampled times."""
    import io, requests, realfog as r
    from realfog5 import codes
    from mountain_truth import CODIS, codis_block, _val
    c = ["s", "name", "CTRY", "e", "lat", "lon", "zm", "zlo", "zhi"]; T = []
    for a, b, k in (("p2", "p3", "a"), ("p5", "p5", "b")):
        g = pd.read_pickle(G1(a + "/**/st.pkl")); g["s"] = g.s.astype(str); q = np.load(G1(b + "/**/sec.npz")); ix = pd.Series(np.arange(len(q["s"])), index=q["s"]).reindex(g.s).to_numpy(); g[[f"k{i}" for i in range(18)]] = np.c_[q["sec"], q["gx"], q["gy"]][ix]; T.append(g[c + [f"k{i}" for i in range(18)]].assign(src=k))
    U = pd.concat(T).drop_duplicates("s", keep="last"); h = pd.read_csv(io.StringIO(requests.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv", timeout=120).text), dtype=str); h.columns = [v.strip() for v in h.columns]; h["e"], h["la"], h["lo"] = (pd.to_numeric(h[v], errors="coerce") for v in ("ELEV(M)", "LAT", "LON")); h["s"] = h.USAF + h.WBAN; h = h[(h.CTRY == "JA") & h.USAF.str.startswith("47") & (h.END >= "19960601") & (h.BEGIN <= "20210101") & h.la.between(24.5, 45.8) & h.lo.between(122.5, 146.5) & h.e.notna() & (h.e >= 0)].drop_duplicates("s", keep="last"); h = h[~h.s.isin(U.s)].reset_index(drop=True); G = pd.read_pickle(G1("land/**/jp.pkl")); from scipy.spatial import cKDTree
    d, i = cKDTree(np.c_[G.la * 111.2, G.lo * 91]).query(np.c_[h.la * 111.2, h.lo * 91], k=30); dz = abs(G.z.to_numpy()[i] - h.e.to_numpy()[:, None]) + 30 * d; j = i[np.arange(len(h)), np.argmin(dz, 1)]; near = d[np.arange(len(h)), np.argmin(dz, 1)]; ok = near < 4; X = G.iloc[j].reset_index(drop=True); h["lat"], h["lon"], h["zm"], h["zlo"], h["zhi"] = X.la, X.lo, X.zm, np.minimum(X.zlo, h.e), np.maximum(X.zhi, h.e)
    for v in range(18): h[f"k{v}"] = X[f"k{v}"]
    h = h.rename(columns={"STATION NAME": "name"}).assign(src="c")[ok]; print("OUT stations of Japan not used before", len(h)); S = pd.concat([U, h[U.columns]], ignore_index=True); W = set(times()); hrs = lambda x: x[x.t.isin(W) & x.vis.notna()]  # noqa: E731
    def one(a): x = r.isd(a); return None if x is None or not len(x) else hrs(codes(x))[["s", "t", "vis", "snow", "wet"]]
    J = [(y, s) for s in S.s[S.src == "b"] for y in range(1979, 2023)] + [(y, s) for s in S.s[(S.src == "c") | S.s.str.startswith("47")] for y in YEARS] + [(y, s) for s in S.s[(S.src == "a") & (S.s.str.len() > 6)] for y in (2023, 2024, 2025)]; J = sorted(set(J))
    with ThreadPoolExecutor(20) as ex: D = [x for x in ex.map(one, J) if x is not None and len(x)]
    def month(q):
        s, p = q; z = requests.Session(); z.headers.update({"Referer": CODIS + "/StationData", "Origin": CODIS}); return [dict(s=s, t0=v.get("DataTime"), vis=1000 * _val(v, "Visibility", "Instantaneous"), r=_val(v, "Precipitation", "Accumulation")) for v in codis_block(z, s, p.year, p.month, 1)]
    with ThreadPoolExecutor(3) as ex: C = pd.DataFrame([v for x in ex.map(month, [(s, p) for s in r.TW for p in pd.period_range("2023-08", "2025-08", freq="M")]) for v in x])
    C["t"] = pd.to_datetime(C.t0) - pd.Timedelta("8h"); D.append(hrs(C.assign(snow=False, wet=pd.to_numeric(C.r, errors="coerce") > 0))[["s", "t", "vis", "snow", "wet"]]); D = pd.concat(D, ignore_index=True); k = D.groupby(["s", "t"])[["snow", "wet"]].any().reset_index(); D = D.drop_duplicates(["s", "t"])[["s", "t", "vis"]].merge(k, on=["s", "t"]); n = D.groupby("s").size(); S = S[S.s.isin(n.index[n >= 100])].reset_index(drop=True); Path("p6").mkdir(exist_ok=True); S.to_pickle("p6/st.pkl"); D[D.s.isin(S.s)].to_pickle("p6/obs.pkl"); print("OUT stations kept", S.src.value_counts().to_dict(), "reports", len(D)); q = D[~D.snow].merge(S[["s", "e", "src"]], on="s"); q["band"] = pd.cut(q.e, [-1, 200, 600, 5000]); print(q[q.src == "c"].assign(fog=q.vis < 1000).groupby("band").agg(n=("fog", "size"), st=("s", "nunique"), fog=("fog", "mean")).round(4).to_string())


def table():
    """ERA5 variables at the stations of this stage with visibility."""
    import realfog_fit2 as r2
    g = pd.read_pickle(G1("p6/**/st.pkl")); L = [dict(np.load(f)) for f in sorted(glob.glob("e6/**/st_*.npz", recursive=True))]; X = {k: np.concatenate([x[k] for x in L]) for k in L[0] if k != "s"}; assert (L[0]["s"] == g.s.to_numpy()).all(); f = r2.era(X, g.e.to_numpy()[None]); n = len(X["t"]); D = pd.DataFrame({k: np.broadcast_to(v, (n, len(g))).ravel().astype(np.float32) for k, v in f.items()}); D["t"] = np.repeat(X["t"].astype("datetime64[ns]"), len(g)); D["s"] = np.tile(g.s, n); o = pd.read_pickle(G1("p6/**/obs.pkl")); o["t"] = o.t.astype("datetime64[ns]"); D = D.merge(o, on=["s", "t"]); g["elev"] = g.e / 1000; g["above"] = (g.e - g.zm) / 1000; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo).clip(lower=1); D = D.merge(g[["s", "name", "CTRY", "src", "elev", "above", "pos"]], on="s"); ix = pd.Series(np.arange(len(g)), index=g.s).reindex(D.s).to_numpy(); K = g[[f"k{i}" for i in range(18)]].to_numpy(float)[ix]; D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[:, :16], K[:, 16], K[:, 17], 1000 * D.elev.to_numpy()); D = D[~D.snow & D[r2.COL["ET"]].notna().all(axis=1)].reset_index(drop=True); D["any"] = (D.vis < 1000).astype(int); D["dry"] = ((D.vis < 1000) & ~D.wet).astype(int); j = D.t + pd.Timedelta("9h"); D["warm"] = j.dt.month.between(5, 10); D["mon"] = j.dt.month; D["jst"] = j.dt.hour; return D, g


lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def split():
    """A: fog times the probability of no rain when there is fog, against the direct fit, one mountain left out at a time."""
    import joblib, realfog4 as r4, realfog_fit2 as r2
    from joblib import Parallel, delayed
    from realfog5 import JP, table as t5, train5
    from scipy.optimize import brentq
    from sklearn.metrics import roc_auc_score as auc
    O, _ = r2.table(); O = r4.wx(O); O = O[(O.set == "train") & ~O.s.isin(r2.KY)]; O["any"] = (O.vis < 1000).astype(int); O["dry"] = ((O.vis < 1000) & ~O.wet).astype(int); E, _ = t5(); c = ["s", "t", "name", "warm", "any", "dry", *r2.COL["ET"]]; A = pd.concat([O[c], E[c]], ignore_index=True).drop_duplicates(["s", "t"]).reset_index(drop=True); P = [pd.read_pickle(G1(f"f6/**/{y}_pred.pkl"))[["s", "t", "p0"]].rename(columns={"p0": y + "0"}) for y in ("any", "dry")]; A = A.merge(P[0], on=["s", "t"]).merge(P[1], on=["s", "t"]); print("OUT rows", len(A), "fog hours", int(A["any"].sum()), "| direct fit above fog in %.3f of all hours" % (A.dry0 > A.any0).mean()); grp = A.s.replace("466930", "466910").to_numpy(); fogh = (A["any"] == 1).to_numpy(); A["fog"] = A.dry
    def one(s): te = grp == s; return s, r2.ens(train5(A[fogh & ~te]), A[te])
    q = np.zeros(len(A))
    for s, v in Parallel(n_jobs=4)(delayed(one)(s) for s in np.unique(grp)): q[grp == s] = v
    A["q"] = q; A["prod"] = A.any0 * q; ll = lambda p: -(A.dry * np.log(np.clip(p, 1e-4, 1)) + (1 - A.dry) * np.log(np.clip(1 - p, 1e-4, 1))); m = pd.DataFrame(dict(s=A.s, f=A["any"], d=ll(A["prod"]) - ll(A.dry0))).groupby("s").agg(f=("f", "mean"), n=("f", "size"), d=("d", "mean")); F = m.index[(m.f >= .03) & (m.n >= 300)]; d = m.d[F]; rng = np.random.default_rng(7); ci = np.quantile([rng.choice(d, len(d)).mean() for _ in range(5000)], [.025, .975]); H = A[A.s.isin(F)].groupby(["s", "name", "warm"]).agg(o=("dry", "mean"), a=("dry0", "mean"), b=("prod", "mean"), n=("dry", "size")).reset_index(); H = H[H.n >= 150]; e0, e1 = abs(H.a - H.o).mean(), abs(H.b - H.o).mean(); fh = A[fogh & A.s.isin(F)]; print("OUT A foggy stations", len(F), "log loss product minus direct %+.4f (%+.4f to %+.4f)" % (d.mean(), *ci), "mean abs difference direct %.4f product %.4f" % (e0, e1), "r %.3f %.3f" % (H.o.corr(H.a), H.o.corr(H.b)), "AUC of no rain within fog hours %.3f" % np.mean([auc(x.dry, x.q) for _, x in fh.groupby("s") if x.dry.nunique() == 2 and len(x) >= 50])); v = fh.groupby("name").agg(o=("dry", "mean"), q=("q", "mean"), n=("dry", "size")); print("OUT share of fog without rain by mountain: r %.2f, mean abs difference %.3f" % (v.o.corr(v.q), abs(v.o - v.q).mean())); print(v[v.n >= 50].round(2).T.to_string()); Jx = A[A.s.isin(JP)]; w = 1 / Jx.groupby("s")["any"].transform("size"); R = []
    for s in JP: k = Jx.s != s; o = brentq(lambda c_: float((w[k] * (si(lo(Jx.any0[k]) + c_) - Jx["any"][k])).sum()), -3, 3); x = Jx[Jx.s == s]; R += [dict(name=x.name.iloc[0], warm=b, obs=y.dry.mean(), direct=y.dry0.mean(), product=(si(lo(y.any0) + o) * y.q).mean()) for b, y in x.groupby("warm")]
    R = pd.DataFrame(R); j0, j1 = abs(R.direct - R.obs).mean(), abs(R["product"] - R.obs).mean(); print("OUT A Japan, mean abs difference direct %.4f product with the offset %.4f" % (j0, j1)); print(R.round(3).to_string()); print("OUT ADOPT A", bool(ci[1] <= .003 and e1 <= e0 + .005 and j1 <= j0 + .005)); Path("f7").mkdir(exist_ok=True); joblib.dump(train5(A[fogh]), "f7/q.joblib")


def ramp(z, kind): return {"a": 0 * z, "b": 0 * z + .755, "c": .755 * np.clip((z - 400) / 600, 0, 1)}[kind]


def hours():
    """B: hours that no fit has used. C: all stations of Japan by elevation, with the three ways to set the level."""
    import joblib, realfog_fit2 as r2
    from sklearn.metrics import roc_auc_score as auc
    D, g = table(); M = joblib.load("frozen/models.joblib"); q = joblib.load(G1("f7/**/q.joblib")); D["p"] = r2.ens(M, D); S3 = joblib.load(G1("f8/**/lomo.joblib")) if glob.glob("f8/**/lomo.joblib", recursive=True) else {}
    for s, m in S3.items(): k = (D.s == s).to_numpy(); D.loc[k, "p"] = r2.ens(m, D[k]) if k.any() else D.p[k]
    print("OUT rows", len(D), "stations", D.s.nunique(), "left-out models used", len(S3)); B = D[D.jst.isin([18, 0, 6]) & D.src.isin(["a", "b"])]; f = B.groupby("s")["any"].agg(["mean", "size"]); F = list(f.index[(f["mean"] >= .03) & (f["size"] >= 200)])
    def rep(x, tag, least): h = x[x.s.isin(F)].groupby(["s", "warm"]).agg(o=("any", "mean"), p=("p", "mean"), n=("p", "size")); h = h[h.n >= least]; A = [auc(y["any"], y.p) for s, y in x[x.s.isin(F)].groupby("s") if y["any"].nunique() == 2]; w = (abs(h.p - h.o) <= .03) | (h.p / h.o.clip(lower=1e-6)).between(1 / 1.5, 1.5); print("OUT B", tag, "stations", len(F), "AUC %.3f r %.3f mean abs difference %.3f bias %+.3f within %.3f n %d" % (np.mean(A), h.o.corr(h.p), abs(h.p - h.o).mean(), (h.p - h.o).mean(), w.mean(), len(h))); return np.mean(A) >= .85 and h.o.corr(h.p) >= .8 and abs(h.p - h.o).mean() <= .08
    ok = rep(B, "18, 0 and 6 h", 100); [rep(B[B.jst == h], f"{h:2d} h", 40) for h in (18, 0, 6)]; print("OUT GATE B", bool(ok)); C = D[D.t.dt.year.isin(YEARS) & D.s.str.startswith("47") & D.CTRY.isin(["JA"])].copy(); C = C[C.groupby("s").p.transform("size") >= 300]; C["band"] = pd.cut(C.elev * 1000, [-1, 200, 600, 5000], labels=["<200", "200-600", ">=600"]); z = 1000 * C.elev.to_numpy(); out = {}
    for k in "abc": C["p" + k] = si(lo(C.p) + ramp(z, k))
    H = C.groupby(["s", "name", "band", "elev", "src"], observed=True).agg(n=("any", "size"), o=("any", "mean"), **{"p" + k: ("p" + k, "mean") for k in "abc"}).reset_index(); print("OUT C stations", H.band.value_counts().to_dict())
    for k in "abc": e = H.assign(d=abs(H["p" + k] - H.o)).groupby("band", observed=True).d.mean(); out[k] = e.mean(); print("OUT C level", k, "mean abs difference by band", e.round(4).to_dict(), "mean of bands %.4f" % e.mean(), "bias", H.assign(d=H["p" + k] - H.o).groupby("band", observed=True).d.mean().round(4).to_dict(), "r", {b: round(x.o.corr(x["p" + k]), 2) for b, x in H.groupby("band", observed=True)})
    best = min(out, key=out.get); print("OUT C LEVEL CHOSEN", best); H["d"] = H["p" + best] - H.o
    for b, x in H.groupby("band", observed=True): print("OUT C band", b, "n", len(x), "usable", bool(x.o.corr(x["p" + best]) >= .5 and abs(x.d).mean() <= .03), "| foggiest", [(v.name_, round(v.o, 3), round(getattr(v, "p" + best), 3)) for v in x.rename(columns={"name": "name_"}).sort_values("o", ascending=False).head(8).itertuples()], "| most missed", [(v.name_, round(v.o, 3), round(getattr(v, "p" + best), 3)) for v in x.rename(columns={"name": "name_"}).sort_values("d").head(5).itertuples()], "| most false", [(v.name_, round(v.o, 3), round(getattr(v, "p" + best), 3)) for v in x.rename(columns={"name": "name_"}).sort_values("d").tail(5).itertuples()])
    A = [auc(y["any"], y.p) for s, y in C.groupby("s") if y["any"].sum() >= 10]; print("OUT C AUC by hour within a station, stations with 10 fog hours or more", len(A), "%.3f" % np.mean(A)); h = C.assign(pb=C["p" + best]).groupby(["band", "jst"], observed=True)[["any", "pb"]].mean().round(4); print(h.unstack().to_string()); C["pd"] = C["p" + best] * r2.ens(q, C); e = C.groupby(["s", "band"], observed=True)[["dry", "pd"]].mean().reset_index(); print("OUT C fog without rain, mean abs difference by band", e.assign(d=abs(e.pd - e.dry)).groupby("band", observed=True).d.mean().round(4).to_dict(), "r", {b: round(x.dry.corr(x.pd), 2) for b, x in e.groupby("band", observed=True)}); Path("t6").mkdir(exist_ok=True); H.to_pickle("t6/japan.pkl")



def lomo():
    """The third-stage models without one mountain, for its foggy mountains and every Japanese station of its training."""
    import joblib, realfog_fit2 as r2
    from joblib import Parallel, delayed
    A, _ = r2.table(); A = A[(A.set == "train") & ~A.s.isin(r2.KY)].reset_index(drop=True); f = A.groupby("s").fog.mean(); S = sorted(set(f.index[f >= .03]) | {s for s in f.index if s.startswith("47") and len(s) > 6 and s[:3] in ("474", "475", "476", "477", "478", "479")}); print("OUT left-out models for", len(S), A.groupby("s").name.first()[S].tolist()); tw = {"466910", "466930"}; M = Parallel(n_jobs=4)(delayed(r2.train)(A[~A.s.isin(tw if s in tw else {s})]) for s in S); Path("f8").mkdir(exist_ok=True); joblib.dump(dict(zip(S, M)), "f8/lomo.joblib")



def cap():
    """A2: the direct fit for fog without rain, never above the fog itself (with the offset in Japan, estimated without the mountain tested)."""
    from realfog5 import JP
    from scipy.optimize import brentq
    A = pd.read_pickle(G1("f6/**/any_pred.pkl")).rename(columns={"p0": "a0"}); A = A.merge(pd.read_pickle(G1("f6/**/dry_pred.pkl"))[["s", "t", "p0"]].rename(columns={"p0": "d0"}), on=["s", "t"]).reset_index(drop=True); J = A.s.isin(JP); A["top"] = A.a0; w = 1 / A.groupby("s")["any"].transform("size")
    for s in JP: k = J & (A.s != s); o = brentq(lambda c: float((w[k] * (si(lo(A.a0[k]) + c) - A["any"][k])).sum()), -3, 3); x = A.s == s; A.loc[x, "top"] = si(lo(A.a0[x]) + o)
    A["c"] = np.minimum(A.d0, A.top); print("OUT A2 direct above fog: all %.3f, Japan without the offset %.3f, with it %.3f" % ((A.d0 > A.a0).mean(), (A.d0 > A.a0)[J].mean(), (A.d0 > A.top)[J].mean()), "| mean amount taken away where capped %.4f" % (A.d0 - A.c)[A.d0 > A.top].mean()); ll = lambda p: -(A.dry * np.log(np.clip(p, 1e-4, 1)) + (1 - A.dry) * np.log(np.clip(1 - p, 1e-4, 1))); m = pd.DataFrame(dict(s=A.s, f=A["any"], d=ll(A.c) - ll(A.d0))).groupby("s").agg(f=("f", "mean"), n=("f", "size"), d=("d", "mean")); F = m.index[(m.f >= .03) & (m.n >= 300)]; d = m.d[F]; rng = np.random.default_rng(8); ci = np.quantile([rng.choice(d, len(d)).mean() for _ in range(5000)], [.025, .975]); H = A.groupby(["s", "name", "warm"]).agg(o=("dry", "mean"), a=("d0", "mean"), b=("c", "mean"), n=("dry", "size")).reset_index(); h = H[H.s.isin(F) & (H.n >= 150)]; j = H[H.s.isin(JP)]; e = [abs(h.a - h.o).mean(), abs(h.b - h.o).mean(), abs(j.a - j.o).mean(), abs(j.b - j.o).mean()]; print("OUT A2 log loss capped minus direct %+.5f (%+.5f to %+.5f)" % (d.mean(), *ci), "mean abs difference direct %.4f capped %.4f; Japan %.4f %.4f" % tuple(e)); print(j.round(3).to_string()); print("OUT ADOPT A2", bool(ci[1] <= .003 and e[1] <= e[0] + .005 and e[3] <= e[2] + .005))



def mapslots(per=1):
    """One day in every month of 1991-2020 for each of the eight hours, spread over the days of the month by a fixed rule; RF_DRAW=1 gives a second set of days."""
    import os
    sh = 9 * int(os.environ.get("RF_DRAW", 0)); o = []
    for y in range(1991, 2021):
        for m in range(1, 13):
            n = pd.Period(f"{y}-{m:02d}").days_in_month
            for k, h in enumerate(H8):
                for r in range(per): o.append(pd.Timestamp(y, m, 1 + (y * 7 + m * 11 + k * 13 + r * 17 + sh) % n) + pd.Timedelta(hours=h))        # UTC
    return o


def natmap(part, n, kind, step=1):
    """Fog and fog without rain on the 500 m land pixels of Japan: sums by month (all hours) and by half-year and hour. ERA5 columns are interpolated between the cells before the models."""
    import time, joblib, realfog as r, realfog_fit2 as r2, xarray as xr
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 300].iloc[::int(step)].reset_index(drop=True); M, Q = joblib.load("frozen/models.joblib"), joblib.load("frozen/dry.joblib"); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo_ = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= 23.75) & (la <= 46.5)), np.flatnonzero((lo_ >= 121.5) & (lo_ <= 147.5)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lo_ = la[bi], lo_[bj]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lo_[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = (y - i).astype(np.float32), (x - j).astype(np.float32); nc = len(lo_); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = G.z.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(np.float32); off = ramp(z, kind).astype(np.float32); T = mapslots()[int(part)::int(n)]; V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); N = len(G); S = {k: np.zeros((12, N), np.float32) for k in ("raw", "fog", "dry")}; U = {k: np.zeros((2, 8, N), np.float32) for k in ("fog", "dry")}; nm, nh = np.zeros(12), np.zeros((2, 8)); t0 = time.time()
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    def itp(q): q = q.reshape(-1, q.shape[-2] * q.shape[-1]); o = sum(q[:, a] * w for a, w in zip(ix, W)); return o
    nxt = pool.submit(lambda: None)
    for c, t in enumerate(T):
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None for q in R): continue
        X = {}
        for (k, _, pl), q in zip(V, R): X["e_" + k] = np.nan_to_num(q, nan=9e3 if k == "cbh" else 0) if k == "cbh" else q
        P1, P2 = np.empty(N, np.float32), np.empty(N, np.float32)
        for a in range(0, N, 200000):
            s_ = slice(a, a + 200000); ii, ww = [v[s_] for v in ix], [v[s_] for v in W]; Y = {}
            for k, q in X.items(): q = q.reshape(-1, q.shape[-2] * q.shape[-1]); o = sum(q[:, b_] * w for b_, w in zip(ii, ww)); Y[k] = o.T if o.shape[0] > 1 else o[0]
            f = r2.era(Y, z[s_]); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["elev"], D["above"], D["pos"] = G.elev.to_numpy()[s_], G.above.to_numpy()[s_], G.pos.to_numpy()[s_]; D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[s_][:, :16], K[s_][:, 16], K[s_][:, 17], z[s_]); P1[s_], P2[s_] = r2.ens(M, D), r2.ens(Q, D)
        g = si(lo(P1) + off).astype(np.float32); d = np.minimum(P2, g); jst = t + pd.Timedelta("9h"); m, se, h = jst.month - 1, int(5 <= jst.month <= 10), H8.index(t.hour); S["raw"][m] += P1; S["fog"][m] += g; S["dry"][m] += d; U["fog"][se, h] += g; U["dry"][se, h] += d; nm[m] += 1; nh[se, h] += 1
        if c % 10 == 0: print("TIME", c, "of", len(T), "%.0f s" % (time.time() - t0), "bad", int((~np.isfinite(P1)).sum()), flush=True)
    Path("nm").mkdir(exist_ok=True); np.savez_compressed(f"nm/nm_{int(part):02d}.npz", nm=nm, nh=nh, **{"S_" + k: v for k, v in S.items()}, **{"U_" + k: v for k, v in U.items()}); print("OUT part", part, "times", int(nm.sum()), "of", len(T), "%.0f s" % (time.time() - t0), "mean fog raw %.4f level %.4f dry %.4f" % tuple(S[k].sum() / nm.sum() / N for k in ("raw", "fog", "dry")))



def natmerge():
    """The monthly and hourly layers of Japan above 300 m, with a flag for what has been checked, and comparisons at the mountain stations."""
    import rasterio as rio, slope_japan as sj, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from rasterio.transform import from_origin
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 300].reset_index(drop=True); L = [np.load(f) for f in sorted(glob.glob("nm/**/nm_*.npz", recursive=True))]; nm, nh = sum(x["nm"] for x in L), sum(x["nh"] for x in L); S = {k: sum(x["S_" + k].astype(np.float64) for x in L) / nm[:, None] for k in ("raw", "fog", "dry")}; U = {k: sum(x["U_" + k].astype(np.float64) for x in L) / nh[..., None] for k in ("fog", "dry")}; print("OUT parts", len(L), "times by month", nm.tolist(), "by half-year and hour", nh.min(), nh.max()); z = G.z.to_numpy(); flag = np.where(z < 600, 3, np.where(z <= 2000, 1, 2)).astype(np.uint8); print("OUT pixels", len(G), "by flag", {k: int((flag == k).sum()) for k in (1, 2, 3)}); order = [H8.index((h - 9) % 24) for h in (0, 3, 6, 9, 12, 15, 18, 21)]; Path("out").mkdir(exist_ok=True); tr = from_origin(sj.W, sj.N, sj.D, sj.D)
    def grid(v, t, nod): o = np.full((sj.NR, sj.NC), nod, t); o[G.i.to_numpy().astype(int), G.j.to_numpy().astype(int)] = v; return o
    def save(name, V, bands, unit=True):
        with rio.open(f"out/{name}.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(V), dtype="uint16" if unit else "uint8", crs="EPSG:4326", transform=tr, nodata=65535 if unit else 0, compress="deflate", predictor=2, tiled=True) as f:
            for k, (v, t) in enumerate(zip(V, bands), 1): f.write(grid(np.round(np.clip(v, 0, 1) * 10000) if unit else v, "uint16" if unit else "uint8", 65535 if unit else 0), k); f.set_band_description(k, t)
            if unit: f.scales = [1e-4] * len(V)
    MN = [pd.Timestamp(2001, m, 1).strftime("%b") for m in range(1, 13)]; HN = [f"{h:02d} JST" for h in (0, 3, 6, 9, 12, 15, 18, 21)]; w, c = np.arange(4, 10), np.r_[0:4, 10:12]
    for k, n in (("fog", "real_fog"), ("dry", "fog_without_rain")): save(f"kiri_{n}_500m_by_month", S[k], MN); save(f"kiri_{n}_500m_by_hour_may_oct", U[k][1][order], HN); save(f"kiri_{n}_500m_by_hour_nov_apr", U[k][0][order], HN); save(f"kiri_{n}_500m", [S[k][w].mean(0), S[k][c].mean(0), S[k].mean(0)], ["May-Oct", "Nov-Apr", "Year"])
    save("kiri_real_fog_500m_without_level", [S["raw"][w].mean(0), S["raw"][c].mean(0)], ["May-Oct", "Nov-Apr"]); save("kiri_real_fog_500m_flag", [flag], ["1: 600-2000 m, 2: above 2000 m, 3: 300-600 m"], False); q = pd.cut(z, [299, 600, 800, 1000, 1200, 1500, 2000, 4000]); T = pd.DataFrame(dict(z=q, warm=S["fog"][w].mean(0), cold=S["fog"][c].mean(0), drywarm=S["dry"][w].mean(0), drycold=S["dry"][c].mean(0))); print("OUT by elevation"); print(T.groupby("z").mean().round(3).assign(n=T.groupby("z").size()).to_string()); two = [[x for f, x in zip(sorted(glob.glob("nm/**/nm_*.npz", recursive=True)), L) if f"draw{d}" in f] for d in (0, 1)]
    if all(two):
        A = [{k: sum(x["S_" + k].astype(np.float64) for x in t) / sum(x["nm"] for x in t)[:, None] for k in ("fog", "dry")} for t in two]; B = [sum(x["U_fog"].astype(np.float64) for x in t) / sum(x["nh"] for x in t)[..., None] for t in two]; hi = z >= 600
        for k in ("fog", "dry"): d = (A[0][k] - A[1][k])[:, hi]; print("OUT two sets of days,", k, "z >= 600 m: monthly standard error of the mean of both %.4f (share %.3f), r between pixels by month" % (np.sqrt((d ** 2).mean()) / 2, S[k][:, hi].mean()), [round(float(np.corrcoef(A[0][k][m][hi], A[1][k][m][hi])[0, 1]), 3) for m in range(12)], "half-year error %.4f" % (np.sqrt(((d[w].mean(0)) ** 2).mean()) / 2))
        d = (B[0] - B[1])[..., hi]; print("OUT two sets of days, by half-year and hour: standard error %.4f" % (np.sqrt((d ** 2).mean()) / 2))
    print("OUT dry above fog", int((S["dry"] > S["fog"] + 1e-6).sum()), "not finite", int((~np.isfinite(S["fog"])).sum()))
    st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); o = pd.concat([pd.read_pickle(G1("t5/**/new.pkl"))[["s", "t", "any", "dry"]], pd.read_pickle(G1("f6/**/any_pred.pkl"))[["s", "t", "any", "dry"]]]).drop_duplicates(["s", "t"]); o["mon"] = (o.t + pd.Timedelta("9h")).dt.month
    for s in ("47821099999", "47818099999", "47690099999", "47751099999", "47894099999", "47622099999"):
        v = st[st.s == s].iloc[0]; d = np.hypot((G.la - v.lat) * 111.2, (G.lo - v.lon) * 91); k = np.flatnonzero(d <= 2.5); k = k[np.argmin(abs(z[k] - v.e) + 60 * d.to_numpy()[k])]; m = o[o.s == s].groupby("mon")[["any", "dry"]].mean(); print("OUT at", v["name"], "station %.0f m, pixel %.0f m" % (v.e, z[k]), "fog obs %.3f map %.3f, months r %.2f; without rain obs %.3f map %.3f, r %.2f" % (m["any"].mean(), S["fog"][:, k].mean(), np.corrcoef(m["any"], S["fog"][m.index - 1, k])[0, 1], m["dry"].mean(), S["dry"][:, k].mean(), np.corrcoef(m["dry"], S["dry"][m.index - 1, k])[0, 1]), "| obs", (100 * m["any"]).round(0).astype(int).tolist(), "map", (100 * S["fog"][:, k]).round(0).astype(int).tolist())
    R = {"大雪山": (142.4, 143.3, 43.2, 43.9), "日高": (142.5, 143.0, 42.3, 42.9), "早池峰": (141.3, 141.7, 39.4, 39.7), "飯豊・朝日": (139.5, 140.1, 37.7, 38.4), "日光・尾瀬": (139.1, 139.8, 36.55, 37.1), "北アルプス": (137.3, 138.0, 36.0, 36.8), "南アルプス": (138.0, 138.5, 35.3, 35.9), "白山": (136.6, 137.0, 36.0, 36.3), "大台ヶ原・大峰": (135.8, 136.2, 34.0, 34.4), "大山": (133.4, 133.7, 35.3, 35.45), "剣山": (133.9, 134.4, 33.7, 34.0), "石鎚": (133.0, 133.5, 33.6, 33.95), "祖母・大崩": (131.25, 131.65, 32.6, 32.95), "九州山地": (130.9, 131.4, 32.1, 32.75), "霧島": (130.75, 131.0, 31.8, 32.0), "屋久島": (130.35, 130.72, 30.2, 30.48)}; mean = {k: v.mean(0) for k, v in S.items()}
    for n, (a_, b_, c_, d_) in R.items(): k = np.flatnonzero(G.lo.between(a_, b_) & G.la.between(c_, d_)); h = k[z[k] >= z[k].max() - 300]; p = S["fog"][:, h].mean(1); print("OUT", n, "top %.0f m" % z[k].max(), "upper 300 m: warm %.2f cold %.2f, without rain %.2f %.2f, foggiest month %s" % (p[w].mean(), p[c].mean(), S["dry"][:, h].mean(1)[w].mean(), S["dry"][:, h].mean(1)[c].mean(), MN[int(np.argmax(p))]))
    f, ax = plt.subplots(1, 3, figsize=(15, 6.4), dpi=130, constrained_layout=True); ext = (sj.W, sj.W + sj.NC * sj.D, sj.N - sj.NR * sj.D, sj.N); show = lambda v: grid(np.where(z >= 600, v, np.nan), "float32", np.nan)  # noqa: E731
    lm = np.full((sj.NR, sj.NC), np.nan, np.float32); LA = pd.read_pickle(G1("land/**/jp.pkl")); lm[LA.i.to_numpy().astype(int), LA.j.to_numpy().astype(int)] = 1
    for x, v, t in ((ax[0], S["fog"][w].mean(0), "Fog, May-Oct"), (ax[1], S["fog"][c].mean(0), "Fog, Nov-Apr"), (ax[2], S["dry"][w].mean(0), "Fog without rain, May-Oct")): x.imshow(lm, extent=ext, cmap="Greys", vmin=0, vmax=6, interpolation="nearest"); im = x.imshow(show(100 * v), extent=ext, cmap="Blues", vmin=0, vmax=50, interpolation="nearest", aspect=1 / np.cos(np.radians(36))); x.set_xlim(128.5, 146); x.set_ylim(30, 45.7); x.set_title(t, loc="left", fontsize=12); x.tick_params(labelsize=8, color="#999", labelcolor="#555"); [q_.set_visible(False) for q_ in x.spines.values()]
    cb = f.colorbar(im, ax=ax, shrink=.6, pad=.01); cb.set_label("Share of hours (%)", fontsize=10); cb.outline.set_visible(False); f.suptitle("Mountains of Japan above 600 m: real fog (visibility below 1 km), 1991-2020, all hours, TRIAL", x=.01, ha="left", fontsize=13); f.savefig("out/japan_real_fog_trial.png")



def check10():
    """The published RealFog Japan v1.0 files read at every station of Japan, against the visibility reports of eight years; and the layers of this stage at the same places."""
    import rasterio as rio
    from scipy.spatial import cKDTree
    st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); st = st[st.s.str.startswith("47") & (st.s.str.len() > 6) & (st.CTRY == "JA")]; o = pd.read_pickle(G1("p6/**/obs.pkl")); o = o[o.s.isin(st.s) & ~o.snow]; j = o.t + pd.Timedelta("9h"); o["jst"], o["warm"], o["any"] = j.dt.hour, j.dt.month.between(5, 10), (o.vis < 1000).astype(float); o = o[o.jst.isin([3, 9, 12, 15, 18, 21])]; e = pd.read_pickle(G1("f6/**/any_pred.pkl")); e = e[e.s.isin(["47751099999", "47894099999", "47821099999"])]; H = o.groupby(["s", "warm", "jst"])["any"].agg(["mean", "size"]).reset_index(); H = H[H["size"] >= 20].groupby(["s", "warm"]).agg(o=("mean", "mean"), k=("mean", "size"), n=("size", "sum")).reset_index(); H = H[(H.k == 6) & (H.n >= 150)]; x = e.groupby(["s", "warm"])["any"].agg(["mean", "size"]).reset_index().rename(columns={"mean": "o", "size": "n"}); H = pd.concat([H, x[~x.s.isin(H.s)]], ignore_index=True).merge(st[["s", "name", "e", "lat", "lon"]], on="s"); G = pd.read_pickle(G1("land/**/jp.pkl")); d, i = cKDTree(np.c_[G.la * 111.2, G.lo * 91]).query(np.c_[H.lat * 111.2, H.lon * 91], k=30); c = np.argmin(abs(G.z.to_numpy()[i] - H.e.to_numpy()[:, None]) + 40 * d, 1); q = i[np.arange(len(H)), c]; H["dist"], H["pz"] = d[np.arange(len(H)), c], G.z.to_numpy()[q]; r, c = G.i.to_numpy()[q].astype(int), G.j.to_numpy()[q].astype(int); V = {}
    for n, w in (("may-oct", True), ("nov-apr", False)):
        for k in ("corrected", "uncorrected"):
            with rio.open(G1(f"v10/**/RealFog_Japan_{n}_{k}_500m.tif")) as f: a = f.read().astype(float); a[a == 65535] = np.nan; V[k, w] = a.mean(0) / 1e4
        with rio.open(G1("tr/**/kiri_real_fog_500m.tif")) as f: a = f.read(1 if w else 2).astype(float); a[a == 65535] = np.nan; V["new", w] = a / 1e4
    for k in ("corrected", "uncorrected", "new"): H[k] = [V[k, w][a, b_] for w, a, b_ in zip(H.warm, r, c)]
    H = H[(H.dist < 4) & (abs(H.pz - H.e) < 150)]; H["band"] = pd.cut(H.e, [-1, 200, 600, 5000], labels=["<200", "200-600", ">=600"]); print("OUT v1.0 at stations", H.s.nunique(), "station half-years", len(H))
    for bnd, y in H.groupby("band", observed=True): print("OUT v1.0 band", bnd, "stations", y.s.nunique(), "observed %.2f %%" % (100 * y.o.mean()), {k: "map %.2f %%, mean abs difference %.2f, r %.2f" % (100 * y[k].mean(), 100 * abs(y[k] - y.o).mean(), y.o.corr(y[k])) for k in ("corrected", "uncorrected", "new") if y[k].notna().sum() > 5})
    y = H[H.band == ">=600"]; print(y[["name", "warm", "e", "pz", "o", "corrected", "uncorrected", "new", "n"]].sort_values(["name", "warm"]).round(3).to_string()); lowf = H[(H.band == "<200")]; print("OUT v1.0 below 200 m: map more than 3 times the observed share, or more than 3 points above, at %.2f of the station half-years" % ((lowf.corrected > np.maximum(3 * lowf.o, 0)) & (lowf.corrected - lowf.o > .01)).mean(), "mean ratio %.1f" % (lowf.corrected.mean() / lowf.o.mean()))



def pack():
    """The files of RealFog Japan v1.1: the layers of this stage with no value below 600 m, texts, examples and checksums."""
    import hashlib, shutil, rasterio as rio, slope_japan as sj
    G = pd.read_pickle(G1("land/**/jp.pkl")); hi = np.zeros((sj.NR, sj.NC), bool); k = (G.z >= 600).to_numpy(); hi[G.i.to_numpy().astype(int)[k], G.j.to_numpy().astype(int)[k]] = True; O = Path("pk/realfog-japan-v1.1"); O.mkdir(parents=True, exist_ok=True); V = {}
    M = {"kiri_real_fog_500m": "fog", "kiri_real_fog_500m_by_month": "fog_by_month", "kiri_real_fog_500m_by_hour_may_oct": "fog_by_hour_may-oct", "kiri_real_fog_500m_by_hour_nov_apr": "fog_by_hour_nov-apr", "kiri_fog_without_rain_500m": "fog_without_rain", "kiri_fog_without_rain_500m_by_month": "fog_without_rain_by_month", "kiri_fog_without_rain_500m_by_hour_may_oct": "fog_without_rain_by_hour_may-oct", "kiri_fog_without_rain_500m_by_hour_nov_apr": "fog_without_rain_by_hour_nov-apr", "kiri_real_fog_500m_without_level": "fog_without_level", "kiri_real_fog_500m_flag": "flag"}
    for x, y in M.items():
        with rio.open(G1(f"tr/**/{x}.tif")) as f:
            d, pr, ds, sc = f.read(), f.profile, f.descriptions, f.scales; nod = f.nodata; d[:, ~hi] = int(nod)
            with rio.open(O / f"RealFog_Japan_v1.1_{y}.tif", "w", **pr) as g:
                g.write(d); g.scales = sc
                for b_, t in enumerate(ds, 1): g.set_band_description(b_, "1: 600-2000 m, 2: above 2000 m" if y == "flag" else t)
                g.update_tags(TITLE="Kiri RealFog Japan v1.1", CONTENT=y, LICENSE="CC BY 4.0")
        V[y] = d
    n = int(hi.sum()); ok = V["fog"][0] != 65535; print("OUT pixels", n, "with a value", {k_: int((v[0] != (0 if k_ == "flag" else 65535)).sum()) for k_, v in V.items()}); assert (ok == hi).all()
    for x in ("", "_by_month", "_by_hour_may-oct", "_by_hour_nov-apr"): p, q = V["fog" + x][:, hi], V["fog_without_rain" + x][:, hi]; assert (q <= p + 1).all() and p.max() <= 10000; print("OUT", "fog" + x, "range %.3f to %.3f, mean %.3f; without rain mean %.3f" % (p.min() / 1e4, p.max() / 1e4, p.mean() / 1e4, q.mean() / 1e4))
    m = V["fog_by_month"][:, hi].astype(float); print("OUT season bands agree with the months, largest difference", abs(m[4:10].mean(0) - V["fog"][0][hi]).max(), abs(m.mean(0) - V["fog"][2][hi]).max())
    for f in ("README.md", "ATTRIBUTION.md", "CITATION.cff", "example.py", "example.R"): shutil.copy(f"release/realfog-japan-v1.1/{f}", O / f)
    (O / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in sorted(O.iterdir()) if f.name != "SHA256SUMS")); print("OUT files", [(f.name, f.stat().st_size) for f in sorted(O.iterdir())])


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; globals()[c](*a)
