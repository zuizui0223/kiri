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


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; globals()[c](*a)
