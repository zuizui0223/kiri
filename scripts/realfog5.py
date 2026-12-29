"""Real fog, fifth stage: the frozen models at mountain stations that no fit has used, then a new fit with them (docs/REALFOG5_PLAN.md). prep | test | refit"""
import sys, glob, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
SAME = {"46755099999", "46753099999", "46765099999"}; SEEN = {"47821099999": "ASOSAN", "47818099999": "UNZENDAKE", "47690099999": "NIKKO", "47622099999": "KARUIZAWA"}; JP = ["47751099999", "47894099999", *SEEN]; G1 = lambda p: glob.glob(p, recursive=True)[0]  # noqa: E731


def codes(W):
    a, b = pd.to_numeric(W.ww, errors="coerce"), pd.to_numeric(W.aw, errors="coerce"); W["snow"] = a.isin([36, 37, 38, 39]) | a.between(70, 79) | a.between(83, 88) | b.between(70, 78) | b.between(85, 87); W["wet"] = a.between(50, 69) | a.between(80, 82) | a.between(91, 99) | b.between(40, 68) | b.between(80, 84) | b.between(90, 96); return W


def prep():
    """New stations (fixed rules of the plan) and the older years of the Japanese ones: position, terrain, wind sectors, visibility at the five hours."""
    import realfog as r
    o = pd.read_pickle(G1("ol/**/st.pkl")); n = o[(o.n >= 100) & ~o.used & ~o.index.isin(SAME) & ~o.index.isin(SEEN) & (o.pos <= 1.3)].reset_index().rename(columns={"index": "id"}); n = n.rename(columns={"id": "s"})[["s", "name", "CTRY", "la", "lo", "e"]]; p2 = pd.read_pickle(G1("p2/**/st.pkl")); p2["s"] = p2.s.astype(str); P = [r.place(v.la, v.lo, v.e) for v in n.itertuples()]; n[["lat", "lon", "zd", "moved"]] = P; bad = abs(n.zd - n.e) > 60; print("OUT new stations", len(n), "without a matching place", n.name[bad].tolist()); n = n[~bad].reset_index(drop=True); n[["z", "zm", "zlo", "zhi", "z1"]] = [r.terrain(v.lat, v.lon) for v in n.itertuples()]; c = ["s", "name", "CTRY", "e", "lat", "lon", "z", "zm", "zlo", "zhi"]; g = pd.concat([n[c].assign(new=True), p2.loc[p2.s.isin(JP) & ~p2.s.isin(n.s), c].assign(new=False)], ignore_index=True); sec, gx, gy = r.sector(g); Path("p5").mkdir(exist_ok=True); g.to_pickle("p5/st.pkl"); np.savez("p5/sec.npz", s=g.s.to_numpy().astype(str), sec=sec, gx=gx, gy=gy)
    with ThreadPoolExecutor(16) as ex: D = [x for x in ex.map(r.isd, [(y, s) for s in g.s for y in range(1979, 2023)]) if x is not None and len(x)]
    d = codes(pd.concat(D, ignore_index=True)); d = d[d.vis.notna() & d.t.dt.hour.isin(r.H5)]; k = d.groupby(["s", "t"])[["snow", "wet"]].any().reset_index(); d = d.drop_duplicates(["s", "t"])[["s", "t", "vis"]].merge(k, on=["s", "t"]); d.to_pickle("p5/obs.pkl"); q = d[~d.snow].assign(fog=lambda v: v.vis < 1000).groupby("s").agg(n=("fog", "size"), fog=("fog", "mean"), y0=("t", lambda v: v.min().year), y1=("t", lambda v: v.max().year)); print("OUT stations of the fifth stage"); print(g.assign(rel=g.zhi - g.zlo, pos=(g.e - g.zlo) / (g.zhi - g.zlo), above=g.e - g.zm).merge(q, left_on="s", right_index=True, how="left")[["name", "CTRY", "e", "zd" if "zd" in g else "z", "rel", "pos", "above", "new", "n", "fog", "y0", "y1"]].round(2).to_string())


def table():
    """ERA5 variables at the stations of the fifth stage with visibility."""
    import realfog_fit2 as r2
    g = pd.read_pickle(G1("p5/**/st.pkl")); L = [dict(np.load(f)) for f in sorted(glob.glob("eo/**/st_*.npz", recursive=True))]; assert all((x["s"] == g.s.to_numpy()).all() for x in L); X = {k: np.concatenate([x[k] for x in L]) for k in L[0] if k != "s"}; f = r2.era(X, g.e.to_numpy()[None]); n = len(X["t"]); D = pd.DataFrame({k: np.broadcast_to(v, (n, len(g))).ravel().astype(float) for k, v in f.items()}); D["t"] = np.repeat(X["t"].astype("datetime64[ns]"), len(g)); D["s"] = np.tile(g.s, n); o = pd.read_pickle(G1("p5/**/obs.pkl")); o["t"] = o.t.astype("datetime64[ns]"); D = D.merge(o, on=["s", "t"]); g["elev"] = g.e / 1000; g["above"] = (g.e - g.zm) / 1000; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo); D = D.merge(g[["s", "name", "CTRY", "new", "elev", "above", "pos"]], on="s"); q = np.load(G1("p5/**/sec.npz")); ix = pd.Series(np.arange(len(q["s"])), index=q["s"]).reindex(D.s).to_numpy(); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), q["sec"][ix], q["gx"][ix], q["gy"][ix], 1000 * D.elev.to_numpy()); D = D[~D.snow & D[r2.COL["ET"]].notna().all(axis=1)].reset_index(drop=True); D["any"] = (D.vis < 1000).astype(int); D["dry"] = ((D.vis < 1000) & ~D.wet).astype(int); jst = D.t + pd.Timedelta("9h"); D["warm"] = jst.dt.month.between(5, 10); D["mon"] = jst.dt.month; D["jst"] = jst.dt.hour; print("OUT times", n, "rows", len(D)); return D, g


def shares(D, y, p, least=150):
    q = D.assign(o=D[y], p=p).groupby(["s", "name", "CTRY", "warm"]).agg(o=("o", "mean"), p=("p", "mean"), n=("o", "size")).reset_index(); q["ok"] = q.n >= least; q["within"] = (abs(q.p - q.o) <= .03) | (q.p / q.o.clip(lower=1e-6)).between(1 / 1.5, 1.5); return q


def test():
    import joblib, realfog_fit2 as r2
    from sklearn.metrics import roc_auc_score as auc
    assert r2.STAGE3; D, g = table(); N = D[D.new].reset_index(drop=True); MF, MD = joblib.load("frozen/models.joblib"), joblib.load("frozen/dry.joblib"); rng = np.random.default_rng(5); fs = N.groupby("s")["any"].mean(); n_ = N.groupby("s").size(); F = [s for s in fs.index if fs[s] >= .03 and n_[s] >= 300]; print("OUT new stations", len(fs), "foggy with 300 hours or more", len(F))
    for y, M, lim, tag in (("any", MF, .08, "F1 fog"), ("dry", MD, .06, "F3 fog without rain")):
        p = r2.ens(M, N); q = shares(N, y, p); A = {s: auc(N[y][N.s == s], p[N.s == s]) for s in F}; h = q[q.s.isin(F) & q.ok]; bs = [h[h.s == s] for s in h.s.unique()]; B = [pd.concat([bs[i] for i in rng.integers(0, len(bs), len(bs))]) for _ in range(1000)]; ci = lambda f: np.quantile([f(b) for b in B], [.025, .975]).round(3).tolist(); r = h.o.corr(h.p); mae = abs(h.p - h.o).mean(); print("OUT", tag, "AUC %.3f" % np.mean(list(A.values())), "r %.3f" % r, ci(lambda b: b.o.corr(b.p)), "mean abs difference %.3f" % mae, ci(lambda b: abs(b.p - b.o).mean()), "bias %+.3f" % (h.p - h.o).mean(), ci(lambda b: (b.p - b.o).mean()), "within %.3f" % h.within.mean(), "n", len(h), "| stations with little fog: mean abs difference %.3f, largest %+.3f" % (abs(q.p - q.o)[~q.s.isin(F)].mean(), (q.p - q.o)[~q.s.isin(F)].max())); t = q.pivot(index=["s", "name", "CTRY"], columns="warm", values=["o", "p", "n"]).round(3); t["auc"] = [round(A.get(s, np.nan), 3) for s in t.index.get_level_values(0)]; print(t.sort_values(("o", True), ascending=False).to_string()); g1 = np.mean(list(A.values())) >= (.85 if y == "any" else .8) and r >= .8 and mae <= lim and (h.within.mean() >= .75 or y == "dry") and len(F) >= 8; print("OUT GATE", tag, bool(g1)); bl = pd.DataFrame(dict(o=h.o, e=h.s.map(g.set_index("s").e))); print("OUT    elevation alone r %.2f" % bl.o.corr(bl.e))
        if y == "any":
            ok = []
            for s in JP[:2]: x = N[N.s == s]; v = q[q.s == s].set_index("warm"); m = x.assign(p=p[N.s == s]).groupby("mon")[["any", "p"]].mean(); hh = x.assign(p=p[N.s == s]).groupby("jst")[["any", "p"]].mean().round(3).to_dict("index"); print("OUT F2", x.name.iloc[0], "hours", len(x), "AUC %.3f" % A.get(s, np.nan), "cold obs %.3f pred %.3f, warm obs %.3f pred %.3f" % (v.o[False], v.p[False], v.o[True], v.p[True]), "months r %.2f" % m["any"].corr(m.p), hh); print("OUT    months obs", m["any"].round(2).tolist(), "pred", m.p.round(2).tolist()); ok.append(A.get(s, 0) >= .8 and bool(v.within.all()))
            print("OUT GATE F2", bool(all(ok)), ok)
    Path("t5").mkdir(exist_ok=True); N.assign(p=r2.ens(MF, N), pd_=r2.ens(MD, N)).to_pickle("t5/new.pkl")



def train5(A):
    """The four models of the third stage; every station has the same weight, and every hour of the day the same weight within a station."""
    import realfog_fit as rf, realfog_fit2 as r2
    h = A.t.dt.hour; w = 1 / A.groupby([A.s, h]).fog.transform("size").to_numpy() / h.groupby(A.s).transform("nunique").to_numpy(); w *= len(A) / w.sum(); return {(n, k): rf.fitp(k, A[r2.COL[n]].to_numpy(float), w, A.fog.to_numpy(), A[r2.COL[n]].to_numpy(float)[:5])[0] for n, k in r2.MODELS}


def refit(y):
    """New fit with the unused and the older Japanese stations against the frozen way of fitting, both out of sample (y: any | dry)."""
    import joblib, realfog4 as r4, realfog_fit as rf, realfog_fit2 as r2
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score as auc
    O, _ = r2.table(); O = r4.wx(O); O = O[(O.set == "train") & ~O.s.isin(r2.KY)]; O["any"] = (O.vis < 1000).astype(int); O["dry"] = ((O.vis < 1000) & ~O.wet).astype(int); E, g = table(); c = ["s", "t", "name", "warm", "mon", "jst", "any", "dry", *r2.COL["ET"]]; A = pd.concat([O[c].assign(src="a"), E[c].assign(src="b")], ignore_index=True).drop_duplicates(["s", "t"]).reset_index(drop=True); A["fog"] = A[y]; A["src"] = np.where(A.s.isin(O.s.unique()) & (A.src == "a"), "a", "b"); grp = A.s.replace("466930", "466910").to_numpy(); old = (A.src == "a").to_numpy(); print("OUT rows", len(A), "stations", A.s.nunique(), "from the third stage", int(old.sum()), "share", round(A.fog.mean(), 4), flush=True)
    def one(s): te = grp == s; return s, r2.ens(r2.train(A[old & ~te]), A[te]), r2.ens(train5(A[~te]), A[te])
    R = Parallel(n_jobs=4)(delayed(one)(s) for s in np.unique(grp)); p0, p1 = np.zeros(len(A)), np.zeros(len(A))
    for s, u, v in R: p0[grp == s], p1[grp == s] = u, v
    A["p0"], A["p1"] = p0, p1; ll = lambda p: -(A.fog * np.log(np.clip(p, 1e-4, 1)) + (1 - A.fog) * np.log(np.clip(1 - p, 1e-4, 1))); A["l0"], A["l1"] = ll(p0), ll(p1); m = A.groupby("s").agg(name=("name", "first"), fog=("any", "mean"), n=("fog", "size"), l0=("l0", "mean"), l1=("l1", "mean")); F = m.index[(m.fog >= .03) & (m.n >= 300)]; d = (m.l1 - m.l0)[F]; rng = np.random.default_rng(6); q = np.quantile([rng.choice(d, len(d)).mean() for _ in range(5000)], [.025, .975]); print("OUT", y, "foggy stations", len(F), "log loss new minus frozen %+.4f (%+.4f to %+.4f), better at %d" % (d.mean(), *q, int((d < 0).sum())), "| all stations %+.4f" % (m.l1 - m.l0).mean()); c1 = q[1] < 0; H = A.groupby(["s", "name", "warm"]).agg(o=("fog", "mean"), p0=("p0", "mean"), p1=("p1", "mean"), n=("fog", "size")).reset_index(); j = H[H.s.isin(JP) & (H.n >= 150)]; e0, e1 = abs(j.p0 - j.o).mean(), abs(j.p1 - j.o).mean(); print("OUT", y, "Japan, mean abs difference frozen %.3f new %.3f" % (e0, e1)); print(j.round(3).to_string()); k = H[H.s.isin(F) & (H.n >= 150)]; AU = {t: np.mean([auc(A.fog[A.s == s], A[t][A.s == s]) for s in F]) for t in ("p0", "p1")}
    for t in ("p0", "p1"): w = (abs(k[t] - k.o) <= .03) | (k[t] / k.o.clip(lower=1e-6)).between(1 / 1.5, 1.5); print("OUT", y, dict(p0="frozen way", p1="new")[t], "AUC %.3f r %.3f mean abs difference %.3f bias %+.3f within %.3f n %d" % (AU[t], k.o.corr(k[t]), abs(k[t] - k.o).mean(), (k[t] - k.o).mean(), w.mean(), len(k)))
    B = A[old].reset_index(drop=True); fs = B.groupby("s")["any"].mean(); r, _, _ = rf.score(B, B.p1.to_numpy(), list(fs.index[fs >= .03])); lim = (.08, .85) if y == "any" else (.05, .85); r1 = r["auc"] >= lim[1] and r["r_fog"] >= .8 and r["mae"] <= lim[0] and (r["within"] >= .75 or y == "dry"); print("OUT", y, "R1 with the new fit", {a_: round(float(v), 3) for a_, v in r.items()}, bool(r1)); ok = []
    for s in r2.KY: x = A[A.s == s]; v = x.groupby("warm")[["fog", "p1"]].mean(); mm = x.groupby("mon")[["fog", "p1"]].mean(); au = auc(x.fog, x.p1); rc = mm.fog.corr(mm.p1); g2 = (abs(v.p1 - v.fog) <= (.05 if y == "any" else .03)).all() and au >= (.85 if y == "any" else .8) and (rc >= .8 or y == "dry"); ok.append(bool(g2)); print("OUT", y, x.name.iloc[0], "hours", len(x), "AUC %.3f months r %.2f" % (au, rc), v.round(3).to_dict("index"), "by hour", x.groupby("jst")[["fog", "p1"]].mean().round(3).to_dict("index"), ok[-1])
    print("OUT ADOPT", y, "loss", bool(c1), "Japan", bool(e1 < e0), "R1-R3", bool(r1), ok, "->", bool(c1 and e1 < e0 and r1 and all(ok))); Path("f6").mkdir(exist_ok=True); joblib.dump(train5(A), f"f6/{y}.joblib"); A.drop(columns=r2.COL["ET"]).to_pickle(f"f6/{y}_pred.pkl")



def japan():
    """One offset of the log odds for the mountains of Japan, estimated without the mountain it is tested on."""
    from scipy.optimize import brentq
    lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    for y in ("any", "dry"):
        A = pd.read_pickle(G1(f"f6/**/{y}_pred.pkl")); A = A[A.s.isin(JP)]; S = list(A.s.unique()); w = 1 / A.groupby("s").fog.transform("size"); off = lambda k: brentq(lambda c: float((w[k] * (si(lo(A.p0[k]) + c) - A.fog[k])).sum()), -3, 3); ll = lambda p, o: float(-(o * np.log(np.clip(p, 1e-4, 1)) + (1 - o) * np.log(np.clip(1 - p, 1e-4, 1))).mean()); R = []  # noqa: E731
        for s in S:
            c = off(A.s != s); x = A[A.s == s]; q = si(lo(x.p0) + c); v = x.assign(q=q).groupby("warm")[["fog", "p0", "q"]].mean(); R.append(dict(name=x.name.iloc[0], offset=c, l0=ll(x.p0, x.fog), l1=ll(q, x.fog), cold_obs=v.fog[False], cold0=v.p0[False], cold1=v.q[False], warm_obs=v.fog[True], warm0=v.p0[True], warm1=v.q[True]))
        R = pd.DataFrame(R); e0 = (abs(R.cold0 - R.cold_obs).mean() + abs(R.warm0 - R.warm_obs).mean()) / 2; e1 = (abs(R.cold1 - R.cold_obs).mean() + abs(R.warm1 - R.warm_obs).mean()) / 2; k = int((R.l1 < R.l0).sum()); print("OUT", y, "offset with all six %.3f" % off(A.s.notna()), "| mean abs difference %.4f -> %.4f, log loss better at %d of %d ->" % (e0, e1, k, len(R)), "ADOPT", bool(e1 < e0 and k >= 5)); print(R.round(4).to_string())
        for s in S: x = A[(A.s == s) & A.warm]; g = x.groupby(x.t.dt.year).agg(o=("fog", "mean"), p=("p0", "mean"), n=("fog", "size")); g = g[g.n >= 30]; print("OUT", y, "years", x.name.iloc[0], "n", len(g), "r %.2f" % g.o.corr(g.p) if len(g) >= 8 else "few", "sd obs %.3f pred %.3f" % (g.o.std(), g.p.std()))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; globals()[c](*a)
