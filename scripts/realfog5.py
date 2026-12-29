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


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; globals()[c](*a)
