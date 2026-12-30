"""Real fog, thirteenth stage: is the error within the day the same on every mountain (docs/REALFOG13_PLAN.md)? stations | test"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); si = lambda x: 1 / (1 + np.exp(-x)); HRS = np.arange(0, 24, 3)  # noqa: E731
NM = {60: "Yakushima", 58: "Aso slope", 59: "Kirishima", 101: "Kuju", 68: "Karasugasen", 100: "Daisenji side"}


def stations():
    """Share of fog and mean of the third-stage model (its own mountain left out where it was used) by station, half-year and hour."""
    import joblib, realfog_fit2 as r2, realfog6 as r6
    D, g = r6.table(); M = joblib.load("frozen/models.joblib"); D["p"] = r2.ens(M, D); S3 = joblib.load(G1("f8/**/lomo.joblib"))
    for s, m in S3.items():
        k = (D.s == s).to_numpy()
        if k.any(): D.loc[k, "p"] = r2.ens(m, D[k])
    Q = D.groupby(["s", "name", "warm", "jst"]).agg(n=("any", "size"), k=("any", "sum"), p=("p", "mean"), z=("elev", "first")).reset_index(); print("OUT stations", Q.s.nunique(), "own mountain left out", len(S3)); Path("t13").mkdir(exist_ok=True); Q.to_pickle("t13/st.pkl")


def curve(E):
    """Common curve by half-year and hour: mean over the places, drawn to zero for few places, no change of the daily mean."""
    g = np.zeros((2, 8))
    for w in (0, 1):
        q = E[E.warm == w].groupby("jst").e.agg(["mean", "size"]); v = (q["mean"] * q["size"] / (q["size"] + 2)).reindex(HRS); ok = v.notna().to_numpy()
        if ok.sum() < 3: continue
        x = np.interp(np.arange(-24, 48, 3), np.concatenate([HRS[ok] - 24, HRS[ok], HRS[ok] + 24]), np.tile(v.to_numpy()[ok], 3))[8:16]; g[w] = x - x[ok].mean()
    return g


def err(E, g):
    """Mean difference by hour, in points, after the model is moved to the mean of the place."""
    o = {}
    for (s, w), q in E.groupby(["site", "warm"]):
        L = lo(q.p.to_numpy()) + g[int(w)][(q.jst.to_numpy() // 3).astype(int)]; y = q.o.to_numpy(); a = np.linspace(-4, 4, 1601); m = np.array([si(L + v).mean() for v in a]); L = L + a[np.argmin(abs(m - y.mean()))]; o[(s, int(w))] = 100 * np.abs(si(L) - y).mean(), 100 * ((si(L) - y)[q.jst == 15].sum() - (si(L) - y)[q.jst == 9].sum()) if {9, 15} <= set(q.jst) else np.nan
    o = pd.DataFrame(o, index=["e", "pm"]).T; o.index.names = ["site", "warm"]; return o


def test():
    """U1-U3."""
    import realfog11 as r11
    Q = pd.read_pickle(G1("t13/**/st.pkl")); Q["warm"] = Q.warm.astype(int); f = Q.groupby("s")[["k", "n"]].sum(); f = f.index[f.k / f.n >= .03]; Q = Q[Q.s.isin(f) & (Q.n >= 40)].copy(); Q["o"], Q["site"] = (Q.k + .5) / (Q.n + 1), Q.name + " " + Q.s.str[:5]; Q = Q[Q.groupby(["site", "warm"]).jst.transform("size") >= 5]; M = pd.concat([pd.read_pickle(G1("r11/**/loyo.pkl")), pd.read_pickle(G1("r12/**/rows100.pkl"))]); P = []
    for n, m in M.groupby("cam"): q = m.assign(warm=m.t0.dt.month.between(5, 10).astype(int), jst=m.t0.dt.hour); q = q[q.jst.isin([6, 9, 12, 15, 18])].groupby(["warm", "jst"]).agg(o=("seen", "mean"), p=("v11", "mean"), n=("t", "nunique")).reset_index(); q["site"] = NM[n]; P.append(q[q.n >= 40])
    P = pd.concat(P)
    for E in (Q, P): E["e"] = lo(E.o) - lo(E.p); E["e"] -= E.groupby(["site", "warm"]).e.transform("mean")
    zero = np.zeros((2, 8)); gs, gp = curve(Q), curve(P); print("OUT hours", HRS.tolist()); print("OUT curve from stations, Nov-Apr", gs[0].round(2).tolist(), "May-Oct", gs[1].round(2).tolist()); print("OUT curve from photographs, Nov-Apr", gp[0].round(2).tolist(), "May-Oct", gp[1].round(2).tolist()); print("OUT photographs, error by place in log-odds"); print(P.pivot_table(index=["warm", "site"], columns="jst", values="e").round(2).to_string()); print("OUT stations"); print(Q.pivot_table(index=["warm", "site"], columns="jst", values="e").round(2).to_string())
    def loso(E): return pd.concat([err(E[E.site == s], curve(E[E.site != s])) for s in E.site.unique()])
    def say(tag, a, b): d = a.join(b, rsuffix="1"); r = 1 - d.e1.mean() / d.e.mean(); s = d.groupby("site")[["e", "e1"]].mean(); print("OUT", tag, "error %.2f -> %.2f points (%.0f %% less), better at %d of %d" % (d.e.mean(), d.e1.mean(), 100 * r, (s.e1 < s.e).sum(), len(s)), "| 9 to 15 h, May-Oct, mean abs %.2f -> %.2f" % tuple(d[["pm", "pm1"]].xs(1, level="warm").abs().mean())); return r, (s.e1 < s.e).mean(), d
    a, b, d1 = say("U1 stations, left out", err(Q, zero), loso(Q)); r2_, b2, d2 = say("U2 curve of the stations on the photographs", err(P, zero), err(P, gs)); r3, b3, d3 = say("U3 photographs, left out", err(P, zero), loso(P)); say("(for the record) curve of the photographs on the stations, 6-18 h", err(Q[Q.jst.between(6, 18)], zero), err(Q[Q.jst.between(6, 18)], gp)); pm = d2[["pm", "pm1"]].xs(1, level="warm").abs().mean(); print("OUT GATES U1", bool(a >= .1 and b >= .6), "U2", bool(r2_ >= .25 and pm.pm1 < pm.pm), "U3", bool(r3 >= .25 and b3 >= 5 / 6)); print(d3.round(2).to_string())



SEEN = ("47821", "47690", "47818", "47622", "47100", "47120")


def second():
    """V1 and V2: places above 600 m only; the curve of the places already seen on mountain stations whose hours were not looked at."""
    Q = pd.read_pickle(G1("t13/**/st.pkl")); A = pd.read_pickle(G1("f6/**/any_pred.pkl")); j = A.t + pd.Timedelta("9h"); A["warm"], A["jst"] = j.dt.month.between(5, 10), j.dt.hour; g = pd.concat([pd.read_pickle(f)[["s", "name", "e"]] for f in (*glob.glob("p6/**/st.pkl", recursive=True), *glob.glob("p5/**/st.pkl", recursive=True), *glob.glob("p2/**/st.pkl", recursive=True))]).drop_duplicates("s"); A = A.groupby(["s", "warm", "jst"]).agg(n=("any", "size"), k=("any", "sum"), p=("p0", "mean")).reset_index().merge(g, on="s"); A["z"] = A.e / 1000; A = A[~A.set_index(["s", "warm", "jst"]).index.isin(Q.set_index(["s", "warm", "jst"]).index)]; Q = pd.concat([Q, A[Q.columns]]); Q["warm"] = Q.warm.astype(int); f = Q.groupby("s")[["k", "n"]].sum(); Q = Q[Q.s.isin(f.index[f.k / f.n >= .03]) & (Q.z >= .6) & (Q.n >= 40)].copy(); Q["o"], Q["site"] = (Q.k + .5) / (Q.n + 1), Q.name + " " + Q.s.str[:5]; Q = Q[Q.groupby(["site", "warm"]).jst.transform("size") >= 5]; M = pd.concat([pd.read_pickle(G1("r11/**/loyo.pkl")), pd.read_pickle(G1("r12/**/rows100.pkl"))]); P = []
    for n, m in M.groupby("cam"): q = m.assign(warm=m.t0.dt.month.between(5, 10).astype(int), jst=m.t0.dt.hour); q = q[q.jst.isin([6, 9, 12, 15, 18])].groupby(["warm", "jst"]).agg(o=("seen", "mean"), p=("v11", "mean"), n=("t", "nunique")).reset_index(); q["site"] = NM[n]; P.append(q[q.n >= 40])
    k = Q.s.str[:5].isin(SEEN); E = pd.concat([pd.concat(P), Q[k]]); B = Q[~k].copy()
    for x in (E, B): x["e"] = lo(x.o) - lo(x.p); x["e"] -= x.groupby(["site", "warm"]).e.transform("mean")
    zero, g = np.zeros((2, 8)), curve(E); print("OUT second: places seen", E.site.nunique(), "not seen", B.site.nunique()); print("OUT hours", HRS.tolist()); print("OUT curve, Nov-Apr", g[0].round(2).tolist(), "May-Oct", g[1].round(2).tolist()); print("OUT curve the unseen stations would give, Nov-Apr", curve(B)[0].round(2).tolist(), "May-Oct", curve(B)[1].round(2).tolist()); print(B.pivot_table(index=["warm", "site"], columns="jst", values="e").round(2).to_string())
    def say(tag, a, b): d = a.join(b, rsuffix="1"); r = 1 - d.e1.mean() / d.e.mean(); s = d.groupby("site")[["e", "e1"]].mean(); print("OUT", tag, "error %.2f -> %.2f points (%.0f %% less), better at %d of %d" % (d.e.mean(), d.e1.mean(), 100 * r, (s.e1 < s.e).sum(), len(s))); return r, (s.e1 < s.e).mean(), d
    a, b, _ = say("V1 unseen mountain stations", err(B, zero), err(B, g)); [say("   of these, half-year %d" % w, err(B[B.warm == w], zero), err(B[B.warm == w], g)) for w in (0, 1)]; c_, d_, d = say("V2 seen places, left out", err(E, zero), pd.concat([err(E[E.site == s], curve(E[E.site != s])) for s in E.site.unique()])); print("OUT GATES V1", bool(a >= .1 and b >= .6), "V2", bool(c_ >= .2 and d_ >= .7)); print(d[["e", "e1"]].round(2).to_string())


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
