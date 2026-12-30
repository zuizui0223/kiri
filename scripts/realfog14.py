"""Real fog, fourteenth stage: RealFog v1.1 against ten slopes read with the image model, and Aso in the hours of its station (docs/REALFOG14_PLAN.md). aso | ten"""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c, realfog10 as r10, realfog11 as r11
from realfog6 import ramp
G1, lo, si = c.G1, r11.lo, r11.si; NM = {60: "Yakushima", 58: "Aso", 59: "Kirishima", 101: "Kuju", 68: "Karasugasen", 100: "Daisenji side", 99: "Hiruzen", 93: "Hotaka", 80: "Bandai", 74: "Rausu", 1058: "Aso 2011-14"}; H = {100: 720, 99: 720, 1058: 720, 101: 720, 93: 540, 80: 540, 74: 720, 68: 540, 60: 540, 58: 540, 59: 540}; r10.NM.update(NM); STN = "47821099999"


def ratios():
    R = [c.ratio(STN, range(2005, 2015)), c.ratio("47818099999", range(2013, 2023)), c.ratio("47690099999", range(2013, 2023))]; return lambda no, d, w: R[0](d, w) if no in (60, 58, 59, 101, 1058) else np.mean([f(d, w) for f in R], 0)


def rows(no, D, X, R):
    """Hidden (image model), fog after the correction for distance, v1.1 at the same hour, by elevation band."""
    t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])) + pd.Timedelta("9h"); fog = np.concatenate([x["fog"] for x in X]); n, z = X[0]["no"], X[0]["z"]; D = D[(D.cam == no) & D.p.notna()].copy(); D["t0"] = D.t.dt.floor("h"); L, _ = c.patches(no, 960, H[no]); d = c.elevation(no, 960, H[no])[1]; D["d"] = D.pid.map({u: float(np.median(d[L == u])) / 1000 for u in np.unique(L[L > 0])}); q = np.flatnonzero(n == (58 if no == 1058 else no)); o = []
    for h in np.sort(D.h.unique()): w = np.exp(-.5 * ((z[q] - h) / 50) ** 2); w /= w.sum(); o.append(pd.DataFrame(dict(h=h, t0=t, v11=fog[:, q] @ w, zm=float(z[q] @ w), **dict(zip(("rain", "u", "v", "lcl", "cb"), np.concatenate([x["met"][:, q].mean(1) for x in X]).T)))))
    D = D.merge(pd.concat(o), on=["h", "t0"]); w = D.t0.dt.month.between(5, 10).to_numpy(); D["hid"], D["old"] = (D.p > .5).astype(float), (D.p_old > .5).astype(float); r = R(no, D.d.to_numpy(float), w); D["seen"], D["seenold"] = D.hid * r, D.old * r; return D


def npz(pat): return [dict(np.load(f)) for f in sorted(glob.glob(pat, recursive=True))]


def aso():
    """T1: the slope of Nekodake at the height of the Asosan station, in the hours of the station."""
    from realfog import isd
    R = ratios(); P = pd.read_pickle(G1("dr2/**/patches.pkl")); D = rows(1058, P, npz("cu/**/m_*.npz"), R); S = []
    for y in range(2011, 2015):
        x = isd((y, STN))
        if x is not None: S.append(x.dropna(subset=["vis"]).drop_duplicates("t")[["t", "vis"]])
    S = pd.concat(S).sort_values("t"); S["ts"] = S.t + pd.Timedelta("9h"); print("OUT station reports", len(S), "by hour", S.ts.dt.hour.value_counts().sort_index().to_dict()); B = D[D.h.between(1050, 1250)].groupby("t").agg(hid=("hid", "mean"), old=("old", "mean"), seen=("seen", "mean"), v11=("v11", "mean"), d=("d", "mean")).reset_index().sort_values("t"); B["t"] = B.t.astype("datetime64[ns]"); S["ts"] = S.ts.astype("datetime64[ns]"); M = pd.merge_asof(B, S[["ts", "vis"]], left_on="t", right_on="ts", direction="nearest", tolerance=pd.Timedelta("65min")).dropna(subset=["vis"]); M["gap"] = abs((M.t - M.ts).dt.total_seconds()) / 60; print("OUT photographs with a report", len(M), "of", len(B), "gap in minutes", M.gap.describe()[["mean", "50%", "max"]].round(0).to_dict(), "distance of the slope %.1f km" % M.d.mean()); M["fog"], M["short"] = (M.vis < 1000).astype(float), (M.vis < 1000 * M.d).astype(float); M["warm"], M["hr"] = M.t.dt.month.between(5, 10), (M.t + pd.Timedelta("30min")).dt.floor("3h").dt.hour; day = M.t.dt.normalize(); G = {k: g for k, g in M.groupby(day)}; K = list(G); rng = np.random.default_rng(14)
    def line(m, tag): a, b = m.hid > .5, m.short > .5; po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); print("OUT", tag, "n", len(m), "| slope hidden %.1f, station visibility below that distance %.1f | slope fog %.1f, station fog %.1f, v1.1 at the slope %.1f | hour by hour agreement %.2f kappa %.2f" % (100 * m.hid.mean(), 100 * m.short.mean(), 100 * m.seen.mean(), 100 * m.fog.mean(), 100 * m.v11.mean(), po, (po - pe) / (1 - pe)), "slope only %.1f station only %.1f" % (100 * (a & ~b).mean(), 100 * (b & ~a).mean()))
    line(M, "all"); [line(M[M.warm == w], "May-Oct" if w else "Nov-Apr") for w in (True, False)]; [line(M[M.hr == h], f"about {h} h") for h in sorted(M.hr.unique())]; line(M[M.gap <= 20], "within 20 minutes"); b = [(lambda m: 100 * (m.seen.mean() - m.fog.mean()))(pd.concat([G[K[i]] for i in rng.integers(0, len(K), len(K))])) for _ in range(500)]; e = 100 * (M.seen.mean() - M.fog.mean()); print("OUT T1 slope fog minus station fog %.1f points (95%% %.1f to %.1f)" % (e, *np.quantile(b, [.025, .975])), "within 3 points", bool(abs(e) <= 3)); Path("r14").mkdir(exist_ok=True); M.to_pickle("r14/aso.pkl"); D.to_pickle("r14/rows1058.pkl")


def ten():
    """v1.1 at ten slopes; the shifts; the fit of the eleventh stage again with the new readings."""
    R = ratios(); P = pd.read_pickle(G1("dr2/**/patches.pkl")); L = []; A = {"m": npz("cm/**/m_*.npz"), "t": npz("ct/**/m_*.npz"), "u": npz("cu/**/m_*.npz")}
    for n, k in ((60, "m"), (58, "m"), (59, "m"), (101, "m"), (68, "t"), (100, "u"), (99, "u"), (93, "t"), (80, "t"), (74, "t")): L.append(rows(n, P, A[k], R))
    M = pd.concat(L, ignore_index=True); M = M[M.t0.dt.hour.isin(r11.HR)]; Q = M[M.t0.dt.hour.isin([9, 12, 15])]; print("OUT photographs", {NM[n]: int(v) for n, v in M.groupby("cam").t.nunique().items()}, "distance", {NM[n]: round(v, 1) for n, v in M.groupby("cam").d.median().items()})
    for k, tag in (("seenold", "old reading"), ("seen", "image model")):
        T = r10.table(Q.assign(seen=Q[k], hid=Q.old if k == "seenold" else Q.hid), "v11"); e = np.r_[abs(T.topM - T.top), abs(T.midM - T.mid)]; dp = (T.h15M - T.h9M) - (T.h15 - T.h9); print("OUT v1.1 against the", tag, "level error %.1f, without Yakushima %.1f, afternoon change error %.1f, ratios in range %d of %d, AUC %.3f" % (e.mean(), np.mean(np.r_[abs(T.topM - T.top)[T.index != "Yakushima"], abs(T.midM - T.mid)[T.index != "Yakushima"]]), abs(dp).mean(), T.ratio.between(.67, 1.5).sum(), len(T), T.auc.mean())); print(T.round(2).to_string())
    F = {n: r11.fit(g) for n, g in M.groupby("cam")}; a = {NM[n]: r11.level(F[n], M[M.cam == n]) for n in F}; v = np.array(list(a.values())); print("OUT shifts", {k: round(x, 2) for k, x in a.items()}, "mean %.2f size %.2f, without Yakushima %.2f" % (v.mean(), np.sqrt((v ** 2).mean()), np.sqrt(np.mean([x ** 2 for k, x in a.items() if k != "Yakushima"])))); print("OUT hour terms (6, 9, 12, 15, 18 h)", {NM[n]: [round(float(x), 2) for x in F[n]["p"][3:]] for n in F}); M["y"], M["fit"] = M.t0.dt.year, np.nan
    for n, g in M.groupby("cam"):
        for y in g.y.unique():
            if g.y.nunique() > 1: M.loc[(M.cam == n) & (M.y == y), "fit"] = r11.put(g[g.y == y], r11.fit(g[g.y != y]))
    T = r10.table(M[M.t0.dt.hour.isin([9, 12, 15])], "fit"); dp = (T.h15M - T.h9M) - (T.h15 - T.h9); print("OUT fitted, one year left out: level error %.1f, afternoon %.1f, ratios %d of %d" % (np.mean(np.r_[abs(T.topM - T.top), abs(T.midM - T.mid)]), abs(dp).mean(), T.ratio.between(.67, 1.5).sum(), len(T))); print(T.round(2).to_string()); Path("r14").mkdir(exist_ok=True); pickle.dump(dict(F=F, A={n: a[NM[n]] for n in F}), open("r14/fit.pkl", "wb")); M.to_pickle("r14/ten.pkl")



FACE = {60: 151, 58: 176, 59: 291, 101: 323, 68: 125, 100: 346, 99: 225, 93: 187, 80: 358, 74: 151}        # direction the photographed slope faces (towards the camera), degrees


def more():
    """Items 5 and 6 of the plan: reach between neighbouring slopes, and the error at a mountain left out against the number of mountains learnt from."""
    from itertools import combinations
    import realfog8 as r8, realfog9 as r9
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    M = pd.read_pickle(G1("r14/**/ten.pkl")); F = pickle.load(open(G1("r14/**/fit.pkl"), "rb"))["F"]; P = {n: (c.POS[n][0] + c.VIEW[n][1] * np.cos(np.radians(c.VIEW[n][0])) / 111200, c.POS[n][1] + c.VIEW[n][1] * np.sin(np.radians(c.VIEW[n][0])) / (111320 * np.cos(np.radians(c.POS[n][0])))) for n in F}; day = M.t0.dt.hour.isin([9, 12, 15])
    def err(g, k): T = r10.table(g[g.t0.dt.hour.isin([9, 12, 15])], k); return np.nanmean([abs(T.topM - T.top), abs(T.midM - T.mid)])
    for a in F:
        for b in F:
            km = np.hypot((P[a][0] - P[b][0]) * 111.2, (P[a][1] - P[b][1]) * 111.32 * np.cos(np.radians(P[a][0])))
            if a == b or km > 30: continue
            g = M[M.cam == b].copy(); g["x"] = r11.put(g, F[a]); e0, e1 = err(g, "v11"), err(g, "x"); print("OUT reach", NM[a], "->", NM[b], "%.1f km, level error %.1f -> %.1f" % (km, e0, e1), "25 %% smaller: %s" % bool(e1 <= .75 * e0))
    M["p0"] = si(lo(M.v11) - ramp(M.zm.to_numpy(float), "c")); sh = dict(zip(P, r8.sea([v[0] for v in P.values()], [v[1] for v in P.values()]))); la, lo_ = M.cam.map({n: v[0] for n, v in P.items()}).to_numpy(), M.cam.map({n: v[1] for n, v in P.items()}).to_numpy(); f = np.radians(M.cam.map(FACE).to_numpy(float)); X = pd.DataFrame(dict(L0=lo(M.p0), z=M.h / 1000, lcl=np.clip((M.lcl - M.h) / 1000, -2, 3), cb=np.clip((M.cb - M.h) / 1000, -2, 3), rain=M.rain, wind=np.hypot(M.u, M.v), up=-(M.u * np.sin(f) + M.v * np.cos(f)), sun=r9.sun(M.t0 - pd.Timedelta("9h"), la, lo_), sea=M.cam.map(sh))).to_numpy(float); seen, cam = M.seen.to_numpy(float), M.cam.to_numpy(); N = {n: (cam == n).sum() for n in F}; rng = np.random.default_rng(15); near = [n for n in F if n not in (80, 74)]; print("OUT v1.1 at the eight near slopes: level error %.1f" % np.mean([err(M[M.cam == n], "v11") for n in near])); out = []
    def learn(C):
        k = np.isin(cam, C); w = np.array([1 / N[n] for n in cam[k]]); w = w / w.mean(); r = seen[k]; A = np.r_[X[k], X[k]]; y = np.r_[np.ones(k.sum()), np.zeros(k.sum())]; w = np.r_[w * r, w * (1 - r)]; q = w > 0; return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(A[q], y[q], logisticregression__sample_weight=w[q])
    for m in near:
        g = M[M.cam == m].copy(); O = [n for n in F if n != m]
        for k in (2, 4, 6, 8, 9):
            S = list(combinations(O, k)); S = [S[i] for i in rng.permutation(len(S))[:20]]
            for C in S: g["x"] = learn(C).predict_proba(X[cam == m])[:, 1]; T = r10.table(g[g.t0.dt.hour.isin([9, 12, 15])], "x").iloc[0]; out.append(dict(m=NM[m], k=k, level=np.mean([abs(T.topM - T.top), abs(T.midM - T.mid)]), pm=abs((T.h15M - T.h9M) - (T.h15 - T.h9)), auc=T.auc))
        print("OUT done", NM[m], flush=True)
    O = pd.DataFrame(out); print("OUT error at the mountain left out by the number of mountains learnt from"); print(O.groupby(["m", "k"])[["level", "pm", "auc"]].mean().groupby("k").mean().round(3).to_string()); print(O[O.k == 9].set_index("m").round(2).to_string()); Path("r14").mkdir(exist_ok=True); O.to_pickle("r14/curve.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
