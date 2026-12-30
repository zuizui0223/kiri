"""Accuracy at mountains never used, and what research the data can carry (docs/REALFOG25_PLAN.md).  new | use | learn"""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c, realfog10 as r10, realfog11 as r11, realfog14 as r14
G1, lo, si = c.G1, r11.lo, r11.si; N15 = {98: "Tateyama", 97: "Hiuchi", 92: "Hiuchigatake"}; r14.NM.update(N15); r14.H.update({98: 720, 97: 720, 92: 540}); r14.FACE.update({98: 272, 97: 124, 92: 141}); r10.NM.update(r14.NM); NM = r14.NM


def ci(g, f, n=300, seed=3):
    d = g.t0.dt.normalize(); D = {k: v for k, v in g.groupby(d)}; K = list(D); r = np.random.default_rng(seed); return np.quantile([f(pd.concat([D[K[i]] for i in r.integers(0, len(K), len(K))])) for _ in range(n)], [.025, .975])


def new(use="98,97,92"):
    """A: v1.1 at the three slopes at the hours of the photographs; the range given for places without photographs."""
    R = r14.ratios(); P = pd.read_pickle(G1("dr15/**/patches.pkl")); P["p_old"] = P.p; X = r14.npz("cv/**/m_*.npz"); M = pd.concat([r14.rows(int(n), P, X, R) for n in use.split(",")], ignore_index=True); Q = M[M.t0.dt.hour.isin([9, 12, 15])]; print("OUT photographs at 9, 12, 15 h", {NM[n]: int(v) for n, v in Q.groupby("cam").t.nunique().items()}, "distance", {NM[n]: round(v, 1) for n, v in M.groupby("cam").d.median().items()}); T = r10.table(Q, "v11"); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; print(T.round(2).to_string())
    for n, g in Q.groupby("cam"): f = lambda v: 100 * (v.v11.mean() - v.seen.mean()); a, b = ci(g, f); print("OUT", NM[n], "all bands: photographs %.1f v1.1 %.1f, difference %.1f (95 %% %.1f to %.1f); hidden before the distance correction %.1f" % (100 * g.seen.mean(), 100 * g.v11.mean(), f(g), a, b, 100 * g.hid.mean()))  # noqa: E731
    F = {n: r11.fit(g) for n, g in M[M.t0.dt.hour.isin(r11.HR)].groupby("cam")}; a = {n: r11.level(F[n], M[M.cam == n]) for n in F}; print("OUT shift in log-odds", {NM[n]: round(v, 2) for n, v in a.items()}, "| inside 0.40:", sum(abs(v) <= .40 for v in a.values()), "inside 0.88:", sum(abs(v) <= .88 for v in a.values()), "of", len(a)); by = 100 * Q.groupby(["cam", Q.t0.dt.month])[["seen", "v11"]].mean(); print("OUT by month"); print(by.unstack(0).round(0).to_string()); print("OUT A: error <= 10", {i: bool(v <= 10) for i, v in T.error.items()}, "mean %.1f" % T.error.mean(), "AUC >= .80", {i: bool(v >= .8) for i, v in T.auc.items()}, "ratio", {i: bool(.67 <= v <= 1.5) for i, v in T.ratio.items()}); Path("r25").mkdir(exist_ok=True); M.to_pickle("r25/new.pkl"); pickle.dump(dict(F=F, A=a), open("r25/new_fit.pkl", "wb"))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
