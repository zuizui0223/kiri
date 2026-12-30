"""A of docs/REALFOG27_PLAN.md: the piece of the high mountains of central Honshu (-0.50 in log-odds) at a mountain and in years that were not used to choose it."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage25 as s5, realfog10 as r10


def piece():
    M = pd.read_pickle(s5.G1("r25/**/new.pkl")); Q = M[M.t0.dt.hour.isin([9, 12, 15])].copy(); Q["v12"] = s5.si(s5.lo(Q.v11) - .50); E = {}
    for k in ("v11", "v12"): T = r10.table(Q, k); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; E[k] = float(T.error.iloc[0]); print("OUT", k); print(T.round(2).to_string())
    a = pickle.load(open(s5.G1("r25/**/new_fit.pkl"), "rb"))["A"]; a = float(a[83]); f = lambda v: 100 * (v.v12.mean() - v.seen.mean()); c = s5.ci(Q, f); print("OUT A1", bool(E["v12"] < E["v11"] and E["v12"] <= 5), {k: round(v, 1) for k, v in E.items()}, "A2", bool(-.84 <= a <= -.16), "shift %.2f" % a, "| all bands with the piece: difference %.1f (95 %% %.1f to %.1f)" % (f(Q), *c)); Y = Q.assign(y=Q.t0.dt.year, hr=Q.t0.dt.hour)
    print("OUT by year"); print((100 * Y.groupby("y")[["seen", "v11", "v12"]].mean()).round(1).assign(n=Y.groupby("y").t.nunique()).to_string()); print("OUT by hour"); print((100 * Y.groupby("hr")[["seen", "v11", "v12"]].mean()).round(1).to_string()); print("OUT by month"); print((100 * Y.groupby(Y.t0.dt.month)[["seen", "v11", "v12"]].mean()).round(1).to_string()); print("OUT by band"); print((100 * Y.groupby("h")[["seen", "v11", "v12"]].mean()).round(1).to_string())


def four():
    """The decision on the piece of the high mountains with four mountains, one left out; and the same slope of Aso in two periods."""
    A = pd.concat([pd.read_pickle(f) for f in (s5.G1("r14/**/ten.pkl"), s5.G1("r25/**/new.pkl"), s5.G1("r27/**/new.pkl"))], ignore_index=True); A["hr"], A["y"] = A.t0.dt.hour, A.t0.dt.year; A = A[A.hr.isin([9, 12, 15]) & A.t0.dt.month.between(5, 10)]; K = (93, 97, 92, 83)
    def sh(g):                                                                                     # one shift that makes the mean of the hourly v1.1 equal to the photographs
        from scipy.optimize import brentq
        return brentq(lambda a: float((s5.si(s5.lo(g.v11) + a) - g.seen).mean()), -4, 4)
    def er(g, a): v = s5.si(s5.lo(g.v11) + a); hs = np.sort(g.h.unique()); return float(np.mean([100 * abs(v[g.h.isin(b)].groupby(g.h).mean().mean() - g[g.h.isin(b)].groupby("h").seen.mean().mean()) for b in (hs[-2:], np.array_split(hs, 3)[1])]))
    G = {n: A[A.cam == n] for n in K}; S = {n: sh(g) for n, g in G.items()}; R = pd.DataFrame([dict(name=s5.NM[n], photos=g.t.nunique(), seen=100 * g.seen.mean(), v11=100 * g.v11.mean(), shift=S[n], others=np.mean([S[k] for k in K if k != n]), e_v11=er(g, 0), e_borrowed=er(g, np.mean([S[k] for k in K if k != n])), e_mean4=er(g, np.mean(list(S.values()))), e_half=er(g, np.mean([S[k] for k in K if k != n]) / 2)) for n, g in G.items()]); print("OUT four mountains"); print(R.round(2).to_string(index=False)); a, b = R.e_v11.mean(), R.e_borrowed.mean(); print("OUT rule 1", bool(b <= .8 * a), "%.2f -> %.2f" % (a, b), "rule 2", int((R.e_borrowed < R.e_v11).sum()), "of 4", "rule 3", bool(R.e_borrowed.max() < R.e_v11.max()), "%.2f %.2f" % (R.e_v11.max(), R.e_borrowed.max()), "| mean shift %.2f, sd %.2f" % (np.mean(list(S.values())), np.std(list(S.values()), ddof=1)), "| half of the borrowed shift %.2f" % R.e_half.mean())
    print("OUT shift by mountain and year", {s5.NM[n]: {int(y): round(sh(v), 2) for y, v in g.groupby("y") if v.t.nunique() >= 25} for n, g in G.items()})
    print("OUT cameras in the table", sorted(A.cam.unique().tolist())); P = pd.read_pickle(s5.G1("dr2/**/patches.pkl")); import realfog14 as r14; O = r14.rows(1058, P, r14.npz("cu/**/m_*.npz"), r14.ratios()); O["hr"], O["y"] = O.t0.dt.hour, O.t0.dt.year; O = O[O.hr.isin([9, 12, 15]) & O.t0.dt.month.between(5, 10)]; N = A[A.cam == 58]; hs = sorted(set(O.h) & set(N.h)); O, N = O[O.h.isin(hs)], N[N.h.isin(hs)]; bo = lambda g: (lambda D, r: np.quantile([sh(pd.concat([D[k] for k in r.integers(0, len(D), len(D))])) for _ in range(200)], [.025, .975]).round(2).tolist())([v for _, v in g.groupby(g.t0.dt.normalize())], np.random.default_rng(1)); print("OUT Aso, the same slope, bands", hs); print("OUT 2011-2014: photographs", O.t.nunique(), "seen %.1f v1.1 %.1f shift %.2f" % (100 * O.seen.mean(), 100 * O.v11.mean(), sh(O)), bo(O), {int(y): round(sh(v), 2) for y, v in O.groupby("y") if v.t.nunique() >= 25}); print("OUT 2023-2026: photographs", N.t.nunique(), "seen %.1f v1.1 %.1f shift %.2f" % (100 * N.seen.mean(), 100 * N.v11.mean(), sh(N)), bo(N), {int(y): round(sh(v), 2) for y, v in N.groupby("y") if v.t.nunique() >= 25})


def aso():
    """The piece of Aso (half way to the new formula), chosen with 2023-2026, on the photographs of 2011-2014."""
    import realfog14 as r14
    from scipy.spatial import cKDTree
    P = pd.read_pickle(s5.G1("dr2/**/patches.pkl")); O = r14.rows(1058, P, r14.npz("cu/**/m_*.npz"), r14.ratios()); O["hr"], O["warm"] = O.t0.dt.hour, O.t0.dt.month.between(5, 10); O = O[O.hr.isin([9, 12, 15])].copy(); a = np.load(s5.G1("k21o/**/improved.npz")); G = pd.read_pickle(s5.G1("land/**/jp.pkl")); G = G[G.z >= 600].reset_index(drop=True); tr = cKDTree(np.c_[a["la"], a["lo"]]); S = {}
    for h in np.sort(O.h.unique()):
        y, x, R = s5.centre(58); k = np.flatnonzero(np.hypot((G.la - y) * 111200, (G.lo - x) * 111320 * np.cos(np.radians(y))) <= R); w = np.exp(-.5 * ((G.z.to_numpy()[k] - h) / 50) ** 2); w /= w.sum(); q = tr.query(np.c_[G.la.iloc[k], G.lo.iloc[k]])[1]
        for wm in (False, True):
            for hh, hr in enumerate((9, 12, 15)): S[h, wm, hr] = float(np.nansum(a["shift"][2, int(wm), hh, q] * w))
    O["s"] = [S[v] for v in zip(O.h, O.warm, O.hr)]; T = []
    for (wm, hr), g in O.groupby(["warm", "hr"]):
        hs = np.sort(g.h.unique())
        for tag, b in (("top", hs[-2:]), ("mid", np.array_split(hs, 3)[1])): v = g[g.h.isin(b)]; f = lambda k: 100 * v.assign(q=s5.si(s5.lo(v.v11) + k * v.s)).groupby("h").q.mean().mean(); T.append(dict(warm=wm, hour=hr, part=tag, n=v.t.nunique(), seen=100 * v.groupby("h").seen.mean().mean(), v11=f(0), half=f(.5), full=f(1), shift=v.s.mean()))  # noqa: B023, E731
    T = pd.DataFrame(T); print("OUT Aso 2011-2014, 9, 12, 15 h"); print(T.round(2).to_string(index=False)); e = {k: float((T[k] - T.seen).abs().mean()) for k in ("v11", "half", "full")}; print("OUT error", {k: round(v, 2) for k, v in e.items()}, "keep the piece", bool(e["half"] < e["v11"]))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
