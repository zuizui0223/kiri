"""Real fog, eleventh stage: mountains with photographs of a slope take the measured values, the others get a range (docs/REALFOG11_PLAN.md). check | maps"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
NAME = {60: "Yakushima", 58: "Aso", 59: "Kirishima", 101: "Kuju", 68: "Daisen"}; HR = np.array([6, 9, 12, 15, 18]); SD = np.array([1, .1, .5, *[.5] * 5]); KY = [60, 58, 59, 101]


def cells(M):
    """Mean share seen and mean of v1.1 by half-year, hour and elevation band; photographs count once however many bands they show."""
    M = M.assign(warm=M.t0.dt.month.between(5, 10), hr=M.t0.dt.hour); M = M[M.hr.isin(HR)]; q = M.groupby(["warm", "hr", "h"]).agg(n=("seen", "size"), seen=("seen", "mean"), v=("v11", "mean")).reset_index(); q["w"] = q.n / q.groupby(["warm", "hr"]).h.transform("size"); return q


def delta(p, warm, hr, h, mid):
    """The shift in log-odds; hours without photographs lie between 18 h and 6 h."""
    c = np.interp(np.asarray(hr) % 24 + np.where(np.asarray(hr) % 24 < 6, 24, 0), [6, 9, 12, 15, 18, 30], [*p[3:], p[3]]); return p[0] + p[1] * (h - mid) / 100 + p[2] * (np.asarray(warm, float) - .5) + c


def fit(M):
    q = cells(M); r = (q.h.min(), q.h.max()); mid = sum(r) / 2; L0 = lo(q.v); f = lambda p: (lambda s: -(q.w * (q.seen * np.log(s) + (1 - q.seen) * np.log(1 - s))).sum())(np.clip(si(L0 + delta(p, q.warm, q.hr, q.h, mid)), 1e-6, 1 - 1e-6)) + .5 * ((p / SD) ** 2).sum()  # noqa: E731
    return dict(p=minimize(f, np.zeros(8), method="BFGS").x, mid=mid, r=r, warm=sorted(q.warm.unique().tolist()))


def put(M, F): return si(lo(M.v11) + delta(F["p"], M.t0.dt.month.between(5, 10), M.t0.dt.hour, np.clip(M.h, *F["r"]), F["mid"]))


def level(F, M):
    """The shift averaged over the hours and half-years seen, at the middle of the slope."""
    q = cells(M).drop_duplicates(["warm", "hr"]); return float(delta(F["p"], q.warm, q.hr, F["mid"], F["mid"]).mean())


def reach(km): return np.clip((15 - km) / 9, 0, 1)


def check():
    """K1-K4."""
    import cloudline as c, realfog9 as r9, realfog10 as r10, rasterio as rio
    from realfog import isd
    M = r9.table(); M = M[M.t0.dt.hour.isin(HR)].copy(); M["y"] = M.t0.dt.year; M["fit"] = np.nan; print("OUT photographs by year", {NAME[n]: g.groupby("y").t.nunique().to_dict() for n, g in M.groupby("cam")})
    for n, g in M.groupby("cam"):
        for y in g.y.unique(): M.loc[(M.cam == n) & (M.y == y), "fit"] = put(g[g.y == y], fit(g[g.y != y]))
    R = {}
    for k in ("v11", "fit"):
        T = r10.table(M[M.t0.dt.hour.isin([9, 12, 15])], k); a = T.loc[[NAME[n] for n in KY]]; e = np.r_[abs(a.topM - a.top), abs(a.midM - a.mid)]; dp = (T.h15M - T.h9M) - (T.h15 - T.h9); R[k] = dict(level=e.mean(), yaku=max(abs(a.topM - a.top)["Yakushima"], abs(a.midM - a.mid)["Yakushima"]), pm=abs(dp[a.index]).mean(), ratios=int(a.ratio.between(.67, 1.5).sum()), auc=a.auc.mean()); print("OUT", k, "one year left out", {x: round(float(v), 2) for x, v in R[k].items()}, "afternoon change minus seen", dp.round(1).to_dict()); print(T.round(2).to_string())
    print("OUT K1", bool(R["fit"]["level"] <= 3 and R["fit"]["yaku"] <= 5), "K2", bool(R["fit"]["pm"] <= 3.5), "K3", R["fit"]["ratios"] == 4)
    for k in ("v11", "fit"): q = M[M.t0.dt.hour.isin([6, 18])].groupby(["cam", M.t0.dt.hour])[["seen", k]].mean().mul(100).round(1); print("OUT 6 h and 18 h", k, {(NAME[a], b): tuple(v) for (a, b), v in zip(q.index, q.to_numpy().tolist())})
    F = {n: fit(g) for n, g in M.groupby("cam")}; A = {n: level(F[n], M[M.cam == n]) for n in F}; s = float(np.sqrt(np.mean(np.square(list(A.values()))))); print("OUT shift of each mountain (log-odds)", {NAME[n]: round(v, 2) for n, v in A.items()}, "size of the mountains' own habits %.2f" % s); print("OUT parameters", {NAME[n]: [round(float(v), 2) for v in F[n]["p"]] for n in F}, "elevations", {NAME[n]: F[n]["r"] for n in F})
    st = pd.read_pickle(G1("ps/**/st.pkl")); st = st[st.s.astype(str).str.startswith("47821")].iloc[0]; g = r9.centre(58, c.POS); km = float(np.hypot((st.lat - g[0]) * 111.2, (st.lon - g[1]) * 111.32 * np.cos(np.radians(g[0])))); w = float(reach(km)); L = []
    for y in range(2005, 2015):
        x = isd((y, "47821099999"))
        if x is not None: x = x.dropna(subset=["vis"]).drop_duplicates("t"); L.append(x)
    S = pd.concat(L); j = S.t + pd.Timedelta("9h"); S["warm"], S["hr"], S["f"] = j.dt.month.between(5, 10), j.dt.hour, S.vis < 1000; S = S[S.hr % 3 == 0]; ob = S.groupby(["warm", "hr"]).f.mean(); D = Path(G1("v11/**/*_fog_by_hour_may-oct.tif")).parent; O = []
    for warm, nm in ((True, "may-oct"), (False, "nov-apr")):
        with rio.open(D / f"RealFog_Japan_v1.1_fog_by_hour_{nm}.tif") as f: i, k = f.index(st.lon, st.lat); a = f.read(window=((i - 1, i + 2), (k - 1, k + 2))).astype(float); a[a == 65535] = np.nan; a *= 1e-4; b = f.descriptions
        for n in range(8): v = float(np.nanmean(a[n])); O.append((warm, 3 * n, ob[(warm, 3 * n)], v, float(si(lo(v) + w * delta(F[58]["p"], warm, 3 * n, np.clip(st.e, *F[58]["r"]), F[58]["mid"])))))
    O = pd.DataFrame(O, columns=["warm", "hr", "station", "v11", "fit"]); e = O.assign(a=abs(O.v11 - O.station), b=abs(O.fit - O.station)); print("OUT bands", b[:3], "station %.1f km from the slope, weight %.2f, elevation %d" % (km, w, st.e)); print((O.set_index(["warm", "hr"]) * 100).round(1).T.to_string()); nt = e.hr.isin([21, 0, 3]); print("OUT K4 mean difference at Asosan: v1.1 %.1f, fitted %.1f" % (100 * e.a.mean(), 100 * e.b.mean()), bool(e.b.mean() <= e.a.mean() + .005), "| night v1.1 %.1f fitted %.1f" % (100 * e.a[nt].mean(), 100 * e.b[nt].mean()), "| mean share station %.1f v1.1 %.1f fitted %.1f" % tuple(100 * O[k].mean() for k in ("station", "v11", "fit"))); rng = np.random.default_rng(11); B = {}
    for n, g in M.groupby("cam"):
        wk = g.t0.dt.to_period("W").astype(str); G = {k: x for k, x in g.groupby(wk)}; K = list(G); B[n] = np.array([fit(pd.concat([G[K[i]] for i in rng.integers(0, len(K), len(K))]))["p"] for _ in range(100)])
    print("OUT uncertainty of the shift after fitting (sd, log-odds)", {NAME[n]: round(float(np.std([delta(p, True, 12, F[n]["mid"], F[n]["mid"]) for p in B[n]])), 2) for n in B}); import pickle; Path("r11").mkdir(exist_ok=True); pickle.dump(dict(F=F, A=A, s=s, B=B, pos={n: r9.centre(n, c.POS) for n in F}), open("r11/fit.pkl", "wb")); M.to_pickle("r11/loyo.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
