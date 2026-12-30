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



def near(km): return np.clip((5 - km) / 2, 0, 1)                                                    # 4.2 km away, on the other side of Daisen, the fitted values were better in both directions; 7.7 and 9.3 km away worse (fourteenth stage)


def maps():
    """Candidate layers: v1.1 moved to the photographs within about 4 km of the middle of a photographed slope, and the range that the mountains' own habits leave everywhere else."""
    import pickle, shutil, rasterio as rio
    from scipy.stats import t as tt
    import cloudline as c; K = pickle.load(open(G1("r14/**/fit.pkl"), "rb")); far = (80, 74); K["F"], K["A"] = ({n: v for n, v in K[k].items() if n not in far} for k in "FA"); NAME.update({100: "Daisenji side", 99: "Hiruzen", 93: "Hotaka"}); K["pos"] = {n: (c.POS[n][0] + c.VIEW[n][1] * np.cos(np.radians(c.VIEW[n][0])) / 111200, c.POS[n][1] + c.VIEW[n][1] * np.sin(np.radians(c.VIEW[n][0])) / (111320 * np.cos(np.radians(c.POS[n][0])))) for n in K["F"]}; a = np.array(list(K["A"].values())); K["s"] = float(np.sqrt((a ** 2).mean())); print("OUT shifts", {NAME[n]: round(v, 2) for n, v in K["A"].items()}, "size %.2f" % K["s"]); D = Path(G1("v11/**/*_fog_by_hour_may-oct.tif")).parent; O = Path("rf12"); O.mkdir(exist_ok=True); q68, q95 = tt.ppf([.84, .975], len(a)) * K["s"]; print("OUT range in log-odds: 68%% %.2f, 95%% %.2f" % (q68, q95)); E = np.zeros(0)
    with rio.open(D / "RealFog_Japan_v1.1_fog_by_hour_may-oct.tif") as f: prof, T, sh = f.profile, f.transform, f.shape
    la, lo_ = T.f + T.e * (np.arange(sh[0]) + .5), T.c + T.a * (np.arange(sh[1]) + .5); W = {}; Z = pd.read_pickle(G1("land/**/jp.pkl")); z = np.full(sh, np.nan, np.float32); z[Z.i.astype(int), Z.j.astype(int)] = Z.z
    for n, (a, b) in K["pos"].items(): km = np.hypot((la[:, None] - a) * 111.2, (lo_[None] - b) * 111.32 * np.cos(np.radians(a))); W[n] = near(km).astype(np.float32)
    def rd(nm):
        with rio.open(D / f"RealFog_Japan_v1.1_{nm}.tif") as f: a = f.read(); return np.where(a == 65535, np.nan, a * 1e-4).astype(np.float32), f.descriptions
    def wr(nm, a, d, tags={}):
        p = {**prof, "count": len(a), "dtype": "uint16", "nodata": 65535, "compress": "deflate", "predictor": 2}
        with rio.open(O / f"RealFog_Japan_v1.2-candidate_{nm}.tif", "w", **p) as f:
            f.write(np.where(np.isfinite(a), np.round(np.clip(a, 0, 1) * 1e4), 65535).astype(np.uint16)); f.scales = [1e-4] * len(a); f.update_tags(**tags)
            for n, v in enumerate(d, 1): f.set_band_description(n, v or "")
    S0, S1 = {}, {}
    for warm, nm in ((True, "may-oct"), (False, "nov-apr")):
        a, d = rd(f"fog_by_hour_{nm}"); b = a.copy(); tot = sum(W[n] for n, F in K["F"].items() if warm in F["warm"]); shift = np.zeros_like(a)
        for n, F in K["F"].items():
            if warm not in F["warm"]: continue
            y, x = np.nonzero((W[n] > 0) & np.isfinite(a[0])); h = np.clip(z[y, x], *F["r"])
            for u in range(8): shift[u, y, x] += W[n][y, x] / np.maximum(tot[y, x], 1) * delta(F["p"], warm, 3 * u, h, F["mid"])
        k = np.abs(shift).max(0) > 0; b[:, k] = si(lo(a[:, k].astype(float)) + shift[:, k]); wr(f"fog_by_hour_{nm}", b, d); S0[warm], S1[warm] = a.mean(0), b.mean(0)
    Y, d = rd("fog"); ch = [lo(S1[w].astype(float)) - lo(S0[w].astype(float)) for w in (True, False)]; N = np.stack([si(lo(Y[0].astype(float)) + ch[0]), si(lo(Y[1].astype(float)) + ch[1])]); N = np.concatenate([N, N.mean(0, keepdims=True)]).astype(np.float32); same = np.nan_to_num(ch[0]) == 0; N[2] = np.where(same & (np.nan_to_num(ch[1]) == 0), Y[2], N[2]); wr("fog", N, d); m, dm = rd("fog_by_month"); wr("fog_by_month", np.stack([si(lo(m[i].astype(float)) + ch[0 if 5 <= i + 1 <= 10 else 1]) for i in range(12)]), dm); L = []
    fitted = np.stack([np.max([W[n] * (w in K["F"][n]["warm"]) for n in W], 0) for w in (True, False)])
    for i in range(2): s = np.where(fitted[i] >= .5, .25, 1); L += [si(lo(N[i].astype(float)) + v * s) for v in (-q95, -q68, q68, q95)]
    wr("fog_range", np.stack(L), [f"{a}, {b}" for a in ("May-October", "November-April") for b in ("lower 95%", "lower 68%", "upper 68%", "upper 95%")]); shutil.copy(D / "RealFog_Japan_v1.1_flag.tif", O / "RealFog_Japan_v1.2-candidate_flag.tif"); wr("photo_fitted_weight", fitted, ["May-October", "November-April"])
    for n in W:
        k = (W[n] == 1) & np.isfinite(N[0])
        for lo1, hi1 in ((1000, 1200), (1200, 1400), (1400, 1600), (1600, 1900)):
            u = k & (z >= lo1) & (z < hi1)
            if u.sum() >= 5: print("OUT", NAME[n], f"{lo1}-{hi1} m, pixels", int(u.sum()), "May-Oct v1.1 %.0f -> %.0f, Nov-Apr %.0f -> %.0f" % tuple(100 * np.nanmean(v[u]) for v in (Y[0], N[0], Y[1], N[1])), "range 68%% May-Oct %.0f-%.0f" % (100 * np.nanmean(L[1][u]), 100 * np.nanmean(L[2][u])))
    print("OUT changed pixels", int((np.abs(np.nan_to_num(N[0] - Y[0])) > .0005).sum()), "of", int(np.isfinite(Y[0]).sum()), "largest change %.1f points" % (100 * np.nanmax(np.abs(N[0] - Y[0])))); q = (z >= 1000) & np.isfinite(Y[0]) & (fitted[0] == 0); print("OUT elsewhere above 1,000 m: May-Oct mean %.0f, 68%% %.0f-%.0f, 95%% %.0f-%.0f" % tuple(100 * np.nanmean(v[q]) for v in (Y[0], L[1], L[2], L[0], L[3]))); st = {"Bandai": (29.020, 20.596), "Rausu": (50.144, 28.968)}; print("OUT range against the eye readings (never fitted)", {k: ("shift %.2f" % (lo(b / 100) - lo(a / 100)), "in 68%", bool(abs(lo(b / 100) - lo(a / 100)) <= q68), "in 95%", bool(abs(lo(b / 100) - lo(a / 100)) <= q95)) for k, (a, b) in st.items()})


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
