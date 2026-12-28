"""Is the cold-season (November-April) cloud pattern in the mountains different from May-October? EarthEnv monthly means (MODIS 1 km, 2000-2014). And the change of low cloud during the night in fog basins with its uncertainty. months | basins"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj


def months():
    from affine import Affine
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"]; X = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in range(1, 13)}; t = Affine(*X[5]["t"]); a = X[5]["a"]; r, c = ((la - t.f) / t.e).astype(int), ((lo - t.c) / t.a).astype(int); u, inv, n = np.unique(r * 100000 + c, return_inverse=True, return_counts=True); m_ = lambda v: np.bincount(inv, v) / n; la, lo, z = m_(la), m_(lo), m_(z.astype(float)); k = (n >= 2) & (z >= 200); I, J = u // 100000, u % 100000; V = np.stack([X[m]["a"][I, J] for m in range(1, 13)]).astype(np.float64); key = np.floor(la).astype(int) * 1000 + np.floor(lo).astype(int); S = {"5〜10月": [4, 5, 6, 7, 8, 9], "11〜4月": [10, 11, 0, 1, 2, 3], "12〜2月": [11, 0, 1], "3〜4月": [2, 3], "11月": [10], "6〜8月": [5, 6, 7], "9〜10月": [8, 9]}; M = {n_: V[i].mean(0) for n_, i in S.items()}
    ky = (la > 30) & (la < 34) & (lo > 129) & (lo < 132.2)
    def res(v, w): B = np.column_stack([np.ones(w.sum()), z[w] / 1000, (z[w] / 1000) ** 2, la[w] - la[w].mean(), lo[w] - lo[w].mean()]); return v[w] - B @ np.linalg.lstsq(B, v[w], rcond=None)[0]
    print("OUT mean cloud by month over land at 200 m or higher: Kyushu", np.round(100 * np.nanmean(V[:, k & ky], 1)).astype(int).tolist(), "Japan", np.round(100 * np.nanmean(V[:, k], 1)).astype(int).tolist())
    for a_, b_ in (("5〜10月", "11〜4月"), ("5〜10月", "12〜2月"), ("5〜10月", "3〜4月"), ("5〜10月", "11月"), ("6〜8月", "9〜10月")):
        R = []
        for c_ in np.unique(key[k]):
            w = k & (key == c_) & np.isfinite(M[a_] + M[b_])
            if w.sum() < 150: continue
            x, y = res(M[a_], w), res(M[b_], w); R.append((c_ // 1000, c_ % 1000, np.corrcoef(x, y)[0, 1], x.std(), y.std(), np.corrcoef(M[a_][w], M[b_][w])[0, 1]))
        R = pd.DataFrame(R, columns="lat lon r sa sb raw".split()); K = R[R.lat.between(30, 33) & R.lon.between(129, 131)]; print("OUT", a_, "x", b_, "| equal elevation within 1-degree cells: median r Japan %.2f (%d cells), Kyushu %.2f (%d cells); raw r %.2f, Kyushu %.2f | sd of the pattern (points) %.1f and %.1f, Kyushu %.1f and %.1f" % (R.r.median(), len(R), K.r.median(), len(K), R.raw.median(), K.raw.median(), 100 * R.sa.median(), 100 * R.sb.median(), 100 * K.sa.median(), 100 * K.sb.median()))
    w = k & ky & np.isfinite(V).all(0); x, y = M["5〜10月"][w], M["11〜4月"][w]; print("OUT Kyushu mountains as a whole: r of the two seasons %.2f; sd %.1f and %.1f points; difference (cold - warm) mean %+.1f sd %.1f" % (np.corrcoef(x, y)[0, 1], 100 * x.std(), 100 * y.std(), 100 * (y - x).mean(), 100 * (y - x).std()))
    for n_, b in dict(背振=(33.35, 33.5, 130.2, 130.5), 英彦山=(33.4, 33.55, 130.85, 131.05), 九重=(33.02, 33.15, 131.15, 131.35), 雲仙=(32.7, 32.8, 130.22, 130.35), 祖母傾=(32.75, 32.9, 131.25, 131.6), 九州山地=(32.1, 32.6, 130.95, 131.25), 尾鈴=(32.25, 32.35, 131.35, 131.5), 霧島=(31.85, 32.0, 130.75, 131.0), 高隈=(31.4, 31.55, 130.75, 130.9), 肝属=(31.1, 31.25, 130.8, 131.0), 屋久島=(30.25, 30.45, 130.4, 130.65)).items(): w = k & (la > b[0]) & (la < b[1]) & (lo > b[2]) & (lo < b[3]) & (z >= 400); print("OUT", n_, "n", int(w.sum()), "cloud (%) by month", np.round(100 * np.nanmean(V[:, w], 1)).astype(int).tolist() if w.any() else "")


def basins():
    """Low cloud among all nights in basins at four times, with a bootstrap over blocks of 10 days; the nights seen at both times."""
    import predawn_dev as pv
    from reference_check import PL
    rng = np.random.default_rng(0); f = np.load(glob.glob("pc/**/classes.npz", recursive=True)[0]); d = f["d"].astype(str); g = pv.geometry(); blk = (pd.to_datetime(d) - pd.Timestamp("2020-08-01")).days.to_numpy() // 10; mon = np.array([int(x[4:6]) for x in d]); T = {}
    def series(w, s): y = f["Y" + s][:, w]; v = y < 255; return np.where(v.mean(1) > .5, np.where(y <= 200, y, 0).sum(1) / 200 / np.maximum(v.sum(1), 1), np.nan)
    def ci(x, sel): k = np.isfinite(x) & sel; u, i = np.unique(blk[k], return_inverse=True); S, N = np.bincount(i, x[k]), np.bincount(i); j = rng.integers(0, len(u), (4000, len(u))); b = S[j].sum(1) / N[j].sum(1); return 100 * x[k].mean(), *(100 * np.quantile(b, [.025, .975])), int(k.sum())
    for n, a, b in PL:
        r = 111.2 * np.hypot(g["la"] - a, (g["lo"] - b) * np.cos(np.radians(a))); w = r < 5; w &= g["z"] < g["z"][w].min() + 100; o = (r > 10) & (r < 30); X = {s: series(w, s) for s in pv.SLOT}; O = {s: series(o, s) for s in pv.SLOT}; T[n] = (X, O); q = [ci(X["pre"] - X["2100"], np.ones(len(d), bool)), ci(X["pre"] - X["2100"] - O["pre"] + O["2100"], np.ones(len(d), bool)), ci(X["pre"] - X["0140"], np.ones(len(d), bool)), ci(X["pre"] - X["2100"], mon >= 9)]; print("OUT", n, "2 km pixels", int(w.sum()), "| 21:00, 1:40, 3:00, before sunrise (%):", [round(100 * float(np.nanmean(X[s]))) for s in pv.SLOT], "| around (10-30 km):", [round(100 * float(np.nanmean(O[s]))) for s in pv.SLOT], "| before sunrise - 21:00: %+.1f (%+.1f to %+.1f, %d nights); minus the same around: %+.1f (%+.1f to %+.1f, %d)" % (*q[0], *q[1]), "| before sunrise - 1:40: %+.1f (%+.1f to %+.1f, %d)" % q[2], "| September-October, - 21:00: %+.1f (%+.1f to %+.1f, %d)" % q[3], flush=True)
    for t, N in (("Kyushu basins", ("人吉盆地", "都城盆地", "日田盆地", "由布院", "阿蘇谷", "大口盆地", "小国", "高千穂", "椎葉")), ("basins of Chugoku, Kinki, Shikoku", ("三次盆地", "大洲盆地", "津山盆地", "亀岡盆地", "福知山盆地", "豊岡盆地", "上野盆地")), ("basins of the east and north", ("高山盆地", "大野盆地", "遠野盆地", "横手盆地", "富良野盆地", "名寄盆地"))):
        m = lambda s, k: np.nanmean(np.stack([T[n][k][s] for n in N]), 0)  # noqa: E731
        for a, b in (("pre", "2100"), ("pre", "0140"), ("0300", "0140"), ("0140", "2100")): e = np.ones(len(d), bool); print("OUT", t, a, "-", b, "%+.1f (%+.1f to %+.1f, %d nights); minus around %+.1f (%+.1f to %+.1f, %d)" % (*ci(m(a, 0) - m(b, 0), e), *ci(m(a, 0) - m(b, 0) - m(a, 1) + m(b, 1), e)), "| Sep-Oct %+.1f (%+.1f to %+.1f, %d)" % ci(m(a, 0) - m(b, 0), mon >= 9))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
