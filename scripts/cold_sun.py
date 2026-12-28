"""The cold half-year over Kyushu against sunshine normals 1991-2020, not used for the maps (docs/COLDSEASON_PLAN.md, independent check). score. Aggregates only."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, cold_day as cd, sunshine_kyushu as sk
from affine import Affine
CM = cd.CM; MN = ("nov", "dec", "jan", "feb", "mar", "apr")


def horizon(S, zz0):
    """Mean horizon angle (degrees) towards the winter morning and afternoon sun: azimuth 100-150 and 210-260 degrees, 1-15 km, 500 m elevations."""
    H = []
    for a, o, z in zip(S.lat, S.lon, S.z):
        i, j = (sj.N - a) / sj.D - .5, (o - sj.W) / sj.D - .5; g = []
        for az in np.radians([100, 110, 120, 130, 140, 150, 210, 220, 230, 240, 250, 260]): r = np.arange(1, 15.1, .5); ii, jj = np.round(i - r * np.cos(az) / 111.2 / sj.D).astype(int), np.round(j + r * np.sin(az) / (111.2 * np.cos(np.radians(a))) / sj.D).astype(int); g.append(max(0, np.degrees(np.arctan((zz0[ii, jj] - z) / (r * 1000))).max()))
        H.append(np.mean(g))
    return np.array(H)


def score():
    import rasterio as rio, kyushu_month as km, earthenv_direct as ed
    rng = np.random.default_rng(0); S = pd.read_csv(glob.glob("sun/**/sun.csv", recursive=True)[0], dtype=dict(no=str)); S = S[S[[f"s{m}" for m in CM]].notna().all(axis=1)].reset_index(drop=True); P = S[["lat", "lon"]].to_numpy(); F = np.stack([S[f"s{m}"] / sk.daylength(S.lat.to_numpy(), m) for m in CM], 1); q = np.load("p/px.npz"); zz = km.full(q["z"], q); sam = lambda x: km.sample(x, P)  # noqa: E731
    def rd(f, n):
        with rio.open(glob.glob(f"z19/**/{f}", recursive=True)[0]) as r: a = r.read(r.descriptions.index(n) + 1); return np.where(a == 65535, np.nan, a * 1e-4).astype(np.float32)
    f = np.load(glob.glob("cdf/**/fields.npz", recursive=True)[0]); full = lambda v: km.full(np.asarray(v, np.float32), q); low, high = sam(full(f["cold"])), sam(full(f["cold_high"])); warm = sam(rd("kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate")); X = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in CM}; EM = np.stack([ed.at(X[m]["a"], Affine(*X[m]["t"]), S.lon, S.lat) for m in CM], 1)
    import cold_month as cm, cold_build as cb, json
    C, H = cd.load(); W, Hh, mw, mh = cm.smooth_layers(C, q, cb.DAYPICK, full, km); st, M = cd.stations((9, 15)); tot, PI = cb.season(mw.astype(np.float32), mh.astype(np.float32), np.nan_to_num(zz), st, st.Tc.to_numpy(), km); Y = cb.by_month(tot, PI, W, Hh, st, M.reindex(st.STATION)[list(CM)].to_numpy(), km, "day"); T, TM = sam(tot), np.stack([sam(y) for y in Y], 1); HM = np.stack([sam(x) for x in Hh], 1); hz = horizon(S, np.nan_to_num(zz)); ok = np.isfinite(low + high + warm + EM.sum(1) + T + TM.sum(1)); z = S.z.to_numpy() / 1000; one = np.ones(len(S)); D = km.km(P, P); y = F.mean(1); B = np.stack([one, z, S.lat - 32, S.lon - 130.7, hz], 1); hi = z >= .4
    def loo(A, y): p = np.full(len(y), np.nan); [p.__setitem__(i, A[i] @ np.linalg.lstsq(A[ok & (D[i] >= 40)], y[ok & (D[i] >= 40)], rcond=None)[0]) for i in np.flatnonzero(ok)]; return p
    box = np.array([f"{int(a * 2)}_{int(b * 2)}" for a, b in P]); ub = np.unique(box[ok]); res = lambda a, A: a[ok] - A[ok] @ np.linalg.lstsq(A[ok], a[ok], rcond=None)[0]  # noqa: E731
    def boot(e, n=10000): s_, c = np.array([e[ok & (box == b)].sum() for b in ub]), np.array([(ok & (box == b)).sum() for b in ub]); i = rng.integers(0, len(ub), (n, len(ub))); v = s_[i].sum(1) / c[i].sum(1); return float(np.nanmean(e[ok])), *np.quantile(v, [.025, .975])
    o = ["# 九州の冬の独立な確かめ：日照時間の平年値（1991〜2020年）", "", "地図作りには使っていない観測。手順はdocs/KYUSHU2_PLAN.md のE2と同じ（地平線は冬の太陽の向きにした。経度を足した）。", "", f"九州の地点 {int(ok.sum())}（標高200〜400 m {int((ok & (z >= .2) & ~hi).sum())}、400 m以上 {int((ok & hi).sum())}）。11〜4月の日照率の平均 {100 * y[ok].mean():.0f}%、地点間のSD {100 * y[ok].std():.1f} ポイント", "", "|足す雲|抜いた予測の誤差（日照率、ポイント）|標高400 m以上|標高・緯度・経度・地平線を引いた相関|", "|---|---:|---:|---:|"]; e = {}; V = {"雲なし（標高・緯度・経度・地平線だけ）": None, "EarthEnvの11〜4月": EM.mean(1), "kiriの夏の総量": warm, "**kiriの冬の総量**": T, "kiriの冬の見えた低い雲＋隠れた割合": low + high}
    for n, x in V.items(): p = loo(B if x is None else np.column_stack([B, x]), y); e[n] = 100 * abs(p - y); o.append(f"|{n}|{np.nanmean(e[n][ok]):.2f}|{np.nanmean(e[n][ok & hi]):.2f}|{'—' if x is None else format(float(np.corrcoef(res(y, B), res(x, B))[0, 1]), '+.2f')}|")
    K = list(V); g = lambda a, b: (lambda d: f"{d[0]:+.2f}（{d[1]:+.2f}〜{d[2]:+.2f}）")(boot(e[a] - e[b])); o += ["", f"- kiriの冬の総量 − 雲なし：**{g(K[3], K[0])}**", f"- kiriの冬の総量 − EarthEnvの11〜4月：{g(K[3], K[1])}", f"- kiriの冬の総量 − kiriの夏の総量：**{g(K[3], K[2])}**", "", "## 月ごと：日照率と雲の、九州の地点間の相関（負なら、雲の多い所ほど日照が少ない）", "", "|雲|" + "|".join(f"{m}月" for m in CM) + "|", "|---|" + "---:|" * 6]  # noqa: E731
    for n, x in (("EarthEnv 月別", EM), ("kiriの冬 月別", TM), ("kiriの冬半年の総量", np.repeat(T[:, None], 6, 1)), ("kiriの夏の総量", np.repeat(warm[:, None], 6, 1))): o.append(f"|{n}|" + "|".join(f"{np.corrcoef(F[ok, k], x[ok, k])[0, 1]:+.2f}" for k in range(6)) + "|")
    o += ["", "## 山での量のずれ：低地（200 m未満）で決めた式から逆算（正なら、地図の総量が多すぎる）", "", "|月|低地での式の誤差（日照率、ポイント）|200〜400 m|400 m以上（95%区間）|", "|---|---:|---:|---|"]; lo = ok & (z < .2)
    for k, m in enumerate([*CM, 0]):
        yy, tt, hh = (F[:, k], TM[:, k], HM[:, k]) if m else (y, T, high); A = np.stack([one, tt, hh, hz], 1); c = np.linalg.lstsq(A[lo], yy[lo], rcond=None)[0]; r = yy - A @ c; d = 100 * r / -c[1]; mm = ok & hi; md = ok & (z >= .2) & ~hi; b = rng.choice(d[mm], (10000, mm.sum())).mean(1); o.append(f"|{f'{m}月' if m else '11〜4月'}|{100 * abs(r[lo]).mean():.2f}|{d[md].mean():+.1f}|{d[mm].mean():+.1f}（{np.quantile(b, .025):+.1f}〜{np.quantile(b, .975):+.1f}）|"); last = c
    o += ["", f"11〜4月の低地の式：日照率 ＝ {last[0]:.2f} {last[1]:+.2f}×総量 {last[2]:+.2f}×隠れた割合 {last[3]:+.4f}×地平線（度）"]; Path("res").mkdir(exist_ok=True); Path("res/README_sunshine.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
