"""Cold half-year, daytime (10:30, 12:00, 15:00 JST), from the daily V1.3.1 classes, and its checks (docs/COLDSEASON_PLAN.md). count | score. Aggregates only."""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night_score as ns
CM, WM, HRS, SNOW = (11, 12, 1, 2, 3, 4), (5, 6, 7, 8, 9, 10), (1, 3, 6), .05; KYB = ns.KYB


def count():
    """Looks by calendar month: low, usable, hidden, snow; and low and usable of the two halves of the dates."""
    mo = sorted(re.search(r"m_(\d{4}-\d\d)", f)[1] for f in glob.glob("y/**/m_*.npz", recursive=True)); Path("cd").mkdir(exist_ok=True); print("OUT months", len(mo), mo[0], mo[-1], flush=True)
    for k in range(sj.NCH):
        C = H = None
        for m in mo:
            t = pd.to_datetime(np.load(glob.glob(f"y/**/m_{m}.npz", recursive=True)[0])["t"], format="ISO8601"); u = np.isin(t.hour, HRS); j = (t + pd.Timedelta(hours=9)).tz_convert(None)[u]; f = np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0]); y, yh = f["y"][u], f["yh"][u]; half = np.asarray((j - pd.Timestamp("2020-08-01")).days // 10 % 2)
            if C is None: C, H = np.zeros((12, 4, y.shape[1]), np.uint16), np.zeros((2, 12, 2, y.shape[1]), np.uint16)
            i = int(m[5:]) - 1; assert (j.month == i + 1).all(); C[i] += np.stack([(y == 1).sum(0), (y < 255).sum(0), (y == 2).sum(0), (y == 3).sum(0)]).astype(np.uint16)
            for g in (0, 1): w = half == g; H[g, i] += np.stack([(yh[w] == 1).sum(0), (yh[w] < 255).sum(0)]).astype(np.uint16)
        np.savez_compressed(f"cd/cd_{k}.npz", c=C, h=H); v = C[:, 1].astype(float); print("OUT chunk", k, "looks by month (median)", np.median(v, 1).astype(int).tolist(), "low %", np.round(100 * C[:, 0].sum(1) / v.sum(1), 1).tolist(), "hidden %", np.round(100 * C[:, 2].sum(1) / v.sum(1), 1).tolist(), "snow %", np.round(100 * C[:, 3].sum(1) / v.sum(1), 1).tolist(), flush=True)


def load():
    F = [np.load(glob.glob(f"cd/**/cd_{k}.npz", recursive=True)[0]) for k in range(sj.NCH)]; return np.concatenate([f["c"] for f in F], -1).astype(np.float32), np.concatenate([f["h"] for f in F], -1).astype(np.float32)


def share(c, i, ms, need=30, v=1):
    """Mean over the months of looks of kind i among the usable looks."""
    a = c[[m - 1 for m in ms]]; n = a[:, v]; return np.where((n >= need).all(0), (a[:, i] / np.maximum(n, 1)).mean(0), np.nan).astype(np.float32)


def nanbox(x, m, n): w = uniform_filter(m.astype(np.float32), n); return np.where(m, uniform_filter(np.where(m, x, 0).astype(np.float32), n) / np.maximum(w, 1e-6), np.nan)


def earthenv(ms):
    """EarthEnv monthly means of the months ms on the 500 m grid."""
    from affine import Affine
    import earthenv_direct as ed
    X = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in ms}; t = Affine(*X[ms[0]]["t"]); a = np.mean([X[m]["a"] for m in ms], 0); lo, la = np.meshgrid(sj.W + (np.arange(sj.NC) + .5) * sj.D, sj.N - (np.arange(sj.NR) + .5) * sj.D); return ed.at(a, t, lo, la).astype(np.float32)


def fine_cells(M, ref, z, use, need=400):
    """Correlation with the reference in 1-degree cells: equal elevation, only differences within 10 km, all maps averaged over 3 x 3 pixels."""
    import hima500 as hm
    R = []
    for i in range(0, sj.NR, 200):
        for j in range(0, sj.NC, 200):
            s = np.s_[i:i + 200, j:j + 200]; m = use[s] & np.isfinite(ref[s]) & np.logical_and.reduce([np.isfinite(v[s]) for v in M.values()])
            if m.sum() < need: continue
            def f(x): r = hm.resid(nanbox(x[s], m, 3), z[s], m)[0]; k = np.isfinite(r); return r - nanbox(np.nan_to_num(r), k, 21)
            q = f(ref); d = dict(lat=int(sj.N - 1 - i // 200), lon=int(sj.W + j // 200), n=int(m.sum()))
            for n, v in M.items(): x = f(v); k = np.isfinite(x) & np.isfinite(q); d[n] = float(np.corrcoef(x[k], q[k])[0, 1])
            R.append(d)
    return pd.DataFrame(R)


def total(P, z, l, h, T, km):
    """Visible + hidden x (elevation formula + regional term), without the stations within 40 km; also without the regional term."""
    D = np.stack([111.2 * np.hypot(P[:, 0] - x[0], (P[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P]); far = D >= 40; x = np.column_stack([np.ones(len(z)), np.clip(z / 1000, 0, 2)]); pi = (T - l) / h; ab = np.stack([np.linalg.lstsq(x[far[i]], pi[far[i]], rcond=None)[0] for i in range(len(z))]); full = np.linalg.lstsq(x, pi, rcond=None)[0]; f = (x * ab).sum(1); return np.clip(l + h * f, 0, 1), np.clip(l + h * (f + km.field(P, pi - x @ full, np.ones(len(z)), 75, 1)), 0, 1), full, far


def stations(hours, need=30, ms=CM):
    """Observers' low cloud in the cold half-year: mean of the hours over the six months, and by month."""
    import synop_score as ss
    A = ss.coded("oc/**/oc_*.pkl"); a = A[A.h.isin(hours)].groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= need]; w = a.pivot_table(index="STATION", columns=["m", "h"], values="mean").reindex(columns=pd.MultiIndex.from_product([ms, hours])); w = w[w.notna().all(1)]; co = A.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median()))); M = w.T.groupby(level=0).mean().T.reindex(columns=ms); s = co.join(M.mean(1).rename("Tc"), how="inner").reset_index(); return s, M


def score():
    import kyushu_month as km
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); C, H = load(); full = lambda v: km.full(np.asarray(v, np.float32), q); z = np.nan_to_num(full(q["z"])); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K = np.zeros(z.shape, bool); K[np.ix_((lat > KYB[0]) & (lat < KYB[1]), (lon > KYB[2]) & (lon < KYB[3]))] = True; o = ["# 冬半年（11〜4月）の昼の低い雲：確かめ", "", "手順と決まり：docs/COLDSEASON_PLAN.md（計算前に固定）", ""]; ver = {}  # noqa: E731
    sn = np.stack([C[m - 1, 3] / np.maximum(C[m - 1, 1], 1) for m in CM]); snow = full(np.where((C[[m - 1 for m in CM], 1] >= 30).all(0), sn.max(0), np.nan)); F = dict(cold=full(share(C, 0, CM)), cold_high=full(share(C, 2, CM)), warm=full(share(C, 0, WM)), warm_high=full(share(C, 2, WM))); land = z > 0; ok = np.nan_to_num(snow, nan=9) <= SNOW; hill = z >= 200
    o += ["## 雪の印", "", "|範囲|標高|画素|値なしになる割合（雪の印が5%を超える月がある）|雪の印の割合の最大月の中央値|", "|---|---|---:|---:|---:|"]
    for n_, m0 in (("九州", K), ("全国", land)):
        for a, b in ((0, 200), (200, 600), (600, 1000), (1000, 1400), (1400, 3800)):
            m = m0 & land & (z >= a) & (z < b) & np.isfinite(F["warm"])
            if m.sum() > 50: o.append(f"|{n_}|{a}〜{b} m|{int(m.sum()):,}|{100 * (~ok[m]).mean():.1f}%|{100 * np.nanmedian(snow[m]):.1f}%|")
    o += ["", "## 量（雪の印が5%以下の画素、%）", "", "|範囲|標高|冬の見えた低い雲|冬の隠れた|夏の見えた低い雲（同じ3時刻）|夏の隠れた|", "|---|---|---:|---:|---:|---:|"]
    for n_, m0 in (("九州", K), ("全国", land)):
        for a, b in ((0, 200), (200, 600), (600, 1000), (1000, 1400), (1400, 3800)):
            m = m0 & land & ok & (z >= a) & (z < b)
            if m.sum() > 50: o.append(f"|{n_}|{a}〜{b} m|" + "|".join(f"{100 * np.nanmean(F[k][m]):.1f}" for k in ("cold", "cold_high", "warm", "warm_high")) + "|")
    a, b = (full(share(H[g], 0, CM, 15)) for g in (0, 1)); R = ns.cells(a, b, z, hill & ok); ky = lambda c: c.lat.between(30, 33) & c.lon.between(129, 131); c1 = bool(R.r.median() >= .5 and (R.r > 0).mean() >= .8); W = ns.cells(F["cold"], F["warm"], z, hill & ok); ver["dates"] = c1; o += ["", "## 1. 再現性（日付の2組、「同じ標高での差」、標高200 m以上）", "", f"1度区画 {len(R)}：相関の中央値 **{R.r.median():.2f}**（四分位 {R.r.quantile(.25):.2f}〜{R.r.quantile(.75):.2f}）、正の区画 {100 * (R.r > 0).mean():.0f}%。九州の{int(ky(R).sum())}区画の中央値 {R[ky(R)].r.median():.2f} → **{'満たす' if c1 else '満たさない'}**", f"参考：冬と夏（同じ3時刻）の「同じ標高での差」の相関は中央値 {W.r.median():.2f}（九州 {W[ky(W)].r.median():.2f}）。模様の大きさ（SD）は冬 {100 * W.sa.median():.1f}、夏 {100 * W.sb.median():.1f} ポイント（九州 {100 * W[ky(W)].sa.median():.1f}、{100 * W[ky(W)].sb.median():.1f}）", ""]; print("\n".join(o), flush=True); k0 = len(o)  # noqa: E731
    E, Ew = earthenv(CM), earthenv(WM); X = fine_cells({"cold": F["cold"], "warm": F["warm"], "a": a, "b": b}, E, z, hill & ok); Y = fine_cells({"cold": F["cold"], "warm": F["warm"]}, Ew, z, hill & ok); d = (X.cold - X.warm).to_numpy(); bt = lambda d: np.quantile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)], [.025, .975]); ci = bt(d); c2 = bool(ci[0] > 0); ver["pattern"] = c2; kx = ky(X); o += ["## 2. 独立な模様：EarthEnv（MODIS 1 km、2000〜2014年）の「同じ標高での差」（10 km以内）", "", "|比べる相手|kiriの冬（11〜4月）|kiriの夏（5〜10月、同じ3時刻）|", "|---|---:|---:|", f"|EarthEnvの11〜4月（{len(X)}区画の平均）|**{X.cold.mean():.2f}**|{X.warm.mean():.2f}|", f"|うち九州（{int(kx.sum())}区画）|**{X[kx].cold.mean():.2f}**|{X[kx].warm.mean():.2f}|", f"|EarthEnvの5〜10月（{len(Y)}区画）|{Y.cold.mean():.2f}|{Y.warm.mean():.2f}|", f"|うち九州|{Y[ky(Y)].cold.mean():.2f}|{Y[ky(Y)].warm.mean():.2f}|", "", f"EarthEnvの11〜4月に対する差（冬−夏）**{d.mean():+.3f}（{ci[0]:+.3f}〜{ci[1]:+.3f}）**、冬が高い区画 {100 * (d > 0).mean():.0f}% → **{'満たす' if c2 else '満たさない'}**", ""]; print("\n".join(o[k0:]), flush=True); k0 = len(o)  # noqa: E731
    # observers
    s, M = stations((9, 15)); w = km.setup(); u = w[1].copy(); u["S"] = np.clip(u.warm + u.warm_high * (w[3] + w[6]), 0, 1); s = s.merge(u[["STATION", "S", "T"]].rename(columns=dict(T="Tw")), on="STATION", how="inner"); P = s[["lat", "lon"]].to_numpy(); s["l"], s["h"], s["sn"] = km.sample(F["cold"], P), km.sample(F["cold_high"], P), km.sample(snow, P); import earthenv_direct as ed; from affine import Affine  # noqa: E702
    Z = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in CM}; s["ee"] = ed.at(np.mean([Z[m]["a"] for m in CM], 0), Affine(*Z[11]["t"]), s.lon.to_numpy(), s.lat.to_numpy()); n0 = len(s); print("OUT stations with cold and warm truth", n0, "snow mark above 5 %", int((s.sn > SNOW).sum()), "no value", int(s.l.isna().sum())); s = s[(s.sn <= SNOW) & s.l.notna() & s.ee.notna()].reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); T = s.Tc.to_numpy(); zz = s.z.to_numpy(); one = np.ones(len(s)); N0, N1, co, far = total(P, zz, s.l.to_numpy(), s.h.to_numpy(), T, km)
    sh = T - s.S.to_numpy(); nat = np.array([sh[far[i]].mean() for i in range(len(s))]); B0 = np.clip(s.S + nat, 0, 1).to_numpy(); B1 = np.clip(s.S + nat + km.field(P, sh - nat, one, 75, 1), 0, 1).to_numpy(); xe = np.column_stack([one, s.ee, np.clip(zz / 1000, 0, 2)]); e0 = np.array([xe[i] @ np.linalg.lstsq(xe[far[i]], T[far[i]], rcond=None)[0] for i in range(len(s))]); re_ = T - xe @ np.linalg.lstsq(xe, T, rcond=None)[0]; E0, E1 = np.clip(e0, 0, 1), np.clip(e0 + km.field(P, re_, one, 75, 1), 0, 1); G = {"全国": one > 0, "九州（北緯30〜34度）": (s.lat.between(30, 34) & s.lon.between(129, 132.2)).to_numpy(), "標高400 m以上": zz >= 400, "南西諸島": (s.lat < 30).to_numpy(), "ほか": (~(s.lat.between(30, 34) & s.lon.between(129, 132.2)) & (s.lat >= 30)).to_numpy()}; box = np.array([f"{int(x)}_{int(y)}" for x, y in P])
    o += ["## 3. 気象台の目視（11〜4月、9・15時、1973〜2019年。40 km以内の地点を抜いて予測した総量）", "", f"地点 {n0} のうち雪の印が5%以下の {len(s)}。目視の下層雲量の平均：冬 {100 * T.mean():.1f}%、夏 {100 * s.Tw.mean():.1f}%。冬に見えた低い雲 {100 * s.l.mean():.1f}%、隠れた {100 * s.h.mean():.1f}%。隠れた時刻の補正の割合：{co[0]:.3f} ＋ {co[1]:+.3f}×標高km", "", "|方法|" + "|".join(f"{n}（{int(m.sum())}）" for n, m in G.items()) + "|地点間の相関|", "|---|" + "---:|" * (len(G) + 1)]; V = (("夏の総量＋全国共通の差", B0), ("夏の総量＋まわりの地点の差の補間", B1), ("EarthEnvの11〜4月＋標高（直線）", E0), ("EarthEnv＋標高＋まわりの地点の差の補間", E1), ("冬の地図（標高の式だけ）", N0), ("**冬の地図（まわりの地点で合わせる）**", N1))
    for n, v in V: o.append(f"|{n}|" + "|".join((f"{100 * abs(v - T)[m].mean():.2f}（{100 * (v - T)[m].mean():+.1f}）" if m.any() else "—") for m in G.values()) + f"|{np.corrcoef(v, T)[0, 1]:.2f}|")
    q_ = lambda v, m=None: ns.boot(100 * (abs(N1 - T) - abs(v - T))[one > 0 if m is None else m], box[one > 0 if m is None else m], rng); f_ = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"; b0 = q_(B0); c3 = bool(b0[2] < 0); ver["observers"] = c3; kk = G["九州（北緯30〜34度）"]; o += ["", "誤差の平均（かっこ内はずれ）、ポイント。冬の地図との差（1度の区画の抜き取り）：", "", f"- 夏の総量＋全国共通の差より：**{f_(b0)}** → **{'満たす' if c3 else '満たさない'}**", f"- 夏の総量＋まわりの地点の差の補間より（厳しい比較）：**{f_(q_(B1))}**、九州だけ {f_(q_(B1, kk))}", f"- EarthEnv＋標高より：{f_(q_(E0))}、EarthEnv＋標高＋補間より：**{f_(q_(E1))}**、九州だけ {f_(q_(E1, kk))}", "", "## 判定（昼）", "", f"1 再現性 {'○' if c1 else '×'}、2 独立な模様 {'○' if c2 else '×'}、3 目視 {'○' if c3 else '×'} → **{'3つとも満たす' if c1 and c2 and c3 else '満たさない'}**"]  # noqa: E731
    BX = dict(背振山地=(33.35, 33.5, 130.2, 130.5), 英彦山=(33.4, 33.55, 130.85, 131.05), 九重山=(33.02, 33.15, 131.15, 131.35), 雲仙岳=(32.7, 32.8, 130.22, 130.35), 多良岳=(32.93, 33.02, 130.03, 130.15), 祖母傾=(32.75, 32.9, 131.25, 131.6), 九州山地南部=(32.1, 32.6, 130.95, 131.25), 尾鈴山=(32.25, 32.35, 131.35, 131.5), 霧島山=(31.85, 32.0, 130.75, 131.0), 紫尾山=(31.95, 32.02, 130.3, 130.42), 高隈山=(31.4, 31.55, 130.75, 130.9), 肝属山地=(31.1, 31.25, 130.8, 131.0), 屋久島=(30.25, 30.45, 130.4, 130.65)); mm = {m: full(np.where(C[m - 1, 1] >= 30, C[m - 1, 0] / np.maximum(C[m - 1, 1], 1), np.nan)) for m in range(1, 13)}; o += ["", "## 九州の山（標高400 m以上、見えた低い雲、%。昼の3時刻）", "", "|山|画素|冬半年|夏半年|" + "|".join(f"{m}月" for m in (11, 12, 1, 2, 3, 4)) + "|6月|8月|雪の印の割合（最大月）|", "|---|---:|---:|---:|" + "---:|" * 9]
    for n, (a1, a2, o1, o2) in BX.items(): m = np.zeros(z.shape, bool); m[np.ix_((lat > a1) & (lat < a2), (lon > o1) & (lon < o2))] = True; m &= z >= 400; o.append(f"|{n}|{int(m.sum())}|{100 * np.nanmean(F['cold'][m]):.1f}|{100 * np.nanmean(F['warm'][m]):.1f}|" + "|".join(f"{100 * np.nanmean(mm[k][m]):.0f}" for k in (11, 12, 1, 2, 3, 4, 6, 8)) + f"|{100 * np.nanmean(snow[m]):.1f}|")
    Path("res").mkdir(exist_ok=True); R.round(3).to_csv("res/cells_dates.csv", index=False); X.round(3).to_csv("res/cells_earthenv.csv", index=False); json.dump(ver, open("res/verdict_day.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o[k0:])); np.savez_compressed("cd/fields.npz", **{k: v[q["i"], q["j"]] for k, v in F.items()}, snow=snow[q["i"], q["j"]])


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
