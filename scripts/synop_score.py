"""Score of the total-amount corrections against observers' low-cloud amounts (docs/SYNOP_LOW_PLAN.md). Prints and writes aggregates only."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
UNI = .198791357162; GR = ((0, 200), (200, 600), (600, 5000))


def truth():
    D = pd.concat([pd.read_pickle(x) for x in sorted(glob.glob("o/**/o_*.pkl", recursive=True))], ignore_index=True); print("OUT reports", len(D), "stations", D.STATION.nunique())
    low = D.cl.between(1, 9) & D.Nh.between(0, 8); clear = (D.cl == 0) | (D.N == 0); fog = D.N == 9; D["L"] = np.select([fog, low, clear], [1., D.Nh / 8, 0.], np.nan); D["Lc"] = np.where(low & D.cl.isin([3, 9]) & ~fog, 0., D.L); D["up"] = (D.cm.between(1, 9) | D.ch.between(1, 9)).astype(float); D["fog"] = fog.astype(float); print("OUT usable", round(float(D.L.notna().mean()), 3), "sky obscured %.4f" % fog.mean())
    D = D[D.L.notna()]; g = D.groupby(["STATION", D.t.dt.month.rename("m"), D.t.dt.hour.rename("h")]); a = g.agg(n=("L", "size"), L=("L", "mean"), Lc=("Lc", "mean"), fog=("fog", "mean")).reset_index(); s = a.groupby("STATION").agg(cells=("n", "size"), nmin=("n", "min"), n=("n", "sum"), T=("L", "mean"), Tc=("Lc", "mean"), fog=("fog", "mean")); m = D.groupby("STATION").agg(lat=("LATITUDE", lambda x: float(pd.to_numeric(x).median())), lon=("LONGITUDE", lambda x: float(pd.to_numeric(x).median())), z=("ELEVATION", lambda x: float(pd.to_numeric(x).median())), y0=("t", lambda x: x.min().year), y1=("t", lambda x: x.max().year)); s = s.join(m); ok = (s.cells == 18) & (s.nmin >= 60); print("OUT stations with every month and hour", int((s.cells == 18).sum()), "and at least 60 reports in each", int(ok.sum())); return s[ok].reset_index()


def sample(s):
    F = "z132/kiri_slope_cloud_500m.tif"
    with rio.open(F) as r:
        ij = [r.index(o, a) for a, o in zip(s.lat, s.lon)]
        for b in ("warm", "warm_high", "warm_corrected"):
            x = r.read(r.descriptions.index(b) + 1).astype(np.float32); x[x == 65535] = np.nan; v = []
            for i, j in ij:
                w = x[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2] if 0 <= i < x.shape[0] and 0 <= j < x.shape[1] else np.array([np.nan]); v.append(float(np.nanmean(w)) * 1e-4 if np.isfinite(w).sum() >= 4 else np.nan)
            s[b] = v
    s["area"] = (s.lat // 2).astype(int).astype(str) + "_" + (s.lon // 2).astype(int).astype(str); f = pd.read_csv(glob.glob("fx/**/fixed.csv", recursive=True)[0]).groupby("area").offset.first(); s["shift"] = s.area.map(f); return s


def main():
    rng = np.random.default_rng(0); s = sample(truth()); print("OUT on the map", int(s.warm.notna().sum()), "in a box with a satellite correction", int((s.warm.notna() & s["shift"].notna()).sum())); s = s[s.warm.notna() & s["shift"].notna()].reset_index(drop=True); s["zk"] = s.z / 1000; A = s.area.to_numpy(); ua = np.unique(A)
    fit = lambda X, y: np.linalg.lstsq(X, y, rcond=None)[0]; W = lambda d: 1 / d.groupby("area").area.transform("size")  # noqa: E731
    def pi(d, deg): X = np.stack([d.warm_high] + ([d.warm_high * d.zk] if deg else []), 1); w = np.sqrt(W(d).to_numpy()); return fit(X * w[:, None], (d["T"] - d.warm).to_numpy() * w)
    P = {"公開版": s.warm, "一律": s.warm + UNI, "全量": s.warm + s["shift"], "62.7%": s.warm + .6269322100094212 * s["shift"], "warm_corrected": s.warm_corrected}
    for nm, deg in (("新a（π一定）", 0), ("新b（πが標高で変わる）", 1)):
        v = np.full(len(s), np.nan)
        for a in ua: o = A == a; b = pi(s[~o], deg); v[o] = s.warm[o] + s.warm_high[o] * (b[0] + (b[1] * s.zk[o] if deg else 0))
        P[nm] = pd.Series(v)
    bx = [np.flatnonzero(A == a) for a in ua]; draw = rng.integers(0, len(ua), (5000, len(ua))); box = lambda e: np.array([e[i].mean() for i in bx])  # noqa: E731
    def ci(x): b = x[draw].mean(1); return float(x.mean()), *np.quantile(b, [.025, .975]).tolist()
    T = s["T"].to_numpy(); E = {k: 100 * (v.to_numpy() - T) for k, v in P.items()}; o = ["# 目視の下層雲量による、全量補正の判定", "", "手順：docs/SYNOP_LOW_PLAN.md", "", f"地点 {len(s)}（2度区画 {len(ua)}）。標高の群：" + "、".join(f"{a}〜{b} m {int(s.z.between(a, b - 1e-6).sum())}" for a, b in GR) + f"。真値の平均 {100 * T.mean():.1f}%（積乱雲を除くと {100 * s.Tc.mean():.1f}%）、公開版 {100 * s.warm.mean():.1f}%、隠れた割合 {100 * s.warm_high.mean():.1f}%", "", "|案|誤差（区画平均、ポイント）|ずれ|" + "|".join(f"ずれ {a}〜{b} m" for a, b in GR) + "|残差の標高の傾き（ポイント/km、95%区間）|標高・緯度をそろえた相関|積乱雲を除いた真値での誤差|", "|---|---:|---:|" + "---:|" * 3 + "---|---:|---:|"]
    def slope(e): X = np.stack([np.ones(len(s)), s.zk], 1); b = [fit(X[k], e[k])[1] for k in (np.concatenate([bx[i] for i in q]) for q in draw[:2000])]; return f"{fit(X, e)[1]:+.1f}（{np.quantile(b, .025):+.1f}〜{np.quantile(b, .975):+.1f}）"
    Z = np.stack([np.ones(len(s)), s.zk, s.zk ** 2, s.lat], 1); rs = lambda x: x - Z @ fit(Z, x)  # noqa: E731
    for k, e in E.items(): o.append(f"|{k}|{box(abs(e)).mean():.2f}|{box(e).mean():+.2f}|" + "|".join(f"{e[s.z.between(a, b - 1e-6)].mean():+.1f}" for a, b in GR) + f"|{slope(-e)}|{np.corrcoef(rs(P[k].to_numpy()), rs(T))[0, 1]:.2f}|{box(abs(e + 100 * (T - s.Tc.to_numpy()))).mean():.2f}|")
    D = {(a, b): ci(box(abs(E[a])) - box(abs(E[b]))) for a, b in (("全量", "一律"), ("新a（π一定）", "一律"), ("新a（π一定）", "全量"), ("新b（πが標高で変わる）", "一律"), ("新b（πが標高で変わる）", "全量"), ("新b（πが標高で変わる）", "新a（π一定）"), ("新a（π一定）", "warm_corrected"), ("新b（πが標高で変わる）", "warm_corrected"))}; o += ["", "誤差の差（負なら前者が良い、区画の抜き取り95%区間）："] + [f"- {a} − {b}：{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）" for (a, b), x in D.items()]
    y = 100 * (T - s.warm.to_numpy()); X0 = np.stack([np.ones(len(s)), 100 * (s["shift"] - s["shift"].mean())], 1); X1 = np.column_stack([X0, s.zk, s.lat - s.lat.mean()]); bb = []
    for X in (X0, X1): b = np.array([fit(X[k], y[k])[1] for k in (np.concatenate([bx[i] for i in q]) for q in draw)]); bb.append((fit(X, y)[1], *np.quantile(b, [.025, .975])))
    b1 = fit(X1, y); pa, pb = pi(s, 0), pi(s, 1); ps = ((s["T"] - s.warm) / s.warm_high); o += ["", "## 標高との交絡", "", f"- T−公開版 を、3衛星の地域差（1ポイントあたり）に回帰した係数：そのまま {bb[0][0]:+.2f}（{bb[0][1]:+.2f}〜{bb[0][2]:+.2f}）、標高と緯度をそろえると {bb[1][0]:+.2f}（{bb[1][1]:+.2f}〜{bb[1][2]:+.2f}）。1なら地域差が正しい、0なら意味がない", f"- 同じ回帰での標高の係数 {b1[2]:+.1f} ポイント/km、緯度 {b1[3]:+.2f} ポイント/度", f"- 3衛星の補正量と標高の相関 {np.corrcoef(s['shift'], s.zk)[0, 1]:+.2f}、緯度との相関 {np.corrcoef(s['shift'], s.lat)[0, 1]:+.2f}", "", "## 隠れた時刻に低い雲がある割合 π（目視から逆算）", "", f"- 全国で {pa[0]:.2f}。標高で変えると {pb[0]:.2f} {pb[1]:+.2f}×標高(km)。地点ごとの中央値 {ps.median():.2f}（四分位 {ps.quantile(.25):.2f}〜{ps.quantile(.75):.2f}）。見えている時刻の割合（warm_corrected）は平均 {s.warm_corrected.mean():.2f}、3衛星の見積もりは平均 {(s['shift'] / s.warm_high).mean():.2f}", "- 標高の群ごとの π の平均：" + "、".join(f"{a}〜{b} m {ps[s.z.between(a, b - 1e-6)].mean():.2f}" for a, b in GR)]
    hi = s.z >= 600; v1 = D["全量", "一律"][2] < 0 and bb[1][1] > 0; new = {}
    for k in ("新a（π一定）", "新b（πが標高で変わる）"): e = box(abs(E[k])).mean(); new[k] = e <= 7 and all(e < box(abs(E[c])).mean() for c in ("一律", "全量", "warm_corrected")) and abs(E[k][hi].mean()) <= 7
    o += ["", "## 判定", "", f"1. 3衛星の全量補正（地域差）は意味を持つか：**{'持つ' if v1 else '確かめられない'}**", *[f"2. {k}：**{'参考の層として足す' if x else '足さない'}**" for k, x in new.items()]]; Path("res").mkdir(exist_ok=True); json.dump(dict(regional=bool(v1), new={k: bool(x) for k, x in new.items()}, pi=[float(pa[0]), *map(float, pb)]), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


score = main
