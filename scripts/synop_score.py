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


def coded(pat):
    D = pd.concat([pd.read_pickle(x) for x in sorted(glob.glob(pat, recursive=True))], ignore_index=True); low = D.cl.between(1, 9) & D.Nh.between(0, 8); D["L"] = np.select([D.N == 9, low, (D.cl == 0) | (D.N == 0)], [1., D.Nh / 8, 0.], np.nan); D["m"], D["h"] = D.t.dt.month, D.t.dt.hour; return D[D.L.notna()]


def extra():
    """Mountain stations with frozen values, the cause of the gap, and the effect on ranks (addendum of docs/SYNOP_LOW_PLAN.md)."""
    PI = .57; o = ["# 追補：山の地点、ずれの原因、順位への影響", "", "手順：docs/SYNOP_LOW_PLAN.md の追補", ""]; A = coded("o/**/o_*.pkl")
    def st(D, hs, need):
        a = D[D.h.isin(hs)].groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); s = a.groupby("STATION").agg(c=("size", "size"), k=("size", "min"), n=("size", "sum"), T=("mean", "mean")); return s[(s.c == 6 * len(hs)) & (s.k >= need)]
    x, y = st(A, (9, 12, 15), 60), st(A, (9, 15), 60); d = (x["T"] - y["T"].reindex(x.index)).dropna(); off = float(d.mean()); o.append(f"9時と15時だけの平均と、9・12・15時の平均の差（低地 {len(d)}地点）：{100 * off:+.2f}ポイント（地点間の標準偏差 {100 * d.std():.2f}）。山の値にこれを足す。")
    H = coded("o/**/hill.pkl"); s = st(H, (9, 15), 40); m = H.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median())), y0=("t", lambda v: v.min().year), y1=("t", lambda v: v.max().year), fog=("N", lambda v: float((v == 9).mean()))); s = sample(s.join(m).reset_index()); s["T"] += off
    with rio.open("z132/kiri_slope_cloud_500m_quality.tif") as r: e = r.read(4).astype(float) * 20; s["zp"] = [float(np.nanmean(e[i - 1:i + 2, j - 1:j + 2])) for i, j in (r.index(b, a) for a, b in zip(s.lat, s.lon))]
    s = s[s.warm.notna()].reset_index(drop=True); s["shift"] = s["shift"].fillna(UNI); P = {"公開版": s.warm, "一律": s.warm + UNI, "全量": s.warm + s["shift"], "warm_corrected": s.warm_corrected, "新a（0.57、固定）": s.warm + PI * s.warm_high}; E = {k: 100 * (v - s["T"]) for k, v in P.items()}; rng = np.random.default_rng(0); q = rng.integers(0, len(s), (10000, len(s))); hi = s.z >= 1000; o += ["", f"## 山の地点（標高400〜3,000 m）：{len(s)}地点、標高 {s.z.min():.0f}〜{s.z.max():.0f} m、うち1,000 m以上 {int(hi.sum())}地点", "", f"真値の平均 {100 * s['T'].mean():.1f}%（1,000 m以上 {100 * s['T'][hi].mean():.1f}%、それ未満 {100 * s['T'][~hi].mean():.1f}%）。霧などで空が見えない通報の割合 平均 {100 * s.fog.mean():.1f}%、最大 {100 * s.fog.max():.1f}%。地点と画素の標高差（中央値）{(s.z - s.zp).median():+.0f} m、最大 {(s.z - s.zp).max():+.0f} m", "", "|案|平均絶対誤差|ずれ（95%区間）|1,000 m未満|1,000 m以上|地点間の相関|", "|---|---:|---|---:|---:|---:|"]
    for k, v in E.items(): b = v.to_numpy()[q].mean(1); o.append(f"|{k}|{v.abs().mean():.1f}|{v.mean():+.1f}（{np.quantile(b, .025):+.1f}〜{np.quantile(b, .975):+.1f}）|{v[~hi].mean():+.1f}|{v[hi].mean():+.1f}|{np.corrcoef(P[k], s['T'])[0, 1]:.2f}|")
    new = E["新a（0.57、固定）"]; ok = abs(new.mean()) <= 7 and new.abs().mean() <= 8 and new.abs().mean() < min(E["一律"].abs().mean(), E["全量"].abs().mean()); pi = (s["T"] - s.warm) / s.warm_high; o += ["", f"逆算した π：平均 {pi.mean():.2f}、1,000 m以上 {pi[hi].mean():.2f}、1,000 m未満 {pi[~hi].mean():.2f}。標高との相関 {np.corrcoef(pi, s.z)[0, 1]:+.2f}", "", f"→ **{'条件を満たす。総量の推定の層を山にも使える' if ok else '条件を満たさない。総量の推定の層は製品に入れない'}**"]
    B = A[A.STATION.isin(x.index)]; no = (B.N == 0) | ((B.cm == 0) & (B.ch == 0)); un = (B.cm.isna() | (B.cm > 9)) | (B.ch.isna() | (B.ch > 9)); up = B.cm.between(1, 9) | B.ch.between(1, 9); g = lambda k: B[k].groupby(["STATION", "m", "h"]).L.mean().groupby("STATION").mean().mean(); lo = sample(x.join(A.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())))).reset_index()); o += ["", f"## ずれの原因（低地 {len(x)}地点）", "", f"- 目視：中層・上層の雲がないと分かる時（通報の{100 * no.mean():.0f}%）の下層雲量の平均 {100 * g(no):.1f}%。中層か上層の雲が見える時（{100 * up.mean():.0f}%）{100 * g(up):.1f}%。低い雲などで上が見えない時（{100 * (un & ~up & ~no).mean():.0f}%）{100 * g(un & ~up & ~no):.1f}%", f"- 上が見えない時も「上層雲なし」に含めると {100 * g(~up):.1f}%", f"- 衛星：見えている時刻の低い雲の割合（warm_corrected）{100 * lo.warm_corrected.mean():.1f}%、隠れた割合 {100 * lo.warm_high.mean():.1f}%"]
    import slope_japan as sj
    with rio.open("z132/kiri_slope_cloud_500m.tif") as r: b = {k: (lambda a: np.where(a == 65535, np.nan, a * 1e-4))(r.read(r.descriptions.index(k) + 1).astype(np.float32)) for k in ("warm", "warm_high")}
    z = e.astype(np.float32); hill = z >= 200; t = b["warm"] + PI * b["warm_high"]; u, v, w = (sj.local_diff(k, z, hill) for k in (b["warm"], t, b["warm_high"])); k = hill & np.isfinite(u + v + w); o += ["", "## 順位への影響（標高200 m以上）", "", f"- 同じ標高での差：`warm` と総量の推定の相関 {np.corrcoef(u[k], v[k])[0, 1]:.3f}、`warm` と隠れた割合の相関 {np.corrcoef(u[k], w[k])[0, 1]:+.3f}。差の標準偏差 warm {100 * u[k].std():.2f}、隠れた割合 {100 * w[k].std():.2f} ポイント"]
    import fine100 as f, modis250 as md; R = []; f.RG.update(md.AR)
    from rasterio.warp import reproject, Resampling
    for key in [*md.H14, *md.A16]:
        x_ = glob.glob(f"f/**/f_{key}.npz", recursive=True)
        if not x_: continue
        c = np.load(x_[0]); H_, W_, tr = f.grid(key); X = []
        for a in (b["warm"], t): y_ = np.full((H_, W_), np.nan, np.float32); reproject(a.astype(np.float32), y_, src_transform=rio.transform.from_origin(sj.W, sj.N, sj.D, sj.D), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); X.append(y_)
        mk = (c["tree"] >= .8) & (c["ls_clr"] < .08) & (c["s2_clr"] < .08) & np.isfinite(c["ls"] + X[0] + X[1]) & (c["t_z"] > 100)
        if mk.sum() < 5000: continue
        dv = [q_ - f.box(q_, mk) for q_ in (c["ls"], *X)]; g_ = mk & np.isfinite(sum(dv)); R.append([np.corrcoef(dv[i][g_], dv[0][g_])[0, 1] for i in (1, 2)] + [np.corrcoef(q_[mk], c["ls"][mk])[0, 1] for q_ in X])
    R = np.array(R); o.append(f"- Landsatの雲（上層雲も含む）との相関、{len(R)}山域の平均：約2.5 kmの差で warm {R[:, 0].mean():.3f}、総量の推定 {R[:, 1].mean():.3f}（上がった山域 {int((R[:, 1] > R[:, 0]).sum())}）。山域の中の全体で {R[:, 2].mean():.3f} と {R[:, 3].mean():.3f}（{int((R[:, 3] > R[:, 2]).sum())}）")
    Path("res").mkdir(exist_ok=True); json.dump(dict(mountain=bool(ok)), open("res/verdict_mountain.json", "w")); Path("res/README_mountain.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def final():
    """Leave-one-box-out choice between a constant share and a share that grows with elevation (second addendum of docs/SYNOP_LOW_PLAN.md)."""
    A, H = coded("o/**/o_*.pkl"), coded("o/**/hill.pkl")
    def st(D, hs, need): a = D[D.h.isin(hs)].groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); s = a.groupby("STATION").agg(c=("size", "size"), k=("size", "min"), n=("size", "sum"), T=("mean", "mean")); return s[(s.c == 6 * len(hs)) & (s.k >= need)]
    co = lambda D: D.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median())))  # noqa: E731
    lo, y, hi = st(A, (9, 12, 15), 60), st(A, (9, 15), 60), st(H, (9, 15), 40); off = float((lo["T"] - y["T"].reindex(lo.index)).mean()); hi["T"] += off; lo = lo.join(co(A)); hi = hi.join(co(H)); lo = lo[~lo.index.isin(hi.index) & (lo.z < 400)]; lo["g"], hi["g"] = "低地", "山"; s = sample(pd.concat([lo, hi]).reset_index()); s = s[s.warm.notna()].reset_index(drop=True); s["zc"] = np.clip(s.z / 1000, 0, 2); ar = s.area.to_numpy(); w = 1 / np.sqrt(s.groupby("area").area.transform("size").to_numpy()); y_ = (s["T"] - s.warm).to_numpy(); reg = (s["shift"].fillna(s["shift"].mean()) - s["shift"].mean()).to_numpy(); X = {"π一定": np.stack([s.warm_high], 1), "πが標高で変わる": np.stack([s.warm_high, s.warm_high * s.zc], 1)}; X["πが標高で変わる＋3衛星の地域差"] = np.column_stack([X["πが標高で変わる"], reg]); f = lambda a, k: np.linalg.lstsq(a[k] * w[k, None], y_[k] * w[k], rcond=None)[0]; o = ["# 追補2：標高を入れた最終の式", "", "手順：docs/SYNOP_LOW_PLAN.md の追補2", "", f"地点 {len(s)}（低地 {int((s.g == '低地').sum())}、山 {int((s.g == '山').sum())}）、2度区画 {len(np.unique(ar))}。抜いた区画での予測", "", "|式|低地の誤差|低地のずれ|山の誤差|山のずれ|1,000 m以上のずれ|全体の相関|", "|---|---:|---:|---:|---:|---:|---:|"]; R = {}; lw, mt, h1 = (s.g == "低地").to_numpy(), (s.g == "山").to_numpy(), (s.z >= 1000).to_numpy()  # noqa: E731
    for n, x in X.items():
        p = np.zeros(len(s))
        for a in np.unique(ar): k = ar == a; p[k] = np.clip(s.warm[k] + x[k] @ f(x, ~k), 0, 1)
        e = 100 * (p - s["T"].to_numpy()); R[n] = (abs(e[lw]).mean(), e[lw].mean(), abs(e[mt]).mean(), e[mt].mean(), e[h1].mean()); o.append(f"|{n}|" + "|".join(f"{v:{'+' if i % 2 or i == 4 else ''}.2f}" for i, v in enumerate(R[n])) + f"|{np.corrcoef(p, s['T'])[0, 1]:.2f}|")
        if n == "πが標高で変わる": keep = e
    a, b = R["π一定"], R["πが標高で変わる"]; ok = b[2] < a[2] and abs(b[4]) <= 5 and b[0] <= a[0] + .3; al = np.ones(len(s), bool); B = f(X["πが標高で変わる"], al); C = f(X["π一定"], al); rng = np.random.default_rng(0); ua = np.unique(ar); bs = np.array([f(X["πが標高で変わる"], np.concatenate([np.flatnonzero(ar == q) for q in rng.choice(ua, len(ua))])) for _ in range(5000)]); ci = np.quantile(bs, [.025, .975], 0); o += ["", f"全地点で決めた値：π(z) ＝ {B[0]:.3f}（{ci[0, 0]:.3f}〜{ci[1, 0]:.3f}）＋ {B[1]:.3f}（{ci[0, 1]:.3f}〜{ci[1, 1]:.3f}）× z(km)。π一定なら {C[0]:.3f}", f"抜いた区画での誤差の分布（標高を入れた式、全地点）：5〜95%点 {np.quantile(keep, .05):+.1f}〜{np.quantile(keep, .95):+.1f}ポイント、標準偏差 {keep.std():.1f}", "", f"→ **{'標高を入れた式を採用' if ok else 'π一定の式を使う'}**", "", "## 年代差（同じ地点、9・12・15時、低地）", ""]
    q = {k: st(A[A.t.dt.year.between(*k)], (9, 12, 15), 20)["T"] for k in ((1991, 1999), (2000, 2009), (2010, 2019))}
    for u, v in (((1991, 1999), (2010, 2019)), ((1991, 1999), (2000, 2009))): d = (q[v] - q[u]).dropna(); o.append(f"- {u[0]}〜{u[1]}年 → {v[0]}〜{v[1]}年：{100 * d.mean():+.1f}ポイント（{len(d)}地点、標準偏差 {100 * d.std():.1f}）")
    c = {k: st(H[H.t.dt.year.between(*k)], (9, 15), 15)["T"] for k in ((1973, 1986), (1987, 2009))}; d = (c[1987, 2009] - c[1973, 1986]).dropna(); o.append(f"- 山の地点、1973〜1986年 → 1987〜2009年：{100 * d.mean():+.1f}ポイント（{len(d)}地点、標準偏差 {100 * d.std():.1f}）")
    Path("res").mkdir(exist_ok=True); json.dump(dict(elevation=bool(ok), a=float(B[0]), b=float(B[1]), const=float(C[0]), loo_mae=float(abs(keep).mean()), loo_sd=float(keep.std())), open("res/formula.json", "w")); Path("res/README_formula.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def unused():
    """The frozen formula on stations that took no part in choosing it (last section of docs/SYNOP_LOW_PLAN.md)."""
    A, H = coded("o/**/o_*.pkl"), coded("o/**/hill.pkl"); g = lambda D, hs: D[D.h.isin(hs)].groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index()  # noqa: E731
    def st(D, hs, need): a = g(D, hs); s = a.groupby("STATION").agg(c=("size", "size"), k=("size", "min"), n=("size", "sum"), T=("mean", "mean")); return s[(s.c == 6 * len(hs)) & (s.k >= need)]
    used = set(st(A, (9, 12, 15), 60).index) | set(st(H, (9, 15), 40).index); s = st(A, (9, 15), 40); s = s[~s.index.isin(used)]; s["T"] += .0008; s = s.join(A.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median())), y0=("t", lambda v: v.min().year), y1=("t", lambda v: v.max().year))); s = sample(s.reset_index()); n0 = len(s); s = s[s.warm.notna()].reset_index(drop=True); pi = .570 + .107 * np.clip(s.z / 1000, 0, 2); P = {"公開版": s.warm, "一律": s.warm + UNI, "全量（区画の値がある所。ない所は一律）": s.warm + s["shift"].fillna(UNI), "warm_corrected": s.warm_corrected, "新しい式（固定）": s.warm + s.warm_high * pi}; rng = np.random.default_rng(0); ua = s.area.unique(); bx = [np.flatnonzero(s.area == a) for a in ua]; dr = [np.concatenate([bx[i] for i in rng.integers(0, len(ua), len(ua))]) for _ in range(5000)]; o = ["# 最終確認：式に使っていない地点", "", "手順：docs/SYNOP_LOW_PLAN.md の最終確認", "", f"条件を満たす地点 {n0}、うち地図にある {len(s)}（2度区画 {len(ua)}）。標高 {s.z.min():.0f}〜{s.z.max():.0f} m（200 m以上 {int((s.z >= 200).sum())}）。通報の終わりの年の中央値 {s.y1.median():.0f}。真値の平均 {100 * s['T'].mean():.1f}%", "", "|案|平均絶対誤差|ずれ（95%区間）|地点間の相関|", "|---|---:|---|---:|"]; M = {}
    for k, v in P.items(): e = 100 * (v - s["T"]).to_numpy(); q = [e[d].mean() for d in dr]; M[k] = (abs(e).mean(), e.mean()); o.append(f"|{k}|{abs(e).mean():.2f}|{e.mean():+.2f}（{np.quantile(q, .025):+.2f}〜{np.quantile(q, .975):+.2f}）|{np.corrcoef(v, s['T'])[0, 1]:.2f}|")
    a = M["新しい式（固定）"]; ok = a[0] <= 5 and abs(a[1]) <= 3 and a[0] < M["一律"][0]; o += ["", f"→ **{'条件を満たす。総量の推定の層を次の版に入れる' if ok else '条件を満たさない。層を入れない'}**"]; Path("res").mkdir(exist_ok=True); json.dump(dict(ok=bool(ok), n=len(s), mae=float(a[0]), bias=float(a[1])), open("res/verdict_unused.json", "w")); Path("res/README_unused.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


score = main
