"""The four checks of the night-time layer (docs/NIGHT_PLAN.md). score | build OUT. Aggregates only."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt, night_dev as nd, night_dev2 as d2, night_map as nm
KYB = (30, 34, 129, 132.2)


def load():
    L = {}
    for f in sorted(glob.glob("st/**/n_*.npz", recursive=True)):
        s = np.load(f); ix = s["ix"]
        for k in s.files:
            if k != "ix": L.setdefault(k, np.zeros(s[k].shape[:-1] + (1535865,), s[k].dtype))[..., ix] = s[k]
    return L


def share(t, i=0, need=30):
    """Mean over the six months of low (i = 0) or hidden (i = 2) looks over all looks."""
    n = t[:, 1].astype(np.float32); return np.where((n >= need).all(0), (t[:, i] / np.maximum(n, 1)).mean(0), np.nan).astype(np.float32)


def cells(a, b, z, hill, need=400):
    """Correlation of the equal-elevation differences of two maps in each 1-degree cell."""
    import hima500 as hm
    R = []
    for i in range(0, sj.NR, 200):
        for j in range(0, sj.NC, 200):
            s = np.s_[i:i + 200, j:j + 200]; m = hill[s] & np.isfinite(a[s] + b[s])
            if m.sum() < need: continue
            x, y = (hm.resid(v[s], z[s], m)[0] for v in (a, b)); k = np.isfinite(x) & np.isfinite(y); R.append(dict(lat=int(sj.N - 1 - i // 200), lon=int(sj.W + j // 200), n=int(k.sum()), r=float(np.corrcoef(x[k], y[k])[0, 1]), sa=float(x[k].std()), sb=float(y[k].std())))
    return pd.DataFrame(R)


def boot(d, b, rng, n=10000): u = np.unique(b); S, N = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (n, len(u))); v = S[i].sum(1) / N[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])


def airports(o):
    """Check 1: airports, 2024-2026, night classes against the published daytime classes at 15:00 JST."""
    import night_dev3 as d3
    S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); px, _ = nd.pixels(S[["lat", "lon"]].to_numpy()); k = (px >= 0).sum(1) >= 5; S, px = S[k].reset_index(drop=True), px[k]; M = [m for m in nm.MONTHS if m >= "2024"]; r = nd.looks(px, M); C = np.full((0,) + px.shape, 255, np.uint8); key = None; Y = {}
    for c in range(nt.NCH):
        w = (px >= d2.CH[c][0]) & (px <= d2.CH[c][-1])
        if not w.any(): continue
        f = np.load(glob.glob(f"yn/**/yn{c}.npz", recursive=True)[0]); y = f["y"]; kk = [a + b for a, b in zip(f["d"].astype(str), f["s"].astype(str))]
        if key is None: key = {a: n for n, a in enumerate(kk)}; C = np.full((len(kk),) + px.shape, 255, np.uint8)
        C[:, w] = y[:, px[w] - d2.CH[c][0]]; del y
    val, low, hid = (C < 255).sum(2), (C == 1).sum(2), (C == 2).sum(2); i = np.array([key.get(a + b, -1) for a, b in zip(r.day, r.sat)]); ok = i >= 0; r, i = r[ok].copy(), i[ok]; n = val[i, r.p]; r["L"], r["H"] = low[i, r.p] / np.maximum(n, 1), hid[i, r.p] / np.maximum(n, 1); r = r[n >= 5]; N = nd.match(r, nd.reports(), S); D = d3.day(px, S, M); f = lambda x: (lambda u: (len(u), u.station.nunique(), np.average(u.low, weights=u.L), np.average(u.low, weights=1 - u.L)))(x[x.H < .5]); same = set(N.station) & set(D.station); la, lo = S.set_index("station").lat, S.set_index("station").lon; kyu = {s for s in same if KYB[0] < la[s] < KYB[1] and KYB[2] < lo[s] < KYB[3]}; T = {}  # noqa: E731
    o += ["## 1. 空港の通報（2024〜2026年、5〜10月）", "", "|空港|時刻|見えた回数|空港の数|「低い雲」の時の通報の下層雲量|「晴れ」の時|差|", "|---|---|---:|---:|---:|---:|---:|"]
    for nm_, K in (("夜も昼も通報のある空港", same), ("うち九州", kyu)):
        for h, X in (("夜（1時半ごろ）", N), ("昼の版（15時）", D)): a = f(X[X.station.isin(K)]); T[nm_, h[0]] = a[2] - a[3]; o.append(f"|{nm_}|{h}|{a[0]}|{a[1]}|{a[2]:.3f}|{a[3]:.3f}|**{a[2] - a[3]:.3f}**|")
    g = lambda X: X[X.station.isin(same) & (X.H < .5)].groupby("station").agg(n=("L", "size"), L=("L", "mean"), low=("low", "mean")); G, Dd = g(N), g(D); q = T["夜も昼も通報のある空港", "夜"] / T["夜も昼も通報のある空港", "昼"]; h = N[N.station.isin(same)]; o += ["", f"夜の差は昼の版の {100 * q:.0f}%（条件：80%以上）→ **{'満たす' if q >= .8 else '満たさない'}**。隠れた時の通報の下層雲量は夜 {h.low[h.H >= .5].mean():.2f}。空港ごとの割合の相関（100回以上）：夜 {G[G.n >= 100].L.corr(G[G.n >= 100].low):.2f}（{int((G.n >= 100).sum())}空港）、昼 {Dd[Dd.n >= 100].L.corr(Dd[Dd.n >= 100].low):.2f}（{int((Dd.n >= 100).sum())}空港）。", ""]; return bool(q >= .8), float(q)  # noqa: E731


def observers(o, F, rng):
    """Check 2: observers' low cloud at 03:00 JST."""
    import kyushu_month as km, synop_score as ss
    q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = km.setup(); A = ss.coded("on/**/on_*.pkl"); a = A.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30]; T = {h: (lambda v: v.mean(1).where(v.notna().all(1)))(a[a.h == h].pivot(index="STATION", columns="m", values="mean").reindex(columns=range(5, 11))) for h in (21, 0, 3, 6)}; s = s.copy()
    for h in T: s[f"T{h}"] = T[h].reindex(s.STATION).to_numpy()
    s["S"] = np.clip(s.warm + s.warm_high * (f_ + g), 0, 1); s["nl"], s["nh"] = km.sample(F["low"], P), km.sample(F["hid"], P); s["T15"] = .25 * s.T21 + .75 * s.T3; print("OUT stations", len(s), "with 03 h", int(s.T3.notna().sum()), "21 h", int(s.T21.notna().sum()), "00 h", int(s.T0.notna().sum()), "06 h", int(s.T6.notna().sum()), "on the night map", int(s.nl.notna().sum())); s = s[s.T3.notna() & s.nl.notna()].reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); D = np.stack([111.2 * np.hypot(P[:, 0] - x[0], (P[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P]); far = D >= 40; one = np.ones(len(s)); zk = np.clip(s.z.to_numpy() / 1000, 0, 2); X = np.column_stack([one, zk]); box = np.array([f"{int(x)}_{int(y)}" for x, y in P])
    def predict(Tn):
        nat = np.array([(Tn - s.S.to_numpy())[far[i]].mean() for i in range(len(s))]); B0 = np.clip(s.S + nat, 0, 1).to_numpy(); e = (Tn - s.S.to_numpy()) - nat; B1 = np.clip(s.S + nat + km.field(P, e, one, 75, 1), 0, 1).to_numpy(); pi = ((Tn - s.nl) / s.nh).to_numpy(); ab = np.stack([np.linalg.lstsq(X[far[i]], pi[far[i]], rcond=None)[0] for i in range(len(s))]); fit = (X * ab).sum(1); full = np.linalg.lstsq(X, pi, rcond=None)[0]; rr = pi - X @ full; N0 = np.clip(s.nl + s.nh * fit, 0, 1).to_numpy(); N1 = np.clip(s.nl + s.nh * (fit + km.field(P, rr, one, 75, 1)), 0, 1).to_numpy(); return dict(B0=B0, B1=B1, N0=N0, N1=N1), full, pi
    G = {"全国": one > 0, "九州（北緯30〜34度）": s.ky.to_numpy(), "標高400 m以上": s.z.to_numpy() >= 400, "南西諸島": s.isl.to_numpy(), "ほか": (~s.ky & ~s.isl).to_numpy()}; nmz = dict(B0="昼の総量＋全国共通の差", B1="昼の総量＋まわりの地点の差の補間", N0="夜の地図（標高の式だけ）", N1="**夜の地図（まわりの地点で合わせる）**"); ver = {}
    for lab, Tn in (("3時（主）", s.T3.to_numpy()), ("21時と3時の内挿（参考）", s.T15.to_numpy())):
        k = np.isfinite(Tn)
        if not k.all(): Tn = np.where(k, Tn, s.T3)
        E, full, pi = predict(Tn); o += [f"## 2. 気象台の目視：{lab}", "", f"地点 {len(s)}。目視の下層雲量の平均：夜 {100 * Tn.mean():.1f}%、昼（9・15時）{100 * s['T'].mean():.1f}%。夜に見えた低い雲 {100 * s.nl.mean():.1f}%、隠れた {100 * s.nh.mean():.1f}%。隠れた時刻の補正の割合：{full[0]:.3f} ＋ {full[1]:+.3f}×標高km（地点間のSD {pi.std():.2f}）", "", "|方法|" + "|".join(f"{n}（{int(m.sum())}）" for n, m in G.items()) + "|地点間の相関|", "|---|" + "---:|" * (len(G) + 1)]
        for n, v in E.items(): o.append(f"|{nmz[n]}|" + "|".join(f"{100 * abs(v - Tn)[m].mean():.2f}（{100 * (v - Tn)[m].mean():+.1f}）" for m in G.values()) + f"|{np.corrcoef(v, Tn)[0, 1]:.2f}|")
        d0, d1 = (boot(100 * (abs(E["N1"] - Tn) - abs(E[b] - Tn)), box, rng) for b in ("B0", "B1")); ky = G["九州（北緯30〜34度）"]; dk = boot(100 * (abs(E["N1"] - Tn) - abs(E["B1"] - Tn))[ky], box[ky], rng); C = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"; o += ["", "誤差の平均（かっこ内はずれ）、ポイント。40 km以内の地点を抜いて予測。", "", f"- 夜の地図 − 昼の総量＋全国共通の差：**{C(d0)}**", f"- 夜の地図 − 昼の総量＋まわりの地点の差の補間（厳しい比較）：**{C(d1)}**、九州だけ {C(dk)}", ""]; ver[lab[0]] = (bool(d0[2] < 0), bool(d1[2] < 0))  # noqa: E731
    Z = np.column_stack([one, zk, s.lat - 36, s.lon - 137]); rs = lambda x: x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; do = (s.T3 - s["T"]).to_numpy(); ds = ((s.nl + .57 * s.nh) - (s.warm + .57 * s.warm_high)).to_numpy(); o += [f"「夜−昼」の差（目視と衛星、地点間）の相関 {np.corrcoef(do, ds)[0, 1]:.2f}、標高・緯度・経度をそろえると {np.corrcoef(rs(do), rs(ds))[0, 1]:.2f}。目視の「夜−昼」の平均 {100 * do.mean():+.1f}（SD {100 * do.std():.1f}）、衛星 {100 * ds.mean():+.1f}（SD {100 * ds.std():.1f}）ポイント。", "", f"条件（3時、全国共通の差に勝つ）→ **{'満たす' if ver['3'][0] else '満たさない'}**。厳しい比較 → **{'勝つ' if ver['3'][1] else '勝てない'}**", ""]; return ver["3"], s  # noqa: E731


def score():
    import kyushu_month as km
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); L = load(); full = lambda v: km.full(v.astype(np.float32), q); z = np.nan_to_num(full(q["z"])); hill = z >= 200; F = dict(low=full(share(L["all"])), hid=full(share(L["all"], 2))); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; ky = lambda c: c.lat.between(30, 33) & c.lon.between(129, 131)  # noqa: E731
    n = L["all"][:, 1]; o = ["# 夜の低い雲（午前1時半ごろ）：4つの確かめ", "", "手順と決まり：docs/NIGHT_PLAN.md（判定は2023年だけで決めた）", "", f"2023〜2026年の5〜10月。画素あたりの観測回数の中央値 {np.median(n.sum(0)):.0f}（月ごと {'、'.join(str(int(np.median(x))) for x in n)}）。標高200 m以上の平均：夜に見えた低い雲 {100 * np.nanmean(F['low'][hill]):.1f}%、隠れた {100 * np.nanmean(F['hid'][hill]):.1f}%、値のある画素 {100 * np.isfinite(F['low'][hill]).mean():.0f}%", ""]
    c1, r1 = airports(o); k0 = len(o); print("\n".join(o), flush=True); c2, s = observers(o, F, rng); print("\n".join(o[k0:]), flush=True)
    a, b = (full(share(L[h], need=15)) for h in "AB"); C = cells(a, b, z, hill); c3 = bool(C.r.median() >= .5 and (C.r > 0).mean() >= .8); w = pub_day(); Dd = cells(F["low"], w, z, hill); o += ["## 3. 再現性（日付の2組、「同じ標高での差」、標高200 m以上）", "", f"1度区画 {len(C)}：相関の中央値 **{C.r.median():.2f}**（四分位 {C.r.quantile(.25):.2f}〜{C.r.quantile(.75):.2f}）、正の区画 {100 * (C.r > 0).mean():.0f}%。九州の{int(ky(C).sum())}区画の中央値 {C[ky(C)].r.median():.2f} → **{'満たす' if c3 else '満たさない'}**", f"参考：夜の低い雲と、昼の `warm` の「同じ標高での差」の相関は中央値 {Dd.r.median():.2f}（九州 {Dd[ky(Dd)].r.median():.2f}）。", ""]
    mo = {k: L[k].astype(np.float32) for k in ("moon", "moonA", "moonB")}; fr = lambda t, i, need: full(np.where(t[0] >= need, t[i] / np.maximum(t[0], 1), np.nan)); X = cells(fr(mo["moon"], 1, 60), fr(mo["moon"], 2, 60), z, hill); X2 = cells(fr(mo["moonA"], 1, 30), fr(mo["moonB"], 2, 30), z, hill); X3 = cells(fr(mo["moonA"], 2, 30), fr(mo["moonB"], 2, 30), z, hill); X4 = cells(fr(mo["moonA"], 1, 30), fr(mo["moonB"], 1, 30), z, hill); c4 = bool(X.r.mean() >= .5 and (X.r > 0).mean() >= .8); zz = q["z"]; T = mo["moon"]  # noqa: E731
    hit = lambda m: (T[3][m].sum() / T[2][m].sum(), (T[1] - T[3])[m].sum() / (T[0] - T[2])[m].sum(), T[1][m].sum() / T[0][m].sum(), T[2][m].sum() / T[0][m].sum()); o += ["## 4. 月明かり（2024〜2026年、同じ晩の別の原理の画像）", "", f"画素あたりの回数の中央値 {np.median(T[0]):.0f}。月明かりは薄い上層の雲でも明るく写るので、割合そのものは大きめになる。", "", "|標高|明るい時に低い雲とした割合|暗い時に低い雲とした割合|低い雲の割合|明るい割合|", "|---|---:|---:|---:|---:|", *("|{}|{:.2f}|{:.2f}|{:.2f}|{:.2f}|".format(n_, *hit(m)) for n_, m in (("400 m未満", zz < 400), ("400〜1,000 m", (zz >= 400) & (zz < 1000)), ("1,000 m以上", zz >= 1000))), "", f"「同じ標高での差」の相関（1度区画 {len(X)}）：平均 **{X.r.mean():.2f}**（四分位 {X.r.quantile(.25):.2f}〜{X.r.quantile(.75):.2f}）、正の区画 {100 * (X.r > 0).mean():.0f}%。九州の{int(ky(X).sum())}区画の平均 {X[ky(X)].r.mean():.2f} → **{'満たす' if c4 else '満たさない'}**", f"参考（日付を分けて比べる）：赤外の片方と月明かりのもう片方 {X2.r.mean():.2f}、月明かりどうし {X3.r.mean():.2f}、赤外どうし {X4.r.mean():.2f}", ""]  # noqa: E731
    ok = [c1, c2[0], c3, c4]; o += ["## 判定", "", f"1 空港 {'○' if c1 else '×'}、2 目視 {'○' if c2[0] else '×'}（厳しい比較 {'○' if c2[1] else '×'}）、3 再現性 {'○' if c3 else '×'}、4 月明かり {'○' if c4 else '×'} → **{'4つとも満たす。全国の夜の層として加える' if all(ok) else '1〜3だけ満たす。参考の層' if all(ok[:3]) else '加えない'}**", "", "## 標高ごとの夜と昼（九州と全国、見えた低い雲の割合、%）", "", "|範囲|標高|画素|夜に見えた低い雲|隠れた|昼に見えた低い雲（warm）|隠れた（warm_high）|", "|---|---|---:|---:|---:|---:|---:|"]; wh = pub_day("warm_high"); K = np.zeros(z.shape, bool); K[np.ix_((lat > 30) & (lat < 34), (lon > 129) & (lon < 132.2))] = True
    for n_, m0 in (("九州", K), ("全国", np.ones_like(K))):
        for u, v in ((0, 200), (200, 600), (600, 1000), (1000, 1500), (1500, 3800)):
            m = m0 & (z >= max(u, 1)) & (z < v) & np.isfinite(F["low"] + w)
            if m.sum() > 50: o.append(f"|{n_}|{u}〜{v} m|{int(m.sum())}|{100 * F['low'][m].mean():.1f}|{100 * F['hid'][m].mean():.1f}|{100 * w[m].mean():.1f}|{100 * wh[m].mean():.1f}|")
    Path("res").mkdir(exist_ok=True); C.round(3).to_csv("res/cells_dates.csv", index=False); X.round(3).to_csv("res/cells_moon.csv", index=False); json.dump(dict(airport=c1, observers=c2[0], strict=c2[1], dates=c3, moon=c4), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def pub_day(n="warm"):
    import kyushu_month as km
    return km.pub(n)[0] if isinstance(km.pub(n), (list, tuple)) else km.pub(n)


def few_looks(L, q, full):
    """Very hot places (steelworks, craters): 3.7 um saturates in clear nights, so only the looks under cloud are left. Fewer than 80 % of the looks around."""
    from scipy.ndimage import uniform_filter, label
    n = np.nan_to_num(full(L["all"][:, 1].sum(0))); m = np.zeros(n.shape, bool); m[q["i"], q["j"]] = True; loc = uniform_filter(n.astype(np.float64), 41) / np.maximum(uniform_filter(m.astype(np.float64), 41), 1e-6); hot = m & (n < .8 * loc); lb, c = label(hot, np.ones((3, 3))); k = np.bincount(lb.ravel())[1:]; print("OUT hot places without values:", int(hot.sum()), "pixels in", c, "groups; largest", [(int(k[i]), round(46 - (np.nonzero(lb == i + 1)[0].mean() + .5) * .005, 2), round(122 + (np.nonzero(lb == i + 1)[1].mean() + .5) * .005, 2)) for i in np.argsort(-k)[:12]]); return hot


def maps():
    """Final night layers: visible low cloud, hidden share, total fitted to the observers' 03:00 reports, equal-elevation difference, quality."""
    import kyushu_month as km, synop_score as ss
    from scipy.ndimage import map_coordinates as mc
    q = np.load("p/px.npz"); L = load(); full = lambda v: km.full(v.astype(np.float32), q); z = np.nan_to_num(full(q["z"])); hill = z >= 200; F = dict(low=full(share(L["all"])), hid=full(share(L["all"], 2))); hot = few_looks(L, q, full); F["low"][hot] = np.nan; F["hid"][hot] = np.nan; s = km.setup()[1].copy(); P = s[["lat", "lon"]].to_numpy(); A = ss.coded("on/**/on_*.pkl"); a = A[A.h == 3].groupby(["STATION", "m"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30].pivot(index="STATION", columns="m", values="mean").reindex(columns=range(5, 11)); s["T3"] = a.mean(1).where(a.notna().all(1)).reindex(s.STATION).to_numpy(); s["nl"], s["nh"] = km.sample(F["low"], P), km.sample(F["hid"], P); s = s[s.T3.notna() & s.nl.notna()].reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); X = np.column_stack([np.ones(len(s)), np.clip(s.z / 1000, 0, 2)]); pi = ((s.T3 - s.nl) / s.nh).to_numpy(); b = np.linalg.lstsq(X, pi, rcond=None)[0]; r = pi - X @ b
    la, lo = np.arange(46, 23.9, -.05), np.arange(122, 147.1, .05); N = np.stack(np.meshgrid(la, lo, indexing="ij"), -1).reshape(-1, 2); I, J = np.meshgrid((np.arange(sj.NR) + .5) * sj.D / .05, (np.arange(sj.NC) + .5) * sj.D / .05, indexing="ij"); g = mc(km.field(P, r, np.ones(len(s)), 75, 1, N, 0).reshape(len(la), len(lo)).astype(np.float32), [I, J], order=1); tot = np.clip(F["low"] + F["hid"] * (b[0] + b[1] * np.clip(z / 1000, 0, 2) + g), 0, 1); e = 100 * (km.sample(tot, P) - s.T3); print("OUT share under high cloud = %.3f + %.3f km + regional; at the %d stations of the fit: mean abs error %.2f, bias %.2f" % (*b, len(s), abs(e).mean(), e.mean())); d = sj.local_diff(F["low"], z, hill)
    A1, B1 = (full(share(L[h], need=15)) for h in "AB"); C = cells(A1, B1, z, hill); T = L["moon"].astype(np.float32); fr = lambda i: full(np.where(T[0] >= 60, T[i] / np.maximum(T[0], 1), np.nan)); M = cells(fr(1), fr(2), z, hill).set_index(["lat", "lon"]); C["moon"] = [M.r.get((x, y), np.nan) for x, y in zip(C.lat, C.lon)]; C["ok"] = (C.r >= .5) & (C.moon > 0); fl = np.where(hill & np.isfinite(F["low"]), 2, 0).astype(np.uint8)  # noqa: E731
    for c in C.itertuples(): i, j = int(sj.N - 1 - c.lat) * 200, int(c.lon - sj.W) * 200; w = np.s_[i:i + 200, j:j + 200]; fl[w] = np.where(hill[w], 1 if c.ok else 3, 0)
    print("OUT cells passed", int(C.ok.sum()), "of", len(C), "failed", C[~C.ok][["lat", "lon", "r", "moon"]].round(2).values.tolist()); return q, L, F, z, hill, tot, d, C, fl, s, b[0] + b[1] * np.clip(z / 1000, 0, 2) + g


def build(out):
    import rasterio as rio, rasterio.shutil  # noqa: F401
    q, L, F, z, hill, tot, d, C, fl, s, PI = maps(); o = Path(out); o.mkdir(exist_ok=True); tr = rio.transform.from_origin(sj.W, sj.N, sj.D, sj.D)
    def cog(name, B, dt, nod, desc, scale=None):
        with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(B), dtype=dt, crs="EPSG:4326", transform=tr, nodata=nod, compress="deflate") as f:
            for k, (b, n) in enumerate(zip(B, desc)): f.write(b.astype(dt), k + 1); f.set_band_description(k + 1, n)
            if scale: f.scales = [scale] * len(B)
        rio.shutil.copy("t.tif", o / f"{name}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest")
    u = lambda x: np.where(np.isfinite(x), np.round(np.nan_to_num(x) * 1e4), 65535); n = np.zeros(z.shape, np.float32); n[q["i"], q["j"]] = L["all"][:, 1].sum(0); cog("kiri_slope_cloud_500m_night", [u(F["low"]), u(F["hid"]), u(tot)], "uint16", 65535, ["night_low", "night_high", "night_total"], 1e-4); cog("kiri_slope_cloud_500m_night_equal_elevation_difference", [np.where(np.isfinite(d), np.round(np.nan_to_num(d) * 1e4), -32768)], "int16", -32768, ["night_low_minus_local_mean_at_same_elevation"], 1e-4); cog("kiri_slope_cloud_500m_night_quality", [fl, np.minimum(n // 10, 255)], "uint8", None, ["cell_check_1ok_2untested_3failed_0below200m", "n_looks_div10"])  # noqa: E731
    X = by_month(q, L, tot, PI); cog("kiri_slope_cloud_500m_night_by_month", [u(x) for x in X], "uint16", 65535, [f"night_total_{m}" for m in MN], 1e-4); table(q, L, F, C, tot, o)
    C.round(3).rename(columns=dict(r="correlation_of_two_halves_of_dates", moon="correlation_with_moonlight", ok="passed"))[["lat", "lon", "n", "correlation_of_two_halves_of_dates", "correlation_with_moonlight", "passed"]].to_csv(o / "validation_night_cells.csv", index=False); preview(q, L, F, z, tot, d)


def preview(q, L, F, z, tot, d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, kyushu_month as km, rasterio as rio  # noqa: E702
    from matplotlib.colors import LinearSegmentedColormap as LC
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 15}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#e4eefb", "#a9c8ef", "#6fa3e4", "#2a6fc9", "#0f3468"]); DIV = LC.from_list("d", ["#2a6fc9", "#a9c6ee", "#f4f4f1", "#f0b493", "#c2551b"]); GR = LC.from_list("g", ["#f4f4f1", "#c9c9c2", "#8c8c84", "#3b3b36"]); [c.set_bad("#e9e9e4") for c in (SEQ, DIV, GR)]; rd = lambda f, n: (lambda s: np.where((a := s.read(s.descriptions.index(n) + 1).astype(np.float32)) == s.nodata, np.nan, a * 1e-4))(rio.open(f)); day = rd("z17/kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate"); dd = rd("z17/kiri_slope_cloud_500m_equal_elevation_difference.tif", "warm_minus_local_mean_at_same_elevation")  # noqa: E731
    lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D
    for nm_, b, st, asp, sz in (("kyushu", (129.2, 30.1, 132.2, 34.1), 1, 1.18, (17, 15.5)), ("japan", (128.6, 30, 146, 45.6), 4, 1.25, (18, 13.5))):
        w = np.s_[np.searchsorted(-lat, -b[3]):np.searchsorted(-lat, -b[1]):st, np.searchsorted(lon, b[0]):np.searchsorted(lon, b[2]):st]; T = [100 * x[w] for x in (day, tot)]; lim = np.nanquantile(np.stack(T), [.005, .995]); E = [100 * x[w] for x in (dd, d)]; h = np.ceil(np.nanquantile(abs(np.stack(E)), .99)); df = T[1] - T[0]; h2 = np.ceil(np.nanquantile(abs(df), .99)); fig, ax = plt.subplots(2, 3, figsize=sz, layout="constrained")
        for a, x, t in zip(ax[0, :2], T, ("昼の低い雲の総量", "夜（1時半ごろ）の低い雲の総量")): i1 = a.imshow(x, cmap=SEQ, vmin=lim[0], vmax=lim[1], aspect=asp, interpolation="nearest"); a.set_title(t, loc="left")
        i2 = ax[0, 2].imshow(df, cmap=DIV, vmin=-h2, vmax=h2, aspect=asp, interpolation="nearest"); ax[0, 2].set_title("夜 − 昼", loc="left")
        for a, x, t in zip(ax[1, :2], E, ("昼：同じ標高での差", "夜：同じ標高での差")): i3 = a.imshow(x, cmap=DIV, vmin=-h, vmax=h, aspect=asp, interpolation="nearest"); a.set_title(t, loc="left")
        zz = np.where(z[w] > 0, z[w], np.nan); i4 = ax[1, 2].imshow(zz, cmap=GR, vmin=0, vmax=np.nanquantile(zz, .995), aspect=asp, interpolation="nearest"); ax[1, 2].set_title("標高", loc="left"); [(a.set_xticks([]), a.set_yticks([]), a.spines[:].set_visible(False)) for a in ax.ravel()]
        for i, a, t in ((i1, ax[0, :2], "雲量の推定（%、5〜10月）"), (i2, ax[0, 2], "ポイント（橙＝夜に多い）"), (i3, ax[1, :2], "ポイント（橙＝まわりの同じ標高より多い）"), (i4, ax[1, 2], "m")): fig.colorbar(i, ax=a, shrink=.7, location="bottom", label=t)
        fig.savefig(f"pv/night_{nm_}.png", dpi=70); plt.close(fig)
    # months over Kyushu, and basins known for fog
    w = np.s_[np.searchsorted(-lat, -34.1):np.searchsorted(-lat, -30.1), np.searchsorted(lon, 129.2):np.searchsorted(lon, 132.2)]; al = L["all"].astype(np.float32); X = [100 * km.full(np.where(al[m, 1] >= 30, al[m, 0] / np.maximum(al[m, 1], 1), np.nan).astype(np.float32), q)[w] for m in range(6)]; lim = np.nanquantile(np.stack(X), [.005, .995]); fig, ax = plt.subplots(2, 3, figsize=(17, 15.5), layout="constrained")
    for a, x, m in zip(ax.ravel(), X, range(5, 11)): i = a.imshow(x, cmap=SEQ, vmin=lim[0], vmax=lim[1], aspect=1.18, interpolation="nearest"); a.set_title(f"{m}月", loc="left"); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    fig.colorbar(i, ax=ax, shrink=.5, location="bottom", label="夜（1時半ごろ）に見えた低い雲（%）"); fig.savefig("pv/night_kyushu_months.png", dpi=70)
    G = (("人吉盆地", 32.21, 130.75), ("都城盆地", 31.73, 131.07), ("日田盆地", 33.32, 130.94), ("由布院", 33.265, 131.355), ("阿蘇谷", 32.955, 131.10), ("大口盆地", 32.05, 130.61), ("三次盆地", 34.80, 132.85), ("大洲盆地", 33.51, 132.55), ("津山盆地", 35.06, 134.00), ("亀岡盆地", 35.02, 135.56), ("豊岡盆地", 35.54, 134.82), ("高山盆地", 36.14, 137.25), ("遠野盆地", 39.33, 141.53), ("富良野盆地", 43.34, 142.39), ("名寄盆地", 44.36, 142.46), ("屋久島山頂部", 30.335, 130.505), ("霧島山", 31.93, 130.86), ("九重山", 33.085, 131.25), ("祖母山", 32.83, 131.35), ("市房山", 32.31, 131.10)); oc = km.full(np.where(al[5, 1] >= 30, al[5, 0] / np.maximum(al[5, 1], 1), np.nan).astype(np.float32), q); R = []
    for n, a, b in G: i, j = int((sj.N - a) / sj.D), int((b - sj.W) / sj.D); g = lambda x, k=2: 100 * float(np.nanmean(x[i - k:i + k + 1, j - k:j + k + 1])); R.append((n, round(float(z[i - 2:i + 3, j - 2:j + 3].mean())), *(round(v, 1) for v in (g(day), g(tot), g(dd), g(d), g(F["low"]), g(F["low"], 40), g(oc), g(oc, 40)))))  # noqa: E731
    print("OUT " + pd.DataFrame(R, columns=["place", "z", "day_total", "night_total", "day_equal_elev", "night_equal_elev", "night_seen", "night_seen_40km", "oct_seen", "oct_seen_40km"]).to_string().replace("\n", "\nOUT "))


def diagnose():
    """Is the clear-sky reference pulled down where cloud is frequent? References, shares and moonlight by place; mountain stations."""
    import kyushu_month as km, synop_score as ss, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E702
    q = np.load("p/px.npz"); L = load(); z = q["z"]; la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); a0, c0 = L["a0"] / 20., L["c0"] / 2.; al = L["all"].astype(np.float32); lowm, hidm = al[:, 0] / np.maximum(al[:, 1], 1), al[:, 2] / np.maximum(al[:, 1], 1); vis = al[:, 0] / np.maximum(al[:, 1] - al[:, 2], 1); mo = (L["moon"].astype(np.float32) + L["moon2023"]); print("OUT all land: a0 quantiles by month", {m: np.round(np.nanquantile(a0[k], [.01, .05, .25, .5, .75, .95, .99]), 2).tolist() for k, m in enumerate(range(5, 11))}); print("OUT correlation of a0 with the share of low cloud among visible looks, by month", [round(float(np.corrcoef(a0[k][np.isfinite(a0[k])], vis[k][np.isfinite(a0[k])])[0, 1]), 2) for k in range(6)])
    box = lambda s, n, w, e: (la > s) & (la < n) & (lo > w) & (lo < e); PL = {"屋久島": box(30.2, 30.48, 130.35, 130.7), "口永良部島": box(30.42, 30.5, 130.15, 130.28), "種子島": box(30.3, 30.85, 130.83, 131.1), "九州山地（宮崎・熊本の県境）": box(32.1, 32.8, 130.9, 131.3), "霧島": box(31.85, 32.0, 130.75, 131.0), "背振": box(33.35, 33.5, 130.2, 130.5), "大隅": box(31.1, 31.6, 130.75, 131.1), "鈴鹿・大台": box(34.0, 34.4, 135.9, 136.25)}  # noqa: E731
    for n, m0 in PL.items():
        for u, v in ((0, 300), (300, 700), (700, 1100), (1100, 2000)):
            m = m0 & (z >= u) & (z < v)
            if m.sum() < 25: continue
            print("OUT", n, f"{u}-{v} m", int(m.sum()), "| a0 by month", np.round(np.nanmedian(a0[:, m], 1), 2).tolist(), "| c0", np.round(np.nanmedian(c0[:, m], 1), 1).tolist(), "| low among visible (%)", np.round(100 * al[:, 0][:, m].sum(1) / (al[:, 1] - al[:, 2])[:, m].sum(1)).astype(int).tolist(), "| hidden (%)", np.round(100 * hidm[:, m].mean(1)).astype(int).tolist(), "| moonlit looks: bright %.2f low %.2f, low when bright %.2f, low when dark %.2f, n %d" % (mo[2][m].sum() / mo[0][m].sum(), mo[1][m].sum() / mo[0][m].sum(), mo[3][m].sum() / mo[2][m].sum(), (mo[1] - mo[3])[m].sum() / (mo[0] - mo[2])[m].sum(), np.median(mo[0][m])), flush=True)
    s = km.setup()[1]; A = ss.coded("on/**/on_*.pkl"); a = A.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 20]; co = A.groupby("STATION").agg(z=("ELEVATION", lambda v: float(pd.to_numeric(v).median())), lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), y0=("t", lambda v: v.min().year), y1=("t", lambda v: v.max().year)); h = co[co.z >= 400]; F = dict(low=km.full(share(L["all"]), q), hid=km.full(share(L["all"], 2), q)); day = s.set_index("STATION")["T"]; P = h[["lat", "lon"]].to_numpy(); nl, nh = km.sample(F["low"], P), km.sample(F["hid"], P); w = a.pivot_table(index="STATION", columns="h", values="mean", aggfunc="mean"); c = a.pivot_table(index="STATION", columns="h", values="size", aggfunc="size")
    for k, (i, r) in enumerate(h.iterrows()): print("OUT hill station z %.0f lat %.1f" % (r.z, r.lat), "years", r.y0, r.y1, "observed minus own daytime mean by hour (months with data)", {int(x): (round(100 * float(w.loc[i, x] - day.get(i, np.nan)), 1), int(c.loc[i, x])) for x in w.columns if np.isfinite(w.loc[i, x])} if i in w.index else "", "satellite night low+.71 hidden minus observed at 03/21: ", round(100 * float(nl[k] + (.664 + .089 * min(r.z / 1000, 2)) * nh[k] - (w.loc[i, 3] if 3 in w and np.isfinite(w.loc[i, 3]) else w.loc[i].mean())), 1) if i in w.index else "")
    Path("pv").mkdir(exist_ok=True); fig, ax = plt.subplots(2, 6, figsize=(24, 13), layout="constrained")
    for k in range(6):
        for r_, (x, v, cm) in enumerate(((a0[k], (-1, 1), "RdBu_r"), (c0[k], (-5, 5), "RdBu_r"))): im = ax[r_, k].imshow(km.full(x.astype(np.float32), q)[2380:3200, 1440:2040], cmap=cm, vmin=v[0], vmax=v[1], aspect=1.18, interpolation="nearest"); ax[r_, k].set_title(f"{'a0' if r_ == 0 else 'c0'} month {k + 5}"); ax[r_, k].axis("off"); (fig.colorbar(im, ax=ax[r_, :], shrink=.5) if k == 5 else None)
    fig.savefig("pv/night_reference.png", dpi=50)


def unlit():
    """Pixels without town light: the dark reference under a weak moon is not higher than under a strong moon (relative to all land)."""
    U = np.zeros(1535865, bool); W = np.full(1535865, np.nan, np.float32); S = W.copy()
    for k in range(nt.NCH):
        X, ph = [], []
        for f in sorted(glob.glob(f"nb/**/b{k}_*.npz", recursive=True)):
            g = np.load(f); c = pd.read_csv(f.replace(f"/b{k}_", "/pass_").replace(".npz", ".csv"), dtype={"day": str}).groupby("day").phase.first(); X.append(g["R"]); ph += [float(c.get(d, np.nan)) for d in g["d"].astype(str)]
        X, ph = np.concatenate(X), np.array(ph)
        for A, m in ((S, ph <= 35), (W, ph >= 60)): x = np.sort(X[m], 0); n = (x < 255).sum(0); A[d2.CH[k]] = np.where(n >= 25, x[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), np.arange(x.shape[1])] / 200., np.nan)
    d = W - S; med = float(np.nanmedian(d)); U = np.isfinite(d) & (d - med < .05) & (S < .3); print("OUT dark reference: strong moon %.3f, weak moon %.3f; pixels without town light %.2f" % (np.nanmedian(S), np.nanmedian(W), U.mean())); return U


def valleys():
    """Are the night clouds of valleys and basins real, or clear ground cooled strongly? Same looks, thermal rule against moonlight, by topographic position; wide basins against their surroundings."""
    from scipy.ndimage import uniform_filter
    import kyushu_month as km
    q = np.load("p/px.npz"); L = load(); full = lambda v: km.full(v.astype(np.float32), q); z = np.nan_to_num(full(q["z"])); land = z > 0; w = uniform_filter(land.astype(np.float64), 21); rel = np.where(land, z - uniform_filter(z.astype(np.float64), 21) / np.maximum(w, 1e-6), np.nan)[q["i"], q["j"]]; la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); M = L["fullall"].astype(np.float64); dark = unlit(); M = np.where(dark, M, 0); cell = (np.floor(la) * 1000 + np.floor(lo)).astype(int); zz = q["z"]; ky = (la > 30) & (la < 34) & (lo > 129) & (lo < 132.2); al = L["all"].astype(np.float64); vis = al[:, 1].sum(0) - al[:, 2].sum(0); low = al[:, 0].sum(0); hill = z >= 200; mo = {k: np.where(dark, L[k].astype(np.float32), 0) for k in ("full", "fullall", "fullA", "fullB")}; fr = lambda k, i, need=40: full(np.where(mo[k][0] >= need, mo[k][i] / np.maximum(mo[k][0], 1), np.nan)); X4 = cells(fr("full", 1), fr("full", 2), z, hill); H = [cells(fr("fullA", i, 30), fr("fullB", j, 30), z, hill).r.mean() for i, j in ((1, 2), (1, 1), (2, 2))]; H2 = cells(fr("fullA", 2, 30), fr("fullB", 1, 30), z, hill).r.mean(); kc = X4.lat.between(30, 33) & X4.lon.between(129, 131); o = ["# 谷・盆地の夜の雲は本物か（同じ晩の月明かりとの比較）", "", f"満月に近い晩（位相45度以内）と、街の明かりのない画素（全体の{100 * dark.mean():.0f}%。月の弱い晩と強い晩で、晴れた時の明るさの変わり方がふつうの画素）だけ。画素あたり中央値 {np.median(mo['fullall'][0][dark]):.0f}回。確かめ4をこの画素だけでやり直すと、「同じ標高での差」の相関は平均 {X4.r.mean():.2f}（{len(X4)}区画、正 {100 * (X4.r > 0).mean():.0f}%）、九州 {X4[kc].r.mean():.2f}。日付の2組を入れ替えて比べ、回数の少なさによる雑音を補正すると {(H[0] + H2) / 2 / np.sqrt(max(H[1] * H[2], 1e-6)):.2f}（赤外と月明かり {(H[0] + H2) / 2:.2f}、赤外どうし {H[1]:.2f}、月明かりどうし {H[2]:.2f}）。", "", "谷・尾根：まわり約10 km四方の平均標高との差。同じ1度区画の中で、尾根（+100 mより高い）との差をとり、区画で平均した。標高100 m以上。", "", "|範囲|位置|画素|赤外：低い雲の割合|月明かり：明るい割合|低い雲とした時に明るい割合|暗い時に低い雲とした割合|尾根との差：赤外|尾根との差：月明かり|全期間の赤外：尾根との差|", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]; B = ((-9999, -200, "深い谷（−200 m以下）"), (-200, -100, "谷（−200〜−100 m）"), (-100, 0, "谷ぎわ（−100〜0 m）"), (0, 100, "斜面（0〜+100 m）"), (100, 9999, "尾根（+100 m以上）")); rng = np.random.default_rng(0)
    for nm_, m0 in (("九州", ky & (zz >= 100)), ("全国", zz >= 100)):
        f = {}
        for a, b, n in B:
            m = m0 & (rel >= a) & (rel < b) & (M[0] > 0); d = pd.DataFrame(dict(c=cell[m], n=M[0][m], l=M[1][m], b=M[2][m], k=M[3][m], low=low[m], vis=vis[m])).groupby("c").sum(); f[n] = d[d.n >= 5000]
        r = f[B[-1][2]]
        for a, b, n in B:
            d = f[n]; j = d.join(r, rsuffix="_r", how="inner"); sl, sb, sa = ((j[x] / j[y] - j[x + "_r"] / j[y + "_r"]) for x, y in (("l", "n"), ("b", "n"), ("low", "vis"))); c = lambda v: (lambda bs: f"{100 * v.mean():+.1f}（{100 * np.quantile(bs, .025):+.1f}〜{100 * np.quantile(bs, .975):+.1f}）")(v.to_numpy()[rng.integers(0, len(v), (5000, len(v)))].mean(1)); s = d.sum(); o.append(f"|{nm_}|{n}|{int((m0 & (rel >= a) & (rel < b)).sum())}|{s.l / s.n:.3f}|{s.b / s.n:.3f}|{s.k / s.l:.3f}|{(s.l - s.k) / (s.n - s.b):.3f}|" + ("—|—|—|" if n == B[-1][2] else f"{c(sl)}|{c(sb)}|{c(sa)}|"))  # noqa: E731
    G = (("人吉盆地", 32.21, 130.75), ("都城盆地", 31.73, 131.07), ("日田盆地", 33.32, 130.94), ("阿蘇谷", 32.955, 131.10), ("大口盆地", 32.05, 130.61), ("三次盆地", 34.80, 132.85), ("津山盆地", 35.06, 134.00), ("亀岡盆地", 35.02, 135.56), ("豊岡盆地", 35.54, 134.82), ("高山盆地", 36.14, 137.25), ("遠野盆地", 39.33, 141.53), ("富良野盆地", 43.34, 142.39), ("名寄盆地", 44.36, 142.46)); R = []
    for n, a, b in G:
        d = 111.2 * np.hypot(la - a, (lo - b) * np.cos(np.radians(a))); i, k = (d < 5) & dark & (rel < 0), (d > 10) & (d < 30) & dark; s = lambda m, x, y: 100 * M[x][m].sum() / M[y][m].sum(); (R.append((n, s(i, 1, 0), s(k, 1, 0), s(i, 2, 0), s(k, 2, 0), s(i, 3, 1), int(i.sum()), 100 * low[i].sum() / vis[i].sum(), 100 * low[k].sum() / vis[k].sum())) if M[0][i].sum() > 500 else print("OUT", n, "too few unlit pixels", int(i.sum())))  # noqa: E731
    R = pd.DataFrame(R, columns=["盆地", "赤外：盆地", "赤外：まわり", "月明かり：盆地", "月明かり：まわり", "低い雲とした時に明るい割合", "画素", "全期間：盆地", "全期間：まわり"]).round(0); o += ["", "広い盆地（中心から5 km以内の低い所）と、まわり（10〜30 km）。見えた時刻に対する割合（%）", "", "|" + "|".join(R.columns) + "|", "|---|" + "---:|" * 8, *("|" + "|".join(str(int(v)) if k else str(v) for k, v in enumerate(x)) + "|" for x in R.values.tolist())]; d1, d2_ = R["赤外：盆地"] - R["赤外：まわり"], R["月明かり：盆地"] - R["月明かり：まわり"]; o += ["", f"盆地−まわりの平均：赤外 {d1.mean():+.1f}、月明かり {d2_.mean():+.1f}ポイント（{int((d2_ > 0).sum())}/{len(R)}の盆地で月明かりも多い）"]; Path("res").mkdir(exist_ok=True); Path("res/README_valleys.md").write_text("\n".join(o) + "\n"); Path("pv").mkdir(exist_ok=True); Path("pv/README_valleys.md").write_text("\n".join(o) + "\n"); print("\n".join("OUT " + x for x in o))


MN = ("may", "jun", "jul", "aug", "sep", "oct"); SGS = (0, 1, 2, 4, 8, 16, 32)


def deviations(L, sets, i, need):
    """Share of low (i = 0) or hidden (i = 2) looks by month from the pooled years of `sets`, and its difference from the mean of the months (land pixels)."""
    t = sum(L[f"y{y}"].astype(np.float32) for y in sets); f = np.where(t[:, 1] >= need, t[:, i] / np.maximum(t[:, 1], 1), np.nan).astype(np.float32); return f, f - f.mean(0)


def months():
    """Do the months have their own patterns at night? Prediction of other years, and of the observers' monthly amounts (docs/NIGHT_PLAN.md)."""
    import kyushu_month as km, synop_score as ss
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); L = load(); full = lambda v: km.full(v.astype(np.float32), q); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); z = q["z"]; ky = (la > 30) & (la < 34) & (lo > 129) & (lo < 132.2); bx = (np.floor(la) * 1000 + np.floor(lo)).astype(int); land = lambda x: x[q["i"], q["j"]]; o = ["# 夜の月ごとの地図", "", "手順：docs/NIGHT_PLAN.md の「月ごとの夜の地図」", ""]; pick = {}; ok1 = True  # noqa: E731
    for i, nm_ in ((0, "見えた低い雲"), (2, "隠れた")):
        D = {k: deviations(L, ys, i, 40)[1] for k, ys in (("odd", (2023, 2025)), ("even", (2024, 2026)))}; T = {}; best = None; n0 = {k: np.nanmean(D[k], 1) for k in D}
        for sg in SGS:
            X, Y, W = [], [], []
            for u, v in (("odd", "even"), ("even", "odd")):
                for m in range(6): x = land(km.smooth(full(D[u][m]), sg)); X.append(x); Y.append(D[v][m]); W.append(np.full(len(x), n0[u][m]))
            X, Y, W = (np.stack(a) for a in (X, Y, W)); g = np.isfinite(X + Y); xs, ys_ = X - W, Y - W; c = float((xs[g] * ys_[g]).sum() / (xs[g] ** 2).sum()); e2 = np.where(g, (ys_ - c * xs) ** 2, np.nan); b2 = np.where(g, ys_ ** 2, np.nan); r = lambda m: (100 * np.sqrt(np.nanmean(e2[:, m])), 100 * np.sqrt(np.nanmean(b2[:, m])))  # noqa: E731
            d = pd.DataFrame(dict(b=bx, d=1e4 * np.nanmean(e2 - b2, 0), k=ky)).dropna(); T[sg] = (c, *r(np.ones(len(z), bool)), *r(ky), *r(ky & (z >= 300)), boot(d.d.to_numpy(), d.b.to_numpy(), rng, 4000), boot(d.d[d.k].to_numpy(), d.b[d.k].to_numpy(), rng, 4000))
        sg = min(T, key=lambda s: T[s][1]); pick[i] = (sg, T[sg][0]); u = T[sg]; w = u[7][2] < 0 and u[8][2] < 0; ok1 &= bool(w); o += [f"## {nm_}割合：別の年の予測", "", "|なめらかにする幅（画素）|係数|誤差：全国|九州|九州の300 m以上|", "|---|---:|---:|---:|---:|", f"|全国共通の月の差だけ|—|{u[2]:.2f}|{u[4]:.2f}|{u[6]:.2f}|", *(f"|{'**' if s == sg else ''}{s}{'**' if s == sg else ''}|{t[0]:.2f}|{t[1]:.2f}|{t[3]:.2f}|{t[5]:.2f}|" for s, t in T.items()), "", f"選んだ幅 {sg}画素（{sg * .5:.1f} km）、係数 {T[sg][0]:.2f}。二乗誤差の差（ポイント²、95%区間）：全国 {u[7][0]:+.2f}（{u[7][1]:+.2f}〜{u[7][2]:+.2f}）、九州 {u[8][0]:+.2f}（{u[8][1]:+.2f}〜{u[8][2]:+.2f}）→ {'満たす' if w else '満たさない'}", ""]
        # equal-elevation pattern of the deviations, year halves
        zf = np.nan_to_num(full(z)); hill = zf >= 200; R = []
        for m in range(6):
            for s in sorted({2, sg}): C = cells(km.smooth(full(D["odd"][m]), s), km.smooth(full(D["even"][m]), s), zf, hill); k = C.lat.between(30, 33) & C.lon.between(129, 131); R.append((m + 5, s, C.r.median(), (C.r > 0).mean(), C[k].r.median()))
        o += ["「同じ標高での差」の、月の偏りの模様の再現性（奇数年と偶数年、1度区画の相関の中央値）", "", "|月|" + "|".join(f"幅{s}画素：全国|正の区画|九州" for s in sorted({2, sg})) + "|", "|---|" + "---:|" * (3 * len({2, sg})), *(f"|{m}月|" + "|".join(f"{a:.2f}|{100 * b:.0f}%|{c_:.2f}" for mm, s, a, b, c_ in R if mm == m) + "|" for m in range(5, 11)), ""]; print("\n".join(o), flush=True)
    # observers by month
    s, P, Lm, Hm, t, X, box, one = station_months(q, L, pick, full); far = 111.2 * np.stack([np.hypot(P[:, 0] - x[0], (P[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P]) >= 40; E = monthly_fit(P, Lm, Hm, t, X, far, one); G = {"全国": one > 0, "九州": s.ky.to_numpy(), "標高400 m以上": s.z.to_numpy() >= 400, "南西諸島": s.isl.to_numpy()}; o += [f"## 気象台の目視（3時、月ごと、{len(s)}地点×6か月）", "", "|方法|" + "|".join(f"{n}（{int(m.sum())}）" for n, m in G.items()) + "|", "|---|" + "---:|" * len(G), *(f"|{n}|" + "|".join(f"{100 * abs(e - t)[m].mean():.2f}（{100 * (e - t)[m].mean():+.1f}）" for m in G.values()) + "|" for n, e in E.items())]; K = list(E); d = [boot(100 * (abs(E[K[2]] - t) - abs(E[K[j]] - t)).mean(1), box, rng) for j in (0, 1)]; F = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"; ok2 = d[0][2] < 0; o += ["", f"- 月ごとの地図 − 5〜10月の地図＋全国共通の月の差：**{F(d[0])}** → {'満たす' if ok2 else '満たさない'}", f"- 月ごとの地図 − まわりの地点の月の差の補間（衛星の月の情報なし）：{F(d[1])}", "", f"→ **{'採用' if ok1 and ok2 else '採用しない'}**"]; Path("res").mkdir(exist_ok=True); json.dump(dict(ok=bool(ok1 and ok2), pick={str(k): v for k, v in pick.items()}), open("res/verdict_months.json", "w")); Path("pv").mkdir(exist_ok=True); Path("pv/README_months.md").write_text("\n".join(o) + "\n"); print("\n".join(o))  # noqa: E731


def layers_by_month(L, pick, full):
    """Monthly shares on the full grid: May-October mean plus the smoothed deviation of the month times its coefficient (the national part of the month is kept whole)."""
    import kyushu_month as km
    out = []
    for i in (0, 2):
        f, d = deviations(L, (2023, 2024, 2025, 2026), i, 40); sg, c = pick[i]; mu = full(f.mean(0)); X = []
        for m in range(6): n = float(np.nanmean(d[m])); X.append(np.clip(mu + n + c * (km.smooth(full(d[m]), sg) - n), 0, 1))
        out.append(X)
    return out


def station_months(q, L, pick, full):
    import kyushu_month as km, synop_score as ss
    Lm, Hm = layers_by_month(L, pick, full); s = km.setup()[1].copy(); A = ss.coded("on/**/on_*.pkl"); a = A[A.h == 3].groupby(["STATION", "m"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30].pivot(index="STATION", columns="m", values="mean").reindex(columns=range(5, 11)); t = a.reindex(s.STATION).to_numpy(); P = s[["lat", "lon"]].to_numpy(); l, h = (np.stack([km.sample(x, P) for x in X], 1) for X in (Lm, Hm)); k = np.isfinite(t + l + h).all(1); s = s[k].reset_index(drop=True); P = P[k]; return s, P, l[k], h[k], t[k], np.column_stack([np.ones(len(s)), np.clip(s.z / 1000, 0, 2)]), np.array([f"{int(x)}_{int(y)}" for x, y in P]), np.ones(len(s))


def monthly_fit(P, l, h, t, X, far, one):
    """Predictions for each station and month without the stations within 40 km."""
    import kyushu_month as km
    T, lm, hm = t.mean(1), l.mean(1), h.mean(1); pi = (T - lm) / hm; ab = np.stack([np.linalg.lstsq(X[far[i]], pi[far[i]], rcond=None)[0] for i in range(len(T))]); fit = (X * ab).sum(1); full = np.linalg.lstsq(X, pi, rcond=None)[0]; g = km.field(P, pi - X @ full, one, 75, 1); sea = np.clip(lm + hm * (fit + g), 0, 1)[:, None]; an = t - t.mean(1, keepdims=True); nat = np.stack([an[far[i]].mean(0) for i in range(len(T))]); g2 = np.stack([km.field(P, (an - an.mean(0))[:, m], one, 75, 1) for m in range(6)], 1); base = l + h * (fit + g)[:, None]; r = (t - base) / h; dl = np.stack([np.median(r[far[i]], 0) for i in range(len(T))]); rm = r - np.median(r, 0); g1 = np.stack([km.field(P, rm[:, m], one, 75, 1) for m in range(6)], 1); E = base + h * (dl + g1); E = np.clip(E + sea - E.mean(1, keepdims=True), 0, 1); return {"5〜10月の夜の地図＋全国共通の月の差": np.clip(sea + nat, 0, 1), "同じ＋まわりの地点の月の差の補間（衛星の月の情報なし）": np.clip(sea + nat + g2, 0, 1), "**月ごとの夜の地図**": E, "5〜10月の夜の地図をそのまま": sea + 0 * t}


PICK = {0: (16, .49), 2: (32, .43)}                                 # run 52271985083


def by_month(q, L, tot, PI):
    """Six monthly totals (all stations used); their mean equals the May-October night total."""
    import kyushu_month as km
    from scipy.ndimage import map_coordinates as mc
    full = lambda v: km.full(v.astype(np.float32), q); Lm, Hm = layers_by_month(L, PICK, full); s, P, l, h, t, X, box, one = station_months(q, L, PICK, full); pi = np.array([np.nanmean(PI[int((sj.N - a) / sj.D), int((b - sj.W) / sj.D)]) for a, b in P]); r = (t - l - h * pi[:, None]) / h; dl = np.median(r, 0); la, lo = np.arange(46, 23.9, -.05), np.arange(122, 147.1, .05); N = np.stack(np.meshgrid(la, lo, indexing="ij"), -1).reshape(-1, 2); I, J = np.meshgrid((np.arange(sj.NR) + .5) * sj.D / .05, (np.arange(sj.NC) + .5) * sj.D / .05, indexing="ij"); up = lambda v: mc(v.reshape(len(la), len(lo)).astype(np.float32), [I, J], order=1).astype(np.float32)  # noqa: E731
    Y = [Lm[m] + Hm[m] * (PI + dl[m] + up(km.field(P, (r - dl)[:, m], one, 75, 1, N, 0))) for m in range(6)]; d = tot - np.mean(Y, 0); Y = [np.clip(y + d, 0, 1).astype(np.float32) for y in Y]; v = np.isfinite(tot); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K = np.zeros(v.shape, bool); K[np.ix_((lat > 30) & (lat < 34), (lon > 129) & (lon < 132.2))] = True
    print("OUT months: shift to match the season mean %.2f sd %.2f points; largest gap of the mean %.3f; at the stations of the fit mean abs error %.2f" % (100 * np.nanmean(d), 100 * np.nanstd(d), 100 * np.nanmax(abs(np.mean(Y, 0) - tot)[v]), 100 * abs(np.stack([km.sample(y, P) for y in Y], 1) - t).mean()), "Japan", [round(float(100 * np.nanmean(y)), 1) for y in Y], "Kyushu", [round(float(100 * np.nanmean(y[K])), 1) for y in Y]); return Y


def table(q, L, F, C, tot, o):
    """Validation table of the night layers (aggregates), and summits and basins against the observers' own daytime amounts."""
    import kyushu_month as km, synop_score as ss, rasterio as rio
    s = km.setup()[1].copy(); km_ = km.setup(); f_, g = km_[3], km_[6]; s["S"] = np.clip(s.warm + s.warm_high * (f_ + g), 0, 1); A = ss.coded("on/**/on_*.pkl"); a = A.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30]; w = a[a.h == 3].pivot(index="STATION", columns="m", values="mean").reindex(columns=range(5, 11)); P = s[["lat", "lon"]].to_numpy(); s["nl"], s["nh"] = km.sample(F["low"], P), km.sample(F["hid"], P); s["T3"] = w.mean(1).where(w.notna().all(1)).reindex(s.STATION).to_numpy(); u = s[s.T3.notna() & s.nl.notna()].reset_index(drop=True); P = u[["lat", "lon"]].to_numpy(); far = 111.2 * np.stack([np.hypot(P[:, 0] - x[0], (P[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P]) >= 40; X = np.column_stack([np.ones(len(u)), np.clip(u.z / 1000, 0, 2)]); one = np.ones(len(u)); T = u.T3.to_numpy(); pi = ((T - u.nl) / u.nh).to_numpy(); fit = np.array([X[i] @ np.linalg.lstsq(X[far[i]], pi[far[i]], rcond=None)[0] for i in range(len(u))]); N1 = np.clip(u.nl + u.nh * (fit + km.field(P, pi - X @ np.linalg.lstsq(X, pi, rcond=None)[0], one, 75, 1)), 0, 1).to_numpy(); B0 = np.clip(u.S + np.array([(T - u.S.to_numpy())[far[i]].mean() for i in range(len(u))]), 0, 1).to_numpy()
    full = lambda v: km.full(v.astype(np.float32), q); s2, P2, l, h, t, X2, box, o2 = station_months(q, L, PICK, full); far2 = 111.2 * np.stack([np.hypot(P2[:, 0] - x[0], (P2[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P2]) >= 40; E = list(monthly_fit(P2, l, h, t, X2, far2, o2).values()); G = (("Kyushu (30-34N)", "ky"), ("Nansei Islands (south of 30N)", "isl"), ("all stations at 400 m or higher", "hi"), ("all stations", "all")); R = []  # noqa: E731
    for n, k in G: m, m2 = (np.ones(len(x), bool) if k == "all" else (x.z.to_numpy() >= 400) if k == "hi" else x[k].to_numpy() for x in (u, s2)); R.append(dict(reference="weather observers at 03:00 JST 1973-2019, stations within 40 km left out", stations=n, n=int(m.sum()), night_total_mean_absolute_error_points=round(100 * abs(N1 - T)[m].mean(), 2), night_total_bias_points=round(100 * (N1 - T)[m].mean(), 2), day_total_plus_mean_shift_mean_absolute_error_points=round(100 * abs(B0 - T)[m].mean(), 2), night_by_month_mean_absolute_error_points=round(100 * abs(E[2] - t)[m2].mean(), 2), night_total_plus_mean_monthly_shift_mean_absolute_error_points=round(100 * abs(E[0] - t)[m2].mean(), 2)))
    pd.DataFrame(R).to_csv(o / "validation_night.csv", index=False); print("OUT " + pd.DataFrame(R).T.to_string().replace("\n", "\nOUT "))
    with rio.open("z17/kiri_slope_cloud_500m_total_estimate.tif") as r: day = np.where((x := r.read(1)) == 65535, np.nan, x * 1e-4)
    y = s.set_index("STATION"); b = A.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); b = b[b["size"] >= 20]
    for n, h_, lo_, hi_, need in (("summits, 21 h", 21, None, None, 5), ("basins at 400 m or higher, 03 h", 3, 400, 700, 6)):
        c = b[b.h == h_].groupby("STATION").agg(k=("m", "size"), v=("mean", "mean")); c = c[c.k >= need]; c = c.join(y[["T", "lat", "lon", "z"]], how="inner"); c = c[c.z.between(lo_, hi_)] if lo_ else c[(c.z >= 1300) | ((c.z.between(675, 685)) & c.lat.between(32.6, 32.8))]; Q = c[["lat", "lon"]].to_numpy(); print("OUT", n, "stations", len(c), "night minus day in points: observers", (100 * (c.v - c["T"])).round(1).tolist(), "mean %.1f" % (100 * (c.v - c["T"]).mean()), "| map", (100 * (km.sample(tot, Q) - km.sample(day, Q))).round(1).tolist(), "mean %.1f" % (100 * np.mean(km.sample(tot, Q) - km.sample(day, Q))))
