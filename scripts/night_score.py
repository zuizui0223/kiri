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
