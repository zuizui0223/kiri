"""V1.3 plus a share of the same-time GK2A minus Himawari difference (docs/TWO_SAT_PLAN.md)."""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v12_full as v12, slope_v13 as v13, hima500 as hm
W = (0, .25, .5, .75, 1)


def counts(q):
    F = [np.load(f) for f in sorted(glob.glob("ct/**/ct_*.npz", recursive=True))]; S = {k: sum(f[k].astype(np.float32) for f in F) for k in ("N", "K_V1.3", "K_kiri", "K_fix")}; n = np.where(S["N"] >= 30, S["N"], np.nan)
    def full(x): o = np.full((sj.NR, sj.NC), np.nan, np.float32); o[q["i"], q["j"]] = x; return o
    return {(v, h): full(S["K_" + v][k] / n[k]) for v in ("V1.3", "kiri", "fix") for k, h in enumerate(("0800", "1030"))}


def cc(x, y): return float(np.corrcoef(x, y)[0, 1])


def boot(rng):
    def bt(x, g): u = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(g))).dropna().groupby("g").x.agg(["sum", "count"]); ix = rng.integers(0, len(u), (10000, len(u))); b = u["sum"].to_numpy()[ix].sum(1) / u["count"].to_numpy()[ix].sum(1); return float(np.nanmean(x)), *map(float, np.quantile(b, [.025, .975])), int((np.asarray(x) > 0).sum()), int(np.isfinite(x).sum())
    return bt


def landsat(P, z):
    """Correlation with Landsat in the 17 forest areas for every map in P, on common pixels."""
    import fine100 as ff, fine_japan as fj
    from scipy.ndimage import uniform_filter
    assert fj.NEW; R = []
    for key, (_, w, so, e, n) in ff.RG.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); ls = g["ls"]; Hh, Ww = ls.shape; m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(ls) & (g["t_z"] >= 200); ag = lambda x: x.reshape(Hh // 5, 5, Ww // 5, 5).sum((1, 3)); n_ = ag(m.astype(float)); y = np.where(n_ >= 13, ag(np.where(m, ls, 0)) / np.maximum(n_, 1), np.nan); i, j = int(round((sj.N - n) / sj.D)), int(round((w - sj.W) / sj.D)); s = np.s_[i:i + Hh // 5, j:j + Ww // 5]; zz = z[s]  # noqa: E731
        p = {k: v[s] for k, v in P.items()}; m = (zz >= 200) & np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in p.values()])
        if m.sum() < 150: continue
        yr, pr = hm.resid(y, zz, m)[0], {k: hm.resid(v, zz, m)[0] for k, v in p.items()}
        def hp(v, k): b = uniform_filter(m.astype(float), k); return np.where(m & (b > .5), v - uniform_filter(np.where(m, np.nan_to_num(v), 0), k) / np.maximum(b, 1e-8), np.nan)
        for me, k in (("標高を除いた差", 0), ("約2.5 km", 5), ("約5 km", 10)):
            yy = hp(yr, k) if k else yr; pp = {a: hp(v, k) if k else v for a, v in pr.items()}; mm = m & np.isfinite(yy) & np.logical_and.reduce([np.isfinite(v) for v in pp.values()])
            if mm.sum() >= 100: R.append(dict(region=key, new=key in fj.NEW, g=f"{int(so) // 2}_{int(w) // 2}", metric=me, n=int(mm.sum()), **{a: cc(v[mm], yy[mm]) for a, v in pp.items()}))
    return pd.DataFrame(R)


def main():
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0); bt = boot(rng); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; L = v12.layers("st3", q, ("t1030_son", "warm_0800", "warm_1030")); C = counts(q); D = {h: C[("kiri", h)] - C[("V1.3", h)] for h in ("0800", "1030")}; S, N = np.zeros_like(z), np.zeros_like(z)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; N += g["c"]
    S = np.where((N > 0) & (z > 0), S / np.maximum(N, 1), np.nan); rows = []; A = {w: L["t1030_son"] + w * D["1030"] for w in W}
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.isfinite(S[s]) & np.isfinite(A[1][s])
            if m.sum() < 400: continue
            rs = hm.resid(S[s], z[s], m)[0]; r = {w: hm.resid(A[w][s], z[s], m)[0] for w in W}; k = np.isfinite(rs) & np.isfinite(r[1]); b = uniform_filter(k.astype(float), 10); hp = lambda x: (x - uniform_filter(np.where(k, np.nan_to_num(x), 0), 10) / np.maximum(b, 1e-6))[k & (b > .5)]; rows.append(dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(k.sum()), sd=float(np.std(D["1030"][s][k])), **{f"a{w}": cc(r[w][k], rs[k]) for w in W}, **{f"f{w}": cc(hp(r[w]), hp(rs)) for w in W}))  # noqa: E731
    T = pd.DataFrame(rows); gr = (T.lat // 2 * 1000 + T.lon // 2).to_numpy(); best = max(W, key=lambda w: T[f"a{w}"].mean()); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"  # noqa: E731
    md = ["# 2つの衛星で雲の位置をそろえる：10:30での選択と判定", "", "手順：docs/TWO_SAT_PLAN.md", "", f"## wの選択（Sentinel-2、開発用、{len(T)}区画）", "", "|w|同じ標高での差の相関|約5 kmより細かい部分|", "|---:|---:|---:|"] + [f"|{w}|{T[f'a{w}'].mean():.4f}|{T[f'f{w}'].mean():.4f}|" for w in W] + ["", f"選んだw：**{best}**。V1.3との差 {F(bt((T[f'a{best}'] - T['a0']).to_numpy(), gr))}（開発用なので検証には数えない）。2機の差Dの標準偏差（区画平均）{100 * T.sd.mean():.1f}ポイント", ""]
    u = best or .5; P = {"V1.3": L["warm_1030"], "2機": L["warm_1030"] + u * D["1030"], "同時刻V1.3": C[("V1.3", "1030")], "同時刻GK2A": C[("kiri", "1030")], "同時刻GK2A（一定の高さ）": C[("fix", "1030")], "同時刻の平均": (C[("V1.3", "1030")] + C[("kiri", "1030")]) / 2}; E = landsat(P, z); res = {me: bt((g["2機"] - g["V1.3"]).to_numpy(), g.g) for me, g in E.groupby("metric", sort=False)}; gz = {(k, h): v13.grid_ratio((L["warm_" + h] + (u * D[h] if k == "2機" else 0 * D[h]))[q["i"], q["j"]], G, q, q["z"] >= 200) for k in ("V1.3", "2機") for h in ("0800", "1030")}; off = lambda k, h: float(np.mean([abs(v - 1) for v in gz[(k, h)]])); a, b = res["約5 km"], res["約2.5 km"]  # noqa: E731
    J = {"wの選択が0でない": best > 0, "Landsat 約5 km": a[0] > 0 and a[1] >= -.005, "Landsat 約2.5 km": b[0] >= 0, "縞（8:00と10:30）": all(off("2機", h) <= off("V1.3", h) + 1e-9 for h in ("0800", "1030"))}; ok = all(J.values())
    md += [f"## Landsat（検証用、{E.region.nunique()}山域、10:30、w＝{u}）", "", "|指標|V1.3|2機|差（95%区間）、上の山域|", "|---|---:|---:|---|"] + [f"|{me}|{g['V1.3'].mean():.4f}|{g['2機'].mean():.4f}|{F(res[me])}|" for me, g in E.groupby("metric", sort=False)] + ["", "### 同じ時刻だけを使った時（記述）", "", "|指標|V1.3|GK2A|GK2A（一定の高さ）|2機の平均|", "|---|---:|---:|---:|---:|"] + [f"|{me}|" + "|".join(f"{g[k].mean():.4f}" for k in ("同時刻V1.3", "同時刻GK2A", "同時刻GK2A（一定の高さ）", "同時刻の平均")) + "|" for me, g in E.groupby("metric", sort=False)] + ["", "## 縞（2 km格子の境目の段差の比。1なら縞なし。南北, 東西）", "", "|時刻|V1.3|2機|", "|---|---|---|"] + [f"|{h[:2]}:{h[2:]}|" + "|".join("{:.3f}、{:.3f}".format(*gz[(k, h)]) for k in ("V1.3", "2機")) + "|" for h in ("0800", "1030")] + ["", "## 判定", ""] + [f"- {k}：{'満たす' if v else '満たさない'}" for k, v in J.items()] + ["", f"→ **{'全時刻の計算に進む' if ok else 'ここで止める。V1.3を続ける'}**"]
    Path("res").mkdir(exist_ok=True); T.round(4).to_csv("res/cells.csv", index=False); E.round(4).to_csv("res/landsat.csv", index=False); json.dump(dict(w=u, ok=bool(ok)), open("res/choice.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": main()
