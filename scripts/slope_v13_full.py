"""V1.3 over the full record against V1.2 (docs/SLOPE_V13_PLAN.md): Landsat decides, with repeatability as a guard; Sentinel-2 was used to choose the offset and is only described."""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v12_full as v12, slope_v13 as v13, hima500 as hm


def main():
    import fine100 as ff, fine_japan as fj
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; V = ("V1.2", "V1.3"); HH = ("0800", "1030", "1200", "1500"); keys = ("t1030_son", "halfA", "halfB", "warm", *("warm_" + h for h in HH)); L = {k: v12.layers(d, q, keys) for k, d in zip(V, ("st2", "st3"))}; S, C = np.zeros_like(z), np.zeros_like(z)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; C += g["c"]
    S = np.where((C > 0) & (z > 0), S / np.maximum(C, 1), np.nan); cc = lambda x, y: float(np.corrcoef(x, y)[0, 1]); rows = []  # noqa: E731
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.isfinite(S[s]) & np.logical_and.reduce([np.isfinite(L[k][v][s]) for k in V for v in keys])
            if m.sum() < 400: continue
            r = lambda x: hm.resid(x[s], z[s], m)[0]; rs = r(S); k0 = np.isfinite(rs); d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(m.sum()))  # noqa: E731
            for k in V: x, u, w = (r(L[k][v])[k0] for v in ("t1030_son", "halfA", "halfB")); d[f"s2_{k}"] = cc(x, rs[k0]); d[f"t1_{k}"] = cc(u, w)
            for h in HH: d["r" + h] = cc(r(L["V1.3"]["warm_" + h])[k0], r(L["V1.2"]["warm_" + h])[k0]); d.update({f"m{h}_{k}": float(L[k]["warm_" + h][s][m].mean()) for k in V})
            rows.append(d)
    D = pd.DataFrame(rows); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy()
    def bt(x, g): u = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(g))).dropna().groupby("g").x.agg(["sum", "count"]); ix = rng.integers(0, len(u), (10000, len(u))); b = u["sum"].to_numpy()[ix].sum(1) / u["count"].to_numpy()[ix].sum(1); return float(np.nanmean(x)), *map(float, np.quantile(b, [.025, .975])), int((np.asarray(x) > 0).sum()), int(np.isfinite(x).sum())
    F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; R = []  # noqa: E731
    for key, (_, w, so, e, n) in ff.RG.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); ls = g["ls"]; Hh, W = ls.shape; m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(ls) & (g["t_z"] >= 200); ag = lambda x: x.reshape(Hh // 5, 5, W // 5, 5).sum((1, 3)); n_ = ag(m.astype(float)); y = np.where(n_ >= 13, ag(np.where(m, ls, 0)) / np.maximum(n_, 1), np.nan); i, j = int(round((sj.N - n) / sj.D)), int(round((w - sj.W) / sj.D)); s = np.s_[i:i + Hh // 5, j:j + W // 5]; zz = z[s]  # noqa: E731
        P = {k: L[k]["warm_1030"][s] for k in V}; m = (zz >= 200) & np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in P.values()])
        if m.sum() < 150: continue
        yr, pr = hm.resid(y, zz, m)[0], {k: hm.resid(v, zz, m)[0] for k, v in P.items()}
        def hp(v, k): b = uniform_filter(m.astype(float), k); return np.where(m & (b > .5), v - uniform_filter(np.where(m, np.nan_to_num(v), 0), k) / np.maximum(b, 1e-8), np.nan)
        for me, k in (("標高を除いた差", 0), ("約2.5 km", 5), ("約5 km", 10)):
            yy = hp(yr, k) if k else yr; pp = {a: hp(v, k) if k else v for a, v in pr.items()}; mm = m & np.isfinite(yy) & np.logical_and.reduce([np.isfinite(v) for v in pp.values()])
            if mm.sum() >= 100: R.append(dict(region=key, new=key in fj.NEW, g=f"{int(so) // 2}_{int(w) // 2}", metric=me, n=int(mm.sum()), **{a: cc(v[mm], yy[mm]) for a, v in pp.items()}))
    E = pd.DataFrame(R); res = {me: bt((g["V1.3"] - g["V1.2"]).to_numpy(), g.g) for me, g in E.groupby("metric", sort=False)}; a, b = res["約5 km"], res["約2.5 km"]; t1, s2 = (bt((D[f"{k}_V1.3"] - D[f"{k}_V1.2"]).to_numpy(), gr) for k in ("t1", "s2")); J = {"Landsat 約5 km": a[0] > 0 and a[1] >= -.005, "Landsat 約2.5 km": b[0] >= 0, "再現性（低下0.02以内）": t1[0] >= -.02}; ok = all(J.values())
    gz = {(k, v): v13.grid_ratio(L[k][v][q["i"], q["j"]], G, q, q["z"] >= 200) for k in V for v in ("warm", *("warm_" + h for h in HH))}
    md = ["# V1.3：全期間・全時刻の結果", "", "手順：docs/SLOPE_V13_PLAN.md", "", "## 検証（Landsat、17山域、10:30）", "", "|指標|V1.2|V1.3|差（95%区間）、上の山域|", "|---|---:|---:|---|"] + [f"|{me}|{g['V1.2'].mean():.4f}|{g['V1.3'].mean():.4f}|{F(res[me])}|" for me, g in E.groupby("metric", sort=False)] + ["", f"## 再現性と開発用データ（{len(D)}区画）", "", "||V1.2|V1.3|差|", "|---|---:|---:|---|"] + [f"|{n}|{D[k + '_V1.2'].mean():.4f}|{D[k + '_V1.3'].mean():.4f}|{F(x)}|" for n, k, x in (("日付を分けた相関", "t1", t1), ("Sentinel-2（開発用）", "s2", s2))]
    md += ["", "## 判定", ""] + [f"- {k}：{'満たす' if v else '満たさない'}" for k, v in J.items()] + ["", f"→ **{'500 m版をV1.3として採用' if ok else '不採用。V1.2を続ける'}**", "", "## 時刻ごと（検証なし）", "", "|時刻|V1.2の頻度|V1.3の頻度|V1.2との相関|格子模様の比 V1.2（南北, 東西）|V1.3|", "|---|---:|---:|---:|---|---|"] + [f"|{h[:2]}:{h[2:]}|{100 * D[f'm{h}_V1.2'].mean():.1f}%|{100 * D[f'm{h}_V1.3'].mean():.1f}%|{D['r' + h].mean():.3f}|" + "|".join("{:.3f}、{:.3f}".format(*gz[(k, 'warm_' + h)]) for k in V) + "|" for h in HH] + ["|全時刻||||" + "|".join("{:.3f}、{:.3f}".format(*gz[(k, 'warm')]) for k in V) + "|"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/cells.csv", index=False); E.round(4).to_csv("res/landsat.csv", index=False); json.dump(dict(adopt=bool(ok)), open("res/adopt.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": main()
