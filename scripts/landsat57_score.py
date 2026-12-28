"""100 m model with and without Landsat 5/7, on 16 areas never used for training (docs/LANDSAT57_PLAN.md)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import fine100 as f, fine_japan as fj, holdout12 as h, modis250 as md, modis250_score as ms, landsat57 as l5
LF = l5.LF


def feats(g, s, p, M, C, m):
    d = ms.feats(g, s, p, M, m); b = f.box(C, m); d["lc"], d["lc3"], d["lc7"] = C - b, f.box(C, m, (3, 3)) - b, f.box(C, m, (7, 7)) - b; return d


def load(key):
    q, g, p, M, _, _, _ = ms.load(key); return q, g, p, M, dict(np.load(glob.glob(f"l/**/l_{key}.npz", recursive=True)[0]))


def rows(rng):
    """Training rows from the 13 areas: features and the Landsat 8/9 deviation from the 2.5 km mean."""
    X = []
    for key in md.A13:
        q, g, p, M, O = load(key); C = l5.mix(O); m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + p + g["s2c"] + M + C) & (g["g_z"] > 100); d = feats(g, g["s2c"], p, M, C, m); d["ls"] = q["ls"] - f.box(q["ls"], m); i, j = np.nonzero(m & np.isfinite(d["ls"] + d["hm"])); k = rng.permutation(len(i))[:90_000]; X.append(pd.DataFrame({a: b[i[k], j[k]] for a, b in d.items()})); print("OUT train", key, len(k), flush=True)
    return pd.concat(X, ignore_index=True)


def cols(X): return [c for c in X if c.startswith("g_")] + ["gz", "hm", "sc", "sc3", "sc7"] + ms.MF  # noqa: E302


def score():
    from sklearn.ensemble import HistGradientBoostingRegressor as GB
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    f.RG.update(md.AR); rng = np.random.default_rng(0); X = rows(rng); S = cols(X); fit = lambda c: GB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0).fit(X[c].to_numpy(np.float32), X.ls); mo = {"いま": (S, fit(S)), "新": (S + LF, fit(S + LF))}; cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]); sb = lambda r: 2 * r / (1 + r); R, N = [], []; print("OUT trained on", len(X), "rows", flush=True)  # noqa: E731
    for key in md.A16:
        q, g, p, M, O = load(key); C = l5.mix(O); m0 = (q["tree"] >= .8) & np.isfinite(p + g["s2c"] + M + C) & (g["g_z"] > 100); d = feats(g, g["s2c"], p, M, C, m0); ok = m0 & np.isfinite(d["hm"]); Y = {}
        for v, (c, b) in mo.items(): y = np.full(p.shape, np.nan, np.float32); y[ok] = f.box(p, m0)[ok] + b.predict(np.stack([d[x][ok] for x in c], 1).astype(np.float32)); Y[v] = y
        Ca, Cb = l5.mix(O, "_a"), l5.mix(O, "_b"); Y.update({"標高": g["g_z"].astype(np.float32), "MODISだけ": M, "5・7号だけ": C, "5号だけ": O["l5"], "7号だけ": O["l7"]}); m = ok & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + q["ls_a"] + q["ls_b"] + Ca + Cb + O["l8q"] + O["l8q_a"] + O["l8q_b"] + sum(Y.values())); r = dict(region=key, name=md.A16[key][0], d5=float(np.median(O["l5n"][m])), d7=float(np.median(O["l7n"][m])), f8=float(q["ls"][m].mean()), f5=float(O["l5"][m].mean()), f7=float(O["l7"][m].mean()), q8=float(O["l8q"][m].mean()), q5=float(O["l5q"][m].mean()), q7=float(O["l7q"][m].mean()))
        for t, dv in (("a", lambda x: x - f.box(x, m)), ("b", lambda x: x - f.cell(x, m))):
            L, A, B, u, w, Q, Qa, Qb, K = (dv(x) for x in (q["ls"], q["ls_a"], q["ls_b"], Ca, Cb, O["l8q"], O["l8q_a"], O["l8q_b"], q["ls_clr"])); V = {v: dv(x) for v, x in Y.items()}; o = m & np.isfinite(L + A + B + u + w + Q + Qa + Qb + K + sum(V.values())); D = np.stack([np.ones(int(o.sum())), K[o]], 1); rs = lambda x: x - D @ np.linalg.lstsq(D, x, rcond=None)[0]  # noqa: E731
            r.update({f"{t}_{v}": cc(x[o], L[o]) for v, x in V.items()}); r.update({f"{t}q_{v}": cc(x[o], Q[o]) for v, x in V.items()}); r.update({f"{t}c_{v}": cc(rs(V[v][o]), rs(L[o])) for v in mo}); r[f"{t}_rel"], r[f"{t}q_rel"], r[f"{t}_crel"] = sb(cc(A[o], B[o])), sb(cc(Qa[o], Qb[o])), sb(cc(u[o], w[o])); r["n"] = int(o.sum())
        R.append(r); print("OUT test", key, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    for key in md.OLD29:                                                                               # other land, description only
        q, g, p, M, O = load(key); C, Cq = l5.mix(O), l5.mix(O, k="q"); H, W, tr = f.grid(key); z = np.full((H, W), np.nan, np.float32)
        with rio.open("z15/kiri_slope_cloud_100m.tif") as s: reproject(rio.band(s, 1), z, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.nearest)
        Y = {"標高": g["g_z"].astype(np.float32), "V1.5の100 m版": z, "500 m版": p, "MODIS": M, "5・7号（kiriの規則）": C, "5・7号（CFMask）": Cq}
        for nm, m in (("森林以外", (q["tree"] < .3) & (g["g_z"] >= 200)), ("森林以外1500m以上", (q["tree"] < .3) & (g["g_z"] >= 1500)), ("森林", (q["tree"] >= .8) & (g["g_z"] >= 200))):
            a = m & np.isfinite(O["l8q"] + O["l8q_a"] + O["l8q_b"] + p + z); r = dict(region=key, land=nm, n=int(a.sum()), share_modis=float(np.isfinite(M[a]).mean()) if a.any() else np.nan, share_rule=float(np.isfinite(C[a]).mean()) if a.any() else np.nan, clr=float(np.nanmedian(O["l5_clr"][a])) if a.any() else np.nan); a &= np.isfinite(Cq + M + C); dv = lambda x: x - f.box(x, a); T = [dv(x) for x in (O["l8q"], O["l8q_a"], O["l8q_b"])]; V = {k: dv(x) for k, x in Y.items()}; o = a & np.isfinite(sum(T) + sum(V.values())); r["used"] = int(o.sum())  # noqa: E731
            if r["used"] >= 1500: r.update({k: cc(x[o], T[0][o]) for k, x in V.items()}); r["rel"] = sb(cc(T[1][o], T[2][o]))
            N.append(r)
    R, N = pd.DataFrame(R), pd.DataFrame(N); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; D = {t: h.boot(R[f"{t}_新"] - R[f"{t}_いま"], rng) for t in ("a", "b", "ac", "bc", "aq", "bq")}; g1 = all(D[t][1] > 0 and D[t][3] >= 12 for t in "ab"); g2, g3 = D["ac"][1] > 0 and D["bc"][1] > 0, D["aq"][1] > 0; W = ("標高", "MODISだけ", "5号だけ", "7号だけ", "5・7号だけ", "いま", "新"); o = ["# Landsat 5・7号を足した100 m版：試験（学習に使っていない16山域、森林）", "", "手順：docs/LANDSAT57_PLAN.md", ""]  # noqa: E731
    for t, n in (("a", "周囲約2.5 kmとの差"), ("b", "500 m画素の中の差")): o += [f"## {n}（Landsat 8・9号との相関）", "", "|山域|画素|" + "|".join(W[:5]) + "|V1.5のモデル|新しいモデル|8・9号の信頼性|5・7号の信頼性|", "|---|" + "---:|" * 10] + [f"|{r['name']}|{r.n:,}|" + "|".join(f"{r[f'{t}_{v}']:.3f}" for v in W) + f"|{r[t + '_rel']:.2f}|{r[t + '_crel']:.2f}|" for _, r in R.iterrows()] + ["|**平均**||" + "|".join(f"{R[f'{t}_{v}'].mean():.3f}" for v in W) + f"|{R[t + '_rel'].mean():.2f}|{R[t + '_crel'].mean():.2f}|", "", f"- 新−いま：{F(D[t])}。雑音補正 {(R[f'{t}_いま'] / np.sqrt(R[f'{t}_rel'])).mean():.2f} → {(R[f'{t}_新'] / np.sqrt(R[f'{t}_rel'])).mean():.2f}", f"- 地面の明るさの影響を引いた後：{F(D[t + 'c'])}", f"- 正解をCFMaskに替えると：{F(D[t + 'q'])}（いま {R[f'{t}q_いま'].mean():.3f}、新 {R[f'{t}q_新'].mean():.3f}、CFMaskの信頼性 {R[f'{t}q_rel'].mean():.2f}）", ""]
    o += [f"観測日数（中央値）：5号 {R.d5.median():.0f}、7号 {R.d7.median():.0f}。平均の頻度：8・9号 {R.f8.mean():.3f}、5号 {R.f5.mean():.3f}、7号 {R.f7.mean():.3f}（CFMask：{R.q8.mean():.3f}、{R.q5.mean():.3f}、{R.q7.mean():.3f}）", "", "## 判定", "", f"1. 両方の細かさで良くなり、12山域以上：{'満たす' if g1 else '満たさない'}", f"2. 見かけの一致ではない：(a) 地面の明るさ {'満たす' if g2 else '満たさない'}、(b) CFMask {'満たす' if g3 else '満たさない'}", "", f"→ **{'日本全域に進む' if g1 and g2 and g3 else 'ここで止める'}**", "", "## 森林以外の土地（記述。CFMaskとの相関、周囲約2.5 kmの同じ土地との差、29山域のうち1,500画素以上ある所の平均）", ""]
    K = ["標高", "500 m版", "V1.5の100 m版", "MODIS", "5・7号（kiriの規則）", "5・7号（CFMask）", "rel"]; o += ["|土地|山域|" + "|".join(K[:-1]) + "|正解の信頼性|MODISの値がある割合|kiriの規則の値がある割合|晴天の赤の明るさ|", "|---|---:|" + "---:|" * 10] + [f"|{a}|{int((x.used >= 1500).sum())}|" + "|".join(f"{x.loc[x.used >= 1500, k].mean():.3f}" for k in K) + f"|{np.average(x.share_modis.fillna(0), weights=x.n + 1e-9):.2f}|{np.average(x.share_rule.fillna(0), weights=x.n + 1e-9):.2f}|{x.clr.median():.3f}|" for a, x in N.groupby("land", sort=False)]
    Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/areas.csv", index=False); N.round(4).to_csv("res/other_land.csv", index=False); json.dump(dict(go=bool(g1 and g2 and g3)), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
