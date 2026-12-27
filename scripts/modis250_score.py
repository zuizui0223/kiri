"""100 m model with and without MODIS 250 m cloud frequency, on 16 areas never used for training (docs/MODIS250_PLAN.md)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import fine100 as f, fine_japan as fj, holdout12 as h, modis250 as md
MF = ["mc", "mc3", "mc7"]


def feats(g, s, p, M, m):
    d = fj.feats(g, s, p, m); b = f.box(M, m); d["mc"], d["mc3"], d["mc7"] = M - b, f.box(M, m, (3, 3)) - b, f.box(M, m, (7, 7)) - b; return d


def load(key):
    q, g = (dict(np.load(glob.glob(f"{a}/**/{a}_{key}.npz", recursive=True)[0])) for a in "fg"); (M, Ma, Mb), raw = md.freq(key); return q, g, fj.hima(key, "warm_1030"), M, Ma, Mb, raw


def jpeg(k, key):
    """Mean step across the 8-pixel JPEG block edges divided by the mean step elsewhere (columns, rows)."""
    c, r, _, _ = md.win(key); o = []
    for ax, c0 in ((1, c), (0, r)): s = np.abs(np.diff(k, axis=ax)); e = (np.arange(s.shape[ax]) + c0 + 1) % 8 == 0; o.append(np.nanmean(np.compress(e, s, ax)) / np.nanmean(np.compress(~e, s, ax)))
    return o


def score():
    from sklearn.ensemble import HistGradientBoostingRegressor as GB
    f.RG.update(md.AR); rng = np.random.default_rng(0); X = []
    for key in md.A13:
        q, g, p, M, _, _, raw = load(key); m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + p + g["s2c"] + M) & (g["g_z"] > 100); d = feats(g, g["s2c"], p, M, m); d["ls"] = q["ls"] - f.box(q["ls"], m); i, j = np.nonzero(m & np.isfinite(d["ls"] + d["hm"])); k = rng.permutation(len(i))[:90_000]; X.append(pd.DataFrame({a: b[i[k], j[k]] for a, b in d.items()})); print("OUT train", key, len(k), "MODIS days %.0f" % np.median(raw[1]), "frequency %.3f" % np.nanmean(M), flush=True)
    X = pd.concat(X, ignore_index=True); S = [c for c in X if c.startswith("g_")] + ["gz", "hm", "sc", "sc3", "sc7"]; new = lambda: GB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0); mo = {"なし": (S, new().fit(X[S].to_numpy(np.float32), X.ls)), "MODIS": (S + MF, new().fit(X[S + MF].to_numpy(np.float32), X.ls))}; R = []; print("OUT trained on", len(X), "rows")  # noqa: E731
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]); sb = lambda r: 2 * r / (1 + r)  # noqa: E731
    for key in md.A16:
        q, g, p, M, Ma, Mb, raw = load(key); m0 = (q["tree"] >= .8) & np.isfinite(p + g["s2c"] + M) & (g["g_z"] > 100); d = feats(g, g["s2c"], p, M, m0); ok = m0 & np.isfinite(d["hm"]); Y = {}
        for v, (c, b) in mo.items(): y = np.full(p.shape, np.nan, np.float32); y[ok] = f.box(p, m0)[ok] + b.predict(np.stack([d[x][ok] for x in c], 1).astype(np.float32)); Y[v] = y
        Y.update({"MODISだけ": M, "500 m版": p, "標高": g["g_z"].astype(np.float32), "S2だけ": g["s2c"]}); m = ok & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + q["ls_a"] + q["ls_b"] + Ma + Mb); r = dict(region=key, name=md.A16[key][0], days=float(np.median(raw[1])), jx=jpeg(raw[0], key)[0], jy=jpeg(raw[0], key)[1])
        for t, dv in (("a", lambda x: x - f.box(x, m)), ("b", lambda x: x - f.cell(x, m))):
            L, A, B, u, w = (dv(x) for x in (q["ls"], q["ls_a"], q["ls_b"], Ma, Mb)); V = {v: dv(x) for v, x in Y.items()}; o = m & np.isfinite(L + A + B + u + w + sum(V.values())); r.update({f"{t}_{v}": cc(x[o], L[o]) for v, x in V.items()}); r[f"{t}_rel"] = sb(cc(A[o], B[o])); r[f"{t}_mrel"] = sb(cc(u[o], w[o])); r["n"] = int(o.sum())
        R.append(r); print("OUT test", key, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    R = pd.DataFrame(R); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; D = {t: h.boot(R[f"{t}_MODIS"] - R[f"{t}_なし"], rng) for t in "ab"}; g = [D["a"][1] > 0, D["b"][1] > 0, min(D["a"][3], D["b"][3]) >= 12]; W = ("標高", "500 m版", "S2だけ", "MODISだけ", "なし", "MODIS"); nc = {t: (R[f"{t}_MODIS"] / np.sqrt(R[f"{t}_rel"].clip(lower=1e-3))).mean() for t in "ab"}  # noqa: E731
    o = ["# MODIS 250 mを足した100 m版：試験（学習に使っていない16山域、森林、Landsatとの相関）", "", "手順：docs/MODIS250_PLAN.md", ""]
    for t, n in (("a", "周囲約2.5 kmとの差"), ("b", "500 m画素の中の差")):
        o += [f"## {n}", "", "|山域|画素|" + "|".join(W[:4]) + "|モデル（MODISなし）|モデル（MODISあり）|Landsat信頼性|MODIS信頼性|", "|---|" + "---:|" * 9] + [f"|{r['name']}|{r.n:,}|" + "|".join(f"{r[f'{t}_{v}']:.3f}" for v in W) + f"|{r[t + '_rel']:.2f}|{r[t + '_mrel']:.2f}|" for _, r in R.iterrows()] + ["|**平均**||" + "|".join(f"{R[f'{t}_{v}'].mean():.3f}" for v in W) + f"|{R[t + '_rel'].mean():.2f}|{R[t + '_mrel'].mean():.2f}|", "", f"MODISあり−なし：{F(D[t])}。雑音補正 {nc[t]:.2f}", ""]
    o += [f"MODISの観測日数（中央値）{R.days.median():.0f}。JPEGの8画素の境目の段差（ほかの場所との比）：東西 {R.jx.mean():.2f}、南北 {R.jy.mean():.2f}", "", "## 判定", "", f"1. 周囲約2.5 km：{'満たす' if g[0] else '満たさない'}", f"2. 500 m画素の中：{'満たす' if g[1] else '満たさない'}", f"3. 12山域以上：{'満たす' if g[2] else '満たさない'}", "", f"→ **{'日本全域を取り、100 m版を作り直す' if all(g) else 'ここで止める'}**"]
    Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/areas.csv", index=False); json.dump(dict(go=bool(all(g))), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
