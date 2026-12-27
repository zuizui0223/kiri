"""Early-afternoon fine map: Aqua MODIS as input, VIIRS (other satellites, other years) as target, on 16 areas never used for training (docs/PM250_PLAN.md)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import fine100 as f, fine_japan as fj, holdout12 as h, modis250 as md, modis250_score as ms
VI = ("npp", "j01", "j02")


def viirs(key):
    """VIIRS cloud frequency on the 100 m grid: each satellite with its own clear-sky reference, averaged by the number of days (all, odd years, even years)."""
    F = [md.freq(key, v, True) for v in VI]; w = [float(np.nanmedian(r[1])) for _, r in F]; o = []
    for t in range(3): a = np.stack([x[0][t] for x in F]); k = np.isfinite(a) * np.array(w)[:, None, None]; o.append(np.where(k.sum(0) > 0, np.nansum(np.nan_to_num(a) * k, 0) / np.maximum(k.sum(0), 1e-9), np.nan).astype(np.float32))
    return o, sum(w)


def load(key):
    q, g, p10, _, _, _, _ = ms.load(key); T = md.freq(key, "m", True)[0][0]; (A, Aa, Ab), raw = md.freq(key, "aqua", True); V, nv = viirs(key); p = (fj.hima(key, "warm_1200") + fj.hima(key, "warm_1500")) / 2; return q, g, p10, p, T, A, Aa, Ab, V, float(np.median(raw[1])), nv


def score():
    from sklearn.ensemble import HistGradientBoostingRegressor as GB
    f.RG.update(md.AR); rng = np.random.default_rng(0); X, Y0 = [], []; G = lambda: GB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0)  # noqa: E731
    for key in md.A13:
        q, g, p10, p, T, A, _, _, V, na, nv = load(key); ok = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + p10 + p + g["s2c"] + T + A + V[0]) & (g["g_z"] > 100)
        for Z, y, pp, M in ((X, V[0], p, A), (Y0, q["ls"], p10, T)): d = ms.feats(g, g["s2c"], pp, M, ok); d["y"] = y - f.box(y, ok); i, j = np.nonzero(ok & np.isfinite(d["y"] + d["hm"])); k = rng.permutation(len(i))[:90_000]; Z.append(pd.DataFrame({a: b[i[k], j[k]] for a, b in d.items()}))
        print("OUT train", key, "Aqua days %.0f" % na, "VIIRS days %.0f" % nv, "frequency Aqua %.3f VIIRS %.3f" % (np.nanmean(A), np.nanmean(V[0])), flush=True)
    X, Y0 = (pd.concat(z, ignore_index=True) for z in (X, Y0)); S = [c for c in X if c.startswith("g_")] + ["gz", "hm", "sc", "sc3", "sc7"]; fit = lambda D, c: G().fit(D[c].to_numpy(np.float32), D.y); mo = {"なし": (S, fit(X, S), 0), "Aqua": (S + ms.MF, fit(X, S + ms.MF), 0), "朝の版": (S + ms.MF, fit(Y0, S + ms.MF), 1)}; R = []; cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]); sb = lambda r: 2 * r / (1 + r)  # noqa: E731
    for key in md.A16:
        q, g, p10, p, T, A, Aa, Ab, V, na, nv = load(key); m0 = (q["tree"] >= .8) & np.isfinite(p10 + p + g["s2c"] + T + A) & (g["g_z"] > 100); D = [ms.feats(g, g["s2c"], p, A, m0), ms.feats(g, g["s2c"], p10, T, m0)]; ok = m0 & np.isfinite(D[0]["hm"] + D[1]["hm"]); Y = {}
        for v, (c, b, e) in mo.items(): y = np.full(p.shape, np.nan, np.float32); y[ok] = f.box((p, p10)[e], m0)[ok] + b.predict(np.stack([D[e][x][ok] for x in c], 1).astype(np.float32)); Y[v] = y
        Y.update({"Aquaだけ": A, "Terraだけ": T, "500 m版": p, "標高": g["g_z"].astype(np.float32)}); m = ok & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(V[0] + V[1] + V[2] + Aa + Ab); r = dict(region=key, name=md.A16[key][0], aqua=na, viirs=nv)
        for t, dv in (("a", lambda x: x - f.box(x, m)), ("b", lambda x: x - f.cell(x, m))):
            L, A1, B1, u, w = (dv(x) for x in (*V, Aa, Ab)); Z = {v: dv(x) for v, x in Y.items()}; o = m & np.isfinite(L + A1 + B1 + u + w + sum(Z.values())); r.update({f"{t}_{v}": cc(x[o], L[o]) for v, x in Z.items()}); r[f"{t}_rel"] = sb(cc(A1[o], B1[o])); r[f"{t}_mrel"] = sb(cc(u[o], w[o])); r["n"] = int(o.sum()); B = dv(np.nan_to_num(q["ls_clr"])); Q = np.stack([np.ones(int(o.sum())), B[o]], 1); rs = lambda x: x - Q @ np.linalg.lstsq(Q, x, rcond=None)[0]; r.update({f"{t}c_{v}": cc(rs(Z[v][o]), rs(L[o])) for v in ("なし", "Aqua", "朝の版")})  # noqa: E731
        R.append(r); print("OUT test", key, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    R = pd.DataFrame(R); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; DD = {(t, b): h.boot(R[f"{t}_Aqua"] - R[f"{t}_{b}"], rng) for t in "ab" for b in ("なし", "朝の版")}; g = [all(DD[t, b][1] > 0 and DD[t, b][3] >= 12 for t in "ab") for b in ("なし", "朝の版")]; W = ("標高", "500 m版", "Terraだけ", "Aquaだけ", "朝の版", "なし", "Aqua"); o = ["# 昼すぎの細かい地図：試験（学習に使っていない16山域、森林、VIIRSとの相関）", "", "手順：docs/PM250_PLAN.md", ""]  # noqa: E731
    for t, n in (("a", "周囲約2.5 kmとの差"), ("b", "500 m画素の中の差")):
        o += [f"## {n}", "", "|山域|画素|標高|500 m版（12・15時）|Terraだけ（朝）|Aquaだけ|朝の100 m版|モデル（Aquaなし）|モデル（Aquaあり）|VIIRS信頼性|Aqua信頼性|", "|---|" + "---:|" * 10] + [f"|{r['name']}|{r.n:,}|" + "|".join(f"{r[f'{t}_{v}']:.3f}" for v in W) + f"|{r[t + '_rel']:.2f}|{r[t + '_mrel']:.2f}|" for _, r in R.iterrows()] + ["|**平均**||" + "|".join(f"{R[f'{t}_{v}'].mean():.3f}" for v in W) + f"|{R[t + '_rel'].mean():.2f}|{R[t + '_mrel'].mean():.2f}|", "", f"Aquaあり−なし：{F(DD[t, 'なし'])}", f"Aquaあり−朝の版：{F(DD[t, '朝の版'])}。雑音補正 {(R[f'{t}_Aqua'] / np.sqrt(R[f'{t}_rel'].clip(lower=1e-3))).mean():.2f}", ""]
    o += ["晴天の地面の明るさ（Landsat）の影響を引いた後の差（記述）："] + [f"- {n}：Aquaあり−なし {F(h.boot(R[t + 'c_Aqua'] - R[t + 'c_なし'], rng))}、−朝の版 {F(h.boot(R[t + 'c_Aqua'] - R[t + 'c_朝の版'], rng))}" for t, n in (("a", "約2.5 km"), ("b", "500 m画素の中"))] + [""]
    o += [f"観測日数（中央値）：Aqua {R.aqua.median():.0f}、VIIRS {R.viirs.median():.0f}", "", "## 判定", "", f"1. Aquaを足すと良くなる：{'満たす' if g[0] else '満たさない'}", f"2. 朝の版より良い：{'満たす' if g[1] else '満たさない'}", "", f"→ **{'日本全域の昼すぎの地図を作る' if all(g) else 'ここで止める'}**"]
    Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/areas.csv", index=False); json.dump(dict(go=bool(all(g))), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
