"""Two-satellite composite of the slope cloud layers (docs/COMPOSITE_PLAN.md). build | check | fine"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, slope_v13 as v13, hima500 as hm
W, SIG = .5, 20; HG = {"0800": (0,), "1030": (2, 3), "1200": (4,), "1500": (7,)}


def hp(d):
    """Remove the broad part (Gaussian, 10 km) over valid land; missing stays zero."""
    from scipy.ndimage import gaussian_filter as gf
    m = np.isfinite(d); return np.where(m, d - gf(np.where(m, d, 0).astype(np.float32), SIG) / np.maximum(gf(m.astype(np.float32), SIG), 1e-6), 0).astype(np.float32)


def gk(q):
    """GK2A low-cloud frequency by hour (all days and both halves; also with hidden times left out), May-October means of months."""
    fs = sorted(glob.glob("ct/**/hr_*.npz", recursive=True)); assert len(fs) == 4, fs; K, Q, H = (sum(np.load(f)[k].astype(np.float32) for f in fs) for k in "KQH")
    def fr(k, n, need): ok = (n >= need).all(0); return np.where(ok, (k / np.maximum(n, 1)).mean(0), np.nan)
    def full(x): o = np.full((sj.NR, sj.NC), np.nan, np.float32); o[q["i"], q["j"]] = x; return o
    o = {}
    for n, hs in HG.items():
        for tag, k, u, need in (("", K.sum(2), Q.sum(2), 15), ("v", K.sum(2), (Q - H).sum(2), 8), ("A", K[:, :, 1], Q[:, :, 1], 8), ("B", K[:, :, 0], Q[:, :, 0], 8)): o[tag + n] = full(np.mean([fr(k[:, h], u[:, h], need) for h in hs], 0))
    return o


def build():
    q = np.load("p/px.npz"); G = gk(q); keys = ("warm", "warm_corrected", "halfA", "halfB", "t1030_son", *("warm_" + h for h in HG)); L = v12.layers("st0", q, keys); C = {h: hp(G[h] - L["warm_" + h]) for h in HG}; mn = lambda tag, k: hp(np.mean([G[tag + h] for h in HG], 0) - L[k]); N = {"warm_" + h: L["warm_" + h] + W * C[h] for h in HG}; N["warm"] = L["warm"] + W * np.mean(list(C.values()), 0); N["warm_corrected"] = L["warm_corrected"] + W * mn("v", "warm_corrected"); N["halfA"], N["halfB"] = L["halfA"] + W * mn("A", "halfA"), L["halfB"] + W * mn("B", "halfB"); N["t1030_son"] = L["t1030_son"] + W * C["1030"]; Path("st").mkdir(exist_ok=True)  # noqa: E731
    for f in sorted(glob.glob("st0/**/s_*.npz", recursive=True)):
        s = np.load(f); ix = s["ix"]; o = {k: s[k] for k in s.files}
        for k, x in N.items(): o[k] = np.clip(x[q["i"][ix], q["j"][ix]], 0, 1).astype(np.float32)
        np.savez_compressed(f"st/{Path(f).name}", **o)
    hl = np.zeros((sj.NR, sj.NC), bool); hl[q["i"], q["j"]] = q["z"] >= 200; print("OUT change, sd in points on mountain land", {k: round(float(100 * np.nanstd((N[k] - L[k])[hl])), 2) for k in N}, "mean", {k: round(float(100 * np.nanmean((N[k] - L[k])[hl])), 3) for k in N}, "GK2A coverage %.4f" % np.isfinite(G["1030"][hl]).mean())


def viirs_low(q):
    """VIIRS cloud (about 13:30) counted only on days when Himawari saw low cloud or clear sky at both 12:00 and 15:00, so high cloud is left out."""
    P = len(q["z"]); a, b = np.zeros(P, np.float32), np.zeros(P, np.float32); VI, days = {}, set()
    for f in glob.glob("vi/**/vi_*.npz", recursive=True):
        g = np.load(f)
        for d, o in zip(g["d"], g["o"]): VI.setdefault(str(d), []).append(o)
    for m in ("2026-09", "2026-10", "2026-11"):
        t = pd.to_datetime(np.load(glob.glob(f"y6/**/m_{m}.npz", recursive=True)[0])["t"], format="ISO8601"); Y = np.concatenate([np.load(glob.glob(f"y6/**/c{k}_{m}.npz", recursive=True)[0])["y"] for k in range(sv.NCH)], 1); ix = {(f"{x + pd.Timedelta(hours=9):%Y%m%d}", x.hour): i for i, x in enumerate(t)}
        for d in sorted({k[0] for k in ix} & set(VI)):
            i, j = ix.get((d, 3)), ix.get((d, 6))
            if i is None or j is None: continue
            ok = (Y[i] <= 1) & (Y[j] <= 1); days.add(d)
            for o in VI[d]: w = ok & (o < 255); b += w; a += w & (o == 1)
    return a, b, days


def check():
    import two_sat as ts
    rng = np.random.default_rng(0); bt = ts.boot(rng); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; HH = tuple(HG); keys = ("t1030_son", "halfA", "halfB", "warm", "warm_corrected", *("warm_" + h for h in HH)); V = ("V1.3.1", "合成"); L = {v: v12.layers(d, q, keys) for v, d in zip(V, ("st0", "st"))}; S, N = np.zeros_like(z), np.zeros_like(z)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; N += g["c"]
    S = np.where((N > 0) & (z > 0), S / np.maximum(N, 1), np.nan); a_, b_, days = viirs_low(q); VI = np.full_like(z, np.nan); VI[q["i"], q["j"]] = np.where(b_ >= 15, a_ / np.maximum(b_, 1), np.nan); print("OUT VIIRS days", len(days), "median looks", np.median(b_[q["z"] >= 200]), "low share %.3f" % np.nanmean(VI[hill])); R = []
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; base = hill[s] & np.logical_and.reduce([np.isfinite(L[v][k][s]) for v in V for k in keys]); d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200))
            if base.sum() < 400: continue
            r = lambda x, m: hm.resid(x[s], z[s], m)[0]  # noqa: E731, B023
            for v in V: x, y = r(L[v]["halfA"], base), r(L[v]["halfB"], base); k = np.isfinite(x) & np.isfinite(y); d["t1_" + v] = ts.cc(x[k], y[k])
            x, y = r(L[V[0]]["warm"], base), r(L[V[1]]["warm"], base); k = np.isfinite(x) & np.isfinite(y); d["same"] = ts.cc(x[k], y[k])
            for n, T, ks in (("s2", S, ("t1030_son",)), ("vi", VI, ("warm_1200", "warm_1500"))):
                m = base & np.isfinite(T[s])
                if m.sum() < 400: continue
                t = r(T, m)
                for v in V: x = r(np.mean([L[v][k] for k in ks], 0), m); k = np.isfinite(x) & np.isfinite(t); d[f"{n}_{v}"] = ts.cc(x[k], t[k])
            R.append(d)
    D = pd.DataFrame(R); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy(); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; E = ts.landsat({v: L[v]["warm_1030"] for v in V}, z); res = {me: bt((g[V[1]] - g[V[0]]).to_numpy(), g.g) for me, g in E.groupby("metric", sort=False)}; dd = {k: bt((D[f"{k}_{V[1]}"] - D[f"{k}_{V[0]}"]).to_numpy(), gr) for k in ("t1", "s2", "vi")}; gz = {(v, k): v13.grid_ratio(L[v][k][q["i"], q["j"]], G, q, q["z"] >= 200) for v in V for k in ("warm", *("warm_" + h for h in HH))}; off = lambda v, k: float(np.mean([abs(x - 1) for x in gz[(v, k)]])); a, b = res["約5 km"], res["約2.5 km"]  # noqa: E731
    J = {"1 Landsat（前の17山域）約5 km": a[0] > 0 and a[1] >= -.005, "1 Landsat 約2.5 km": b[0] > 0 and b[1] >= -.005, "2 VIIRS（12:00と15:00）": dd["vi"][1] >= -.005, "3 再現性": dd["t1"][0] >= -.02, "4 縞": all(off(V[1], "warm_" + h) <= off(V[0], "warm_" + h) + .02 for h in HH)}; ok = all(J.values()); NM = {"t1": "日付を分けた相関", "s2": "Sentinel-2（開発用、記述）", "vi": "VIIRS（12:00と15:00）"}
    md = ["# 2機合成版（V1.5の候補）：500 m版の確認", "", "手順：docs/COMPOSITE_PLAN.md", "", f"## Landsat（前の17山域、10:30、{E.region.nunique()}山域）", "", "|細かさ|V1.3.1|合成|差（95%区間）、上の山域|", "|---|---:|---:|---|"] + [f"|{me}|{g[V[0]].mean():.4f}|{g[V[1]].mean():.4f}|{F(res[me])}|" for me, g in E.groupby("metric", sort=False)] + ["", f"## 1°区画（{len(D)}）", "", "|指標|V1.3.1|合成|差|", "|---|---:|---:|---|"] + [f"|{NM[k]}|{D[f'{k}_{V[0]}'].mean():.4f}|{D[f'{k}_{V[1]}'].mean():.4f}|{F(dd[k])}|" for k in NM] + ["", f"V1.3.1と合成の「同じ標高での差」の相関（warm）：{D.same.mean():.3f}", "", "## 縞（南北、東西）", "", "|層|V1.3.1|合成|", "|---|---|---|"] + [f"|{k}|" + "|".join("{:.3f}、{:.3f}".format(*gz[(v, k)]) for v in V) + "|" for k in ("warm", *("warm_" + h for h in HH))] + ["", "## 判定", ""] + [f"- {k}：{'満たす' if v else '満たさない'}" for k, v in J.items()] + ["", f"→ **{'500 m版を採用。100 m版を作り直す' if ok else '不採用。V1.3.1を続ける'}**"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/cells.csv", index=False); E.round(4).to_csv("res/landsat17.csv", index=False); json.dump(dict(adopt=bool(ok)), open("res/adopt.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    if "GITHUB_OUTPUT" in __import__("os").environ: open(__import__("os").environ["GITHUB_OUTPUT"], "a").write(f"adopt={'true' if ok else 'false'}\n")


def fine():
    """100 m maps against Landsat on 16 areas never used for training: public V1.3.1 and the new one."""
    import rasterio as rio, fine100 as f, fine_japan as fj, holdout12 as h
    rng = np.random.default_rng(0); A = {**h.H12, **fj.NEW}; f.RG.update(A); R = []; T = {"V1.3.1": rio.open("z131/kiri_slope_cloud_100m.tif"), "合成": rio.open(glob.glob("b/**/kiri_slope_cloud_v1_japan_100m.tif", recursive=True)[0])}
    for k, (nm, w, s, e, n) in A.items():
        g = np.load(glob.glob(f"f/**/f_{k}.npz", recursive=True)[0]); X = {}
        for v, r in T.items(): x = r.read(1, window=rio.windows.from_bounds(w, s, e, n, r.transform).round_offsets().round_lengths()).astype(np.float32); assert x.shape == g["ls"].shape; X[v] = np.where(x < 65535, x * 1e-4, np.nan)
        m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(g["ls"] + g["ls_a"] + g["ls_b"] + sum(X.values())) & (g["t_z"] > 100); dv = lambda x: (x - f.box(x, m))[m]; L, a, b, t = (dv(v) for v in (g["ls"], g["ls_a"], g["ls_b"], g["t_z"])); Y = {v: dv(x) for v, x in X.items()}; c5 = lambda x: (x - f.cell(x, m))[m]; L5, Y5 = c5(g["ls"]), {v: c5(x) for v, x in X.items()}; o = np.isfinite(L + a + b + t + L5 + sum(Y.values()) + sum(Y5.values())); c = lambda u, v: float(np.corrcoef(u[o], v[o])[0, 1]); r0 = c(a, b); rel = 2 * r0 / (1 + r0); R.append(dict(region=k, name_=nm, n=int(o.sum()), elev=c(t, L), rel=rel, **{"r_" + v: c(y, L) for v, y in Y.items()}, **{"i_" + v: c(y, L5) for v, y in Y5.items()}))  # noqa: E731
    R = pd.DataFrame(R); q = lambda x: (lambda b: (x.mean(), *np.quantile(b, [.025, .975]), int((x > 0).sum()), len(x)))(x[rng.integers(0, len(x), (10000, len(x)))].mean(1)); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; d1, d5 = (q((R[p + "合成"] - R[p + "V1.3.1"]).to_numpy()) for p in ("r_", "i_")); ok = d1[0] >= -.005; cr = (R["r_合成"] / np.sqrt(R.rel.clip(lower=1e-3)))  # noqa: E731
    md = ["# 2機合成版（V1.5の候補）：100 m版（学習に使っていない16山域）", "", "手順：docs/COMPOSITE_PLAN.md", "", "|山域|画素|標高だけ|V1.3.1|合成|Landsat信頼性|合成、雑音補正|500 m内：V1.3.1|500 m内：合成|", "|---|" + "---:|" * 8] + [f"|{r.name_}|{r.n:,}|{r.elev:.3f}|{getattr(r, 'x')}|{getattr(r, 'y')}|{r.rel:.2f}|{c:.2f}|{getattr(r, 'u')}|{getattr(r, 'w')}|" for r, c in zip(R.assign(x=R["r_V1.3.1"].map("{:.3f}".format), y=R["r_合成"].map("{:.3f}".format), u=R["i_V1.3.1"].map("{:.3f}".format), w=R["i_合成"].map("{:.3f}".format)).itertuples(), cr)] + [f"|**平均**||{R.elev.mean():.3f}|{R['r_V1.3.1'].mean():.3f}|{R['r_合成'].mean():.3f}|{R.rel.mean():.2f}|{cr.mean():.2f}|{R['i_V1.3.1'].mean():.3f}|{R['i_合成'].mean():.3f}|", "", f"周囲約2.5 kmの差：{F(d1)}", f"500 m画素の中の差：{F(d5)}", "", f"→ **{'100 m版も採用' if ok else '100 m版は不採用（V1.3.1の100 m版を続ける）'}**"]
    Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/landsat100.csv", index=False); json.dump(dict(adopt=bool(ok)), open("res/adopt100.json", "w")); Path("res/README100.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": {"build": build, "check": check, "fine": fine}[sys.argv[1]]()
