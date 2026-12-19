"""Stewartia (3 species) check of Sentinel-2 fine-scale cloud frequency in Japan.

Questions
1. Micro-site: within the same ERA5 0.25 deg cell and +-100 m elevation, do records sit on cloudier
   pixels than the surrounding land? (percentile; null mean 0.5).
2. Species contrast: does the fine-scale cloud residual separate the species beyond elevation,
   geography and the coarse (cell-mean) cloud level? (50 km block cross-validation, log loss).
Only aggregated numbers are written; record coordinates stay in the private artifact.
"""
import glob
import json
import pathlib
import numpy as np
import pandas as pd

SP = {"pseudocamellia": "ナツツバキ", "monadelpha": "ヒメシャラ", "serrata": "ヒコサンヒメシャラ"}
SUBSETS = {"unc<=1km": lambda d: (d.unc > 0) & (d.unc <= 1000), "unc<=5km": lambda d: (d.unc > 0) & (d.unc <= 5000),
           "all": lambda d: d.unc.isna() | (d.unc >= 0)}
RNG = np.random.default_rng(20261219)


def blocks(d, km=50):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(d.lon.values, d.lat.values)
    return (np.floor(x / (km * 1000)).astype(int) * 100000 + np.floor(y / (km * 1000)).astype(int))


def boot_mean(v, g, n=2000):
    """Block bootstrap 95% interval of a mean."""
    df = pd.DataFrame(dict(v=v, g=g)).dropna()
    if len(df) < 5:
        return [np.nan, np.nan]
    grp = [x.v.values for _, x in df.groupby("g")]
    m = []
    for _ in range(n):
        s = RNG.integers(0, len(grp), len(grp))
        m.append(np.concatenate([grp[i] for i in s]).mean())
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def cv_logloss(d, feats, y, g):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    p = np.full(len(d), np.nan)
    for b in np.unique(g):
        te = g == b; tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(d.loc[tr, feats].values, y[tr])
        p[te] = m.predict_proba(d.loc[te, feats].values)[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def validate(points, tiles, out):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(points)
    parts = [pd.read_csv(f) for f in glob.glob(str(pathlib.Path(tiles) / "**" / "*_points.csv"), recursive=True)]
    ex = pd.concat(parts).sort_values("edge_m").drop_duplicates("key", keep="last")
    d = rec.merge(ex, on="key", how="inner")
    d = d[np.isfinite(d.f60) & np.isfinite(d.z60)].copy()
    d["lat3"], d["lon3"] = d.lat.round(3), d.lon.round(3)
    d = d.drop_duplicates(["species", "lat3", "lon3"])
    d["block"] = blocks(d)
    rep = dict(records_with_values=int(len(d)), by_species=d.species.value_counts().to_dict(), subsets={})
    md = ["# ナツツバキ属3種 × Sentinel-2 20 m雲頻度（日本）", "",
          "記録はGBIFの国内・野生候補（植栽・生体標本・化石・座標異常を除外）。同一種で約100 m以内の重複を除去。",
          "pct＝同じERA5 0.25度格子・標高±100 mの陸域画素の中での雲頻度の順位（0.5なら周囲と同じ）。区間は50 km区画のブートストラップ95%。", ""]
    for name, fn in SUBSETS.items():
        s = d[fn(d)]
        S = {}
        md += [f"## {name}", "", "|種|記録|標高中央値 m|格子平均の雲頻度|標高を除いた残差（ポイント）|pct 60 m（95%区間）|pct 1 km（95%区間）|",
               "|---|---:|---:|---:|---:|---|---|"]
        for sp, ja in SP.items():
            t = s[s.species == sp]
            if len(t) < 5:
                md.append(f"|{ja}|{len(t)}|–|–|–|–|–|"); continue
            r = dict(n=int(len(t)), z_median=float(t.z60.median()), cell_mean_median=float(t.cell_mean.median()),
                     resid_median_pp=float(100 * t.resid60.median()),
                     pct60=float(t.pct60.mean()), pct60_ci=boot_mean(t.pct60.values, t.block.values),
                     pct1k=float(t.pct1k.mean()), pct1k_ci=boot_mean(t.pct1k.values, t.block.values),
                     blocks=int(t.block.nunique()))
            S[sp] = r
            md.append(f"|{ja}|{r['n']}|{r['z_median']:.0f}|{r['cell_mean_median']:.3f}|{r['resid_median_pp']:+.2f}|"
                      f"{r['pct60']:.3f}（{r['pct60_ci'][0]:.3f}〜{r['pct60_ci'][1]:.3f}）|{r['pct1k']:.3f}（{r['pct1k_ci'][0]:.3f}〜{r['pct1k_ci'][1]:.3f}）|")
        # species discrimination
        md += ["", "|比較|記録|区画|対数損失 基準|＋格子平均の雲|＋20 m由来の残差|改善率（残差の追加）95%区間|", "|---|---:|---:|---:|---:|---:|---|"]
        for a, b in [("pseudocamellia", "monadelpha"), ("pseudocamellia", "serrata"), ("monadelpha", "serrata")]:
            t = s[s.species.isin([a, b])].dropna(subset=["z60", "cell_mean", "resid60", "pct1k"]).reset_index(drop=True)
            if len(t) < 30 or t.species.nunique() < 2 or t.block.nunique() < 5:
                md.append(f"|{SP[a]}・{SP[b]}|{len(t)}|{t.block.nunique()}|–|–|–|–|"); continue
            t["z2"] = t.z60 ** 2
            y = (t.species == b).astype(int).values; g = t.block.values
            base = ["z60", "z2", "lat", "lon"]
            l0 = cv_logloss(t, base, y, g); l1 = cv_logloss(t, base + ["cell_mean"], y, g)
            l2 = cv_logloss(t, base + ["cell_mean", "resid60", "pct1k"], y, g)
            dd = pd.DataFrame(dict(g=g, a=l1, b=l2))
            grp = [x for _, x in dd.groupby("g")]; bs = []
            for _ in range(2000):
                k = RNG.integers(0, len(grp), len(grp)); x = pd.concat([grp[i] for i in k])
                bs.append(100 * (1 - x.b.mean() / x.a.mean()))
            imp = 100 * (1 - l2.mean() / l1.mean())
            S[f"{a}_vs_{b}"] = dict(n=int(len(t)), blocks=int(t.block.nunique()), base=float(l0.mean()), coarse=float(l1.mean()),
                                    fine=float(l2.mean()), fine_gain_pct=float(imp),
                                    fine_gain_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                    coarse_gain_pct=float(100 * (1 - l1.mean() / l0.mean())))
            md.append(f"|{SP[a]}・{SP[b]}|{len(t)}|{t.block.nunique()}|{l0.mean():.4f}|{l1.mean():.4f}|{l2.mean():.4f}|"
                      f"{imp:+.2f}%（{np.quantile(bs, .025):+.2f}〜{np.quantile(bs, .975):+.2f}）|")
        md.append("")
        rep["subsets"][name] = S
    md += ["## 注意", "",
           "- 雲頻度はSentinel-2 L2AのSCL（雲の中・高確率）を有効観測で割った値。2018–2025年、衛星通過の午前10時半前後のみ。上空の雲も含む。",
           "- GBIFの位置精度は記録により大きく異なる。20 mの値は位置精度1 km以下でも誤差が大きい。1 kmの平滑値も併記した。",
           "- 植栽の除外は記録の属性に依存し、完全ではない。積雪・気温などの気候は基準モデルに入れていない（緯度経度と標高のみ）。",
           "- 探索的検証。事前登録なし。"]
    (out / "stewartia_s2.json").write_text(json.dumps(rep, indent=2, default=float))
    (out / "STEWARTIA_S2_JA.md").write_text("\n".join(md))
    print("\n".join(md))
