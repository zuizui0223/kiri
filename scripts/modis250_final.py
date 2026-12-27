"""Final check of the new 10:30 (100 m) and early-afternoon (250 m) maps on 14 areas never used before (docs/HOLDOUT14_PLAN.md)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import fine100 as f, holdout12 as h, modis250 as md, modis250_pm as pm
NEWF = "out/kiri_slope_cloud_v1_japan_100m.tif"; PF = "pm/kiri_slope_cloud_250m_early_afternoon"


def final():
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    f.RG.update(md.AR); rng = np.random.default_rng(0); R = {"am": [], "pm": []}
    def get(path, band, key, how=Resampling.bilinear, sc=1e-4):
        H, W, tr = f.grid(key); o = np.full((H, W), np.nan, np.float32)
        with rio.open(path) as s: b = band if isinstance(band, int) else s.descriptions.index(band) + 1; reproject(rio.band(s, b), o, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=s.nodata, dst_nodata=np.nan, resampling=how)
        return o * sc
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]); near = Resampling.nearest  # noqa: E731
    for key, (nm, *_) in md.H14.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); base = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100); V, nv = pm.viirs(key); n1, n5 = get(NEWF, 1, key, near), get("z132/kiri_slope_cloud_500m.tif", "warm_1030", key); p5 = (get("z132/kiri_slope_cloud_500m.tif", "warm_1200", key) + get("z132/kiri_slope_cloud_500m.tif", "warm_1500", key)) / 2
        S = dict(am=((g["ls"], g["ls_a"], g["ls_b"]), {"標高": g["t_z"].astype(np.float32), "V1.3.2の500 m版": n5, "V1.3.2の100 m版": get("z132/kiri_slope_cloud_100m.tif", 1, key, near), "新": n1}, get("out/kiri_slope_cloud_v1_quality_100m.tif", 1, key, near, 1) == 1), pm=(V, {"標高": g["t_z"].astype(np.float32), "V1.3.2の500 m版（12・15時）": p5, "新しい朝の版": n1, "新": get(PF + ".tif", 1, key)}, get(PF + "_quality.tif", 1, key, near, 1) == 1))
        for t, (Y, X, ok) in S.items():
            m = base & ok & np.isfinite(sum(Y) + sum(X.values())); r = dict(region=key, name=nm, days=nv if t == "pm" else np.nan)
            for a, dv in (("a", lambda x: x - f.box(x, m)), ("b", lambda x: x - f.cell(x, m))):
                L, A, B = (dv(y) for y in Y); Z = {v: dv(x) for v, x in X.items()}; o = m & np.isfinite(L + A + B + sum(Z.values())); r["n"] = int(o.sum())
                if r["n"] < 5000: continue
                q = cc(A[o], B[o]); r.update({f"{a}_rel": 2 * q / (1 + q), **{f"{a}_{v}": cc(z[o], L[o]) for v, z in Z.items()}})
            R[t].append(r); print("OUT", t, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; W = {"am": ("標高", "V1.3.2の500 m版", "V1.3.2の100 m版", "新"), "pm": ("標高", "V1.3.2の500 m版（12・15時）", "新しい朝の版", "新")}; T = {k: pd.DataFrame(v).query("n >= 5000").reset_index(drop=True) for k, v in R.items()}; D = {(t, a, b): h.boot(T[t][f"{a}_新"] - T[t][f"{a}_{b}"], rng) for t in W for a in "ab" for b in W[t][1:3]}  # noqa: E731
    g = dict(am=all(D["am", a, "V1.3.2の100 m版"][1] > 0 for a in "ab"), pm=all(D["pm", "a", b][1] > 0 for b in W["pm"][1:3])); o = ["# 一度も使っていない14の山での最終確認（森林）", "", "手順：docs/HOLDOUT14_PLAN.md", ""]
    for t, n in (("am", "朝10:30の100 m版（Landsatとの相関）"), ("pm", "昼すぎの250 m版（VIIRSとの相関）")):
        o += [f"## {n}：{len(T[t])}山域"]
        for a, nn in (("a", "周囲約2.5 kmとの差"), ("b", "500 m画素の中の差")): o += ["", f"### {nn}", "", "|山域|画素|" + "|".join(W[t]) + "|正解の信頼性|", "|---|---:|" + "---:|" * 5] + [f"|{r['name']}|{r.n:,}|" + "|".join(f"{r[f'{a}_{v}']:.3f}" for v in W[t]) + f"|{r[a + '_rel']:.2f}|" for _, r in T[t].iterrows()] + ["|**平均**||" + "|".join(f"{T[t][f'{a}_{v}'].mean():.3f}" for v in W[t]) + f"|{T[t][a + '_rel'].mean():.2f}|", ""] + [f"- 新−{b}：{F(D[t, a, b])}" for b in W[t][1:3]] + [f"- 新の雑音補正 {(T[t][f'{a}_新'] / np.sqrt(T[t][f'{a}_rel'].clip(lower=1e-3))).mean():.2f}"]
        o.append("")
    o += ["## 判定", "", f"1. 朝の100 m版：**{'再現した' if g['am'] else '再現しない。公開版に入れない'}**", f"2. 昼すぎの250 m版：**{'再現した' if g['pm'] else '再現しない。公開版に入れない'}**"]; Path("fin").mkdir(exist_ok=True); [x.round(4).to_csv(f"fin/areas_{k}.csv", index=False) for k, x in T.items()]; json.dump({k: bool(v) for k, v in g.items()}, open("fin/verdict.json", "w")); Path("fin/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
