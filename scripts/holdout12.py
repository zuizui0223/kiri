"""Twelve mountain areas never used before: check of the public files and of the two-satellite composite (docs/HOLDOUT12_PLAN.md). extract KEY | score"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, fine_japan as fj
H12 = {"yubari": ("夕張", 142.1, 42.95, 142.45, 43.25), "hakkoda": ("八甲田", 140.7, 40.5, 141.05, 40.8), "shirakami": ("白神", 139.95, 40.35, 140.3, 40.6), "kurikoma": ("栗駒", 140.6, 38.8, 140.95, 39.1), "echigo": ("越後（谷川岳〜越後三山）", 138.8, 36.8, 139.15, 37.15), "chichibu": ("奥秩父", 138.65, 35.8, 139.0, 36.05), "chuo": ("中央アルプス・恵那", 137.55, 35.4, 137.9, 35.75), "suzuka": ("鈴鹿", 136.3, 34.9, 136.55, 35.25), "hyono": ("氷ノ山", 134.4, 35.25, 134.75, 35.5), "dogo": ("道後山", 133.05, 34.95, 133.4, 35.2), "sobo": ("大崩・祖母", 131.3, 32.7, 131.6, 32.95), "kirishima": ("霧島", 130.75, 31.8, 131.0, 32.05)}
OLD = dict(f.RG); f.RG.update(H12)
for k, (_, w, s, e, n) in H12.items():
    for o, (_, a, b, c, d) in OLD.items(): assert e <= a or c <= w or n <= b or d <= s, (k, o)


def boot(x, rng):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); return x.mean(), *np.quantile(b, [.025, .975]), int((x > 0).sum()), len(x)


def maps():
    """Public 10:30 maps on the 500 m grid, the GK2A mean of 10 and 11 h, and the composite."""
    import rasterio as rio
    from scipy.ndimage import gaussian_filter as gf
    def rd(d, n, *b):
        with rio.open(f"{d}/{n}") as r: x = np.stack([np.where((v := r.read(r.descriptions.index(k) + 1)) == r.nodata, np.nan, v * r.scales[0]) for k in b]).astype(np.float32); return x.mean(0)
    P = {v: rd(d, "kiri_slope_cloud_500m.tif", "warm_1030") for v, d in (("V1.2", "z12"), ("V1.3", "z13"), ("V1.3.1", "z131"))}; P["GK2A"] = rd("z131", "kiri_slope_cloud_hourly_500m.tif", "low_1000", "low_1100") if not glob.glob("ct/**/hr_*.npz", recursive=True) else __import__("composite").gk(np.load("p/px.npz"))["1030"]; d = P["GK2A"] - P["V1.3.1"]; m = np.isfinite(d); w = gf(m.astype(np.float32), 20); P["合成"] = P["V1.3.1"] + .5 * np.where(m, d - gf(np.where(m, d, 0), 20) / np.maximum(w, 1e-6), 0); return P


def score():
    import rasterio as rio, two_sat as ts, slope_japan as sj
    fj.NEW = H12; Q = dict(f.RG); f.RG.clear(); f.RG.update(H12); rng = np.random.default_rng(0); q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; P = maps(); E = ts.landsat(P, z); f.RG.update(Q); M = ("約5 km", "約2.5 km", "標高を除いた差"); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; df = lambda a, b, me: (lambda g: boot((g[a] - g[b]).to_numpy(), rng))(E[E.metric == me])  # noqa: E731
    R = []
    with rio.open("z131/kiri_slope_cloud_100m.tif") as r, rio.open("z131/kiri_slope_cloud_500m.tif") as r5:
        from rasterio.warp import reproject, Resampling
        for k, (nm, w, s, e, n) in H12.items():
            g = np.load(glob.glob(f"f/**/f_{k}.npz", recursive=True)[0]); hh, ww = g["ls"].shape; tr = f.grid(k)[2]; a, h = np.full((hh, ww), np.nan, np.float32), np.full((hh, ww), np.nan, np.float32); reproject(rio.band(r, 1), a, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.nearest); reproject(rio.band(r5, r5.descriptions.index("warm_1030") + 1), h, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.bilinear)
            m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(g["ls"] + g["ls_a"] + g["ls_b"] + a + h) & (g["t_z"] > 100); dv = lambda x: (x - f.box(x, m))[m]; L, A, B, x, y, t = (dv(v) for v in (g["ls"], g["ls_a"], g["ls_b"], a, h, g["t_z"])); k_ = np.isfinite(L + A + B + x + y + t); c = lambda u, v: float(np.corrcoef(u[k_], v[k_])[0, 1]); r0 = c(A, B); rel = 2 * r0 / (1 + r0); R.append(dict(region=k, name=nm, n=int(k_.sum()), elev=c(t, L), h500=c(y, L), m100=c(x, L), rel=rel, corr=c(x, L) / np.sqrt(max(rel, 1e-3))))  # noqa: E731
    R = pd.DataFrame(R); win = ((R.m100 > R.elev) & (R.m100 > R.h500)).sum(); ok100 = win >= .75 * len(R) and R["corr"].mean() >= .7; r1, r2, r3 = ({me: df(a, b, me) for me in M} for a, b in (("V1.3.1", "V1.3"), ("V1.3", "V1.2"), ("合成", "V1.3.1"))); rp = lambda r: "再現した" if min(r[M[0]][1], r[M[1]][1]) > 0 and min(r[M[0]][0], r[M[1]][0]) > 0 else "再現しない" if max(r[M[0]][0], r[M[1]][0]) <= 0 else "一部再現"; comp = all(r3[me][0] > 0 and r3[me][1] >= -.005 and r3[me][3] >= 8 * r3[me][4] / 12 for me in M[:2])  # noqa: E731
    V = ("V1.2", "V1.3", "V1.3.1", "GK2A", "合成"); md = ["# 新しい12山域での独立検証（10:30、5〜10月、森林）", "", "手順：docs/HOLDOUT12_PLAN.md", "", f"## 500 m版とLandsatの相関（{E.region.nunique()}山域の平均）", "", "|細かさ|V1.2|V1.3|V1.3.1|GK2A（10・11時）|合成|", "|---|" + "---:|" * 5] + [f"|{me}|" + "|".join(f"{E[E.metric == me][v].mean():.3f}" for v in V) + "|" for me in M] + ["", "|比較|" + "|".join(M) + "|", "|---|---|---|---|"] + [f"|{n}|" + "|".join(F(r[me]) for me in M) + "|" for n, r in (("V1.3−V1.2", r2), ("V1.3.1−V1.3", r1), ("合成−V1.3.1", r3))]
    md += ["", "### 山域ごと（約2.5 km）", "", "|山域|画素|" + "|".join(V) + "|", "|---|---:|" + "---:|" * 5] + [f"|{H12[g.region][0]}|{g.n}|" + "|".join(f"{getattr(g, x):.3f}" for x in ("a", "b", "c", "d", "e")) + "|" for g in E[E.metric == "約2.5 km"].rename(columns=dict(zip(V, "abcde"))).itertuples()]
    md += ["", "## 100 m版（V1.3.1、周囲約2.5 kmとの差）", "", "|山域|画素|標高だけ|500 m版|100 m版|Landsat信頼性|雑音補正|", "|---|" + "---:|" * 6] + [f"|{r.name_}|{r.n:,}|{r.elev:.2f}|{r.h500:.2f}|{r.m100:.2f}|{r.rel:.2f}|{r.corr:.2f}|" for r in R.rename(columns=dict(name="name_")).itertuples()] + [f"|**平均**||{R.elev.mean():.2f}|{R.h500.mean():.2f}|{R.m100.mean():.2f}|{R.rel.mean():.2f}|{R['corr'].mean():.2f}|", "", "## 判定", "", f"1. V1.3→V1.3.1の改善：**{rp(r1)}**。V1.2→V1.3の改善：**{rp(r2)}**", f"2. 合成：**{'満たす。全部の層を作る' if comp else '満たさない。ここで止める'}**", f"3. 100 m版：両方を上回った山 {win}/{len(R)}、雑音補正の平均 {R['corr'].mean():.2f} → **{'合格' if ok100 else '不合格'}**"]
    Path("res").mkdir(exist_ok=True); E.round(4).to_csv("res/landsat_500m.csv", index=False); R.round(4).to_csv("res/landsat_100m.csv", index=False); json.dump(dict(composite=bool(comp), m100=bool(ok100)), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": f.extract(sys.argv[2]) if sys.argv[1] == "extract" else score()
