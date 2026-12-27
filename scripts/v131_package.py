"""V1.3.1 files: the hourly GK2A layers and the numbers for the text. hourly OUT_DIR | numbers PKG_DIR"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio, rasterio.shutil  # noqa: F401
from rasterio.transform import from_origin
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj


def grid():
    q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; return q, z


def cog(path, B, dt, nod, desc, scale=None):
    with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(B), dtype=dt, crs="EPSG:4326", transform=from_origin(sj.W, sj.N, sj.D, sj.D), nodata=nod, compress="deflate") as f:
        for k, (b, n) in enumerate(zip(B, desc)): f.write(b.astype(dt), k + 1); f.set_band_description(k + 1, n)
        if scale: f.scales = [scale] * len(B)
    rio.shutil.copy("t.tif", path, driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest")


def hourly(out):
    from scipy.stats import spearmanr
    q, z = grid(); hill = z >= 200; L = np.load(glob.glob("lay/**/diurnal.npz", recursive=True)[0]); full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32)); idx = lambda f: f[5:].mean(0) - f[:3].mean(0); D, DV = full(idx(L["F"])), full(idx(L["V"])); d, dv = sj.local_diff(D, z, hill), sj.local_diff(DV, z, hill); C = pd.read_csv(glob.glob("ds/**/cells.csv", recursive=True)[0]); C["ok"] = (C.rep >= .5) & (C.him_a > 0); flag = np.where(hill, 2, 0).astype(np.uint8)  # noqa: E731
    for r in C.itertuples(): a, o = int(round((sj.N - 1 - r.lat) * 200)), int(round((r.lon - sj.W) * 200)); s = np.s_[a:a + 200, o:o + 200]; flag[s] = np.where(hill[s], 1 if r.ok else 3, 0)
    f = lambda x: np.where(np.isfinite(x), np.round(np.nan_to_num(x) * 1e4), -32768); N = [f"low_{h:02d}00" for h in range(8, 16)] + ["afternoon_minus_morning", "afternoon_minus_morning_equal_elevation_difference"]; cog(f"{out}/kiri_slope_cloud_hourly_500m.tif", [f(full(x)) for x in L["F"]] + [f(D), f(d)], "int16", -32768, N, 1e-4); cog(f"{out}/kiri_slope_cloud_hourly_500m_quality.tif", [flag, np.minimum(np.nan_to_num(full(L["n"].min(0).astype(np.float32))) // 5, 255)], "uint8", None, ["cell_check_1ok_2untested_3failed_0below200m", "n_smallest_hour_div5"])  # noqa: E731
    C.rename(columns=dict(rep="t_halves", rep_a="t_halves_sun_removed", him="t_himawari", him_a="t_himawari_sun_removed", sun="r_sun", sd="sd_equal_elevation"))[["lat", "lon", "n", "t_halves", "t_halves_sun_removed", "t_himawari", "t_himawari_sun_removed", "r_sun", "sd_equal_elevation", "ok"]].to_csv(f"{out}/validation_hourly_cells.csv", index=False)
    k = hill & np.isfinite(d) & np.isfinite(dv) & (flag == 1); print("OUT hourly cells", len(C), "passed", int(C.ok.sum()), C[~C.ok][["lat", "lon", "rep", "him_a"]].round(2).values.tolist(), "| hidden times left out: r %.3f rank %.3f" % (np.corrcoef(d[k], dv[k])[0, 1], spearmanr(d[k][::7], dv[k][::7])[0]), "| difference D range (5, 50, 95%%) %s points" % np.round(100 * np.nanquantile(D[hill], [.05, .5, .95]), 1).tolist(), "| equal-elevation sd %.2f points" % (100 * np.nanstd(d[k])))


def numbers(p):
    from scipy.stats import spearmanr
    _, z = grid()
    with rio.open(f"{p}/kiri_slope_cloud_500m.tif") as f: B = {n: f.read(k + 1).astype(np.float32) for k, n in enumerate(f.descriptions)}
    with rio.open(f"{p}/kiri_slope_cloud_500m_quality.tif") as f: ok = f.read(1) == 1
    w, c, h = (np.where(B[n] < 65535, B[n] * 1e-4, np.nan) for n in ("warm", "warm_corrected", "warm_high")); k = ok & np.isfinite(w) & np.isfinite(c); t = lambda x: x >= np.quantile(x, .75); print("OUT pixels", int(k.sum()), "rank warm vs corrected %.3f" % spearmanr(w[k], c[k])[0], "top quarter kept %.3f" % (t(w[k]) & t(c[k])).sum().__truediv__(t(w[k]).sum()), "medians", np.round(100 * np.median(np.stack([w[k], c[k], h[k]]), 1), 2), "paired change %.2f" % (100 * np.median(c[k] - w[k])), "hidden at least half %.4f" % (h[k] >= .5).mean(), "missing annual on land >= 200 m %.3f" % (B["annual"][z >= 200] == 65535).mean())
    old = glob.glob("v13z/kiri_slope_cloud_500m.tif")
    if old:
        with rio.open(old[0]) as f: o = f.read(1).astype(np.float32)
        a = np.where(o < 65535, o * 1e-4, np.nan); hill = z >= 200; x, y = sj.local_diff(w, z, hill), sj.local_diff(a, z, hill); m = np.isfinite(x) & np.isfinite(y) & ok; print("OUT V1.3.1 vs V1.3: equal-elevation r %.4f, mean change %.3f points" % (np.corrcoef(x[m], y[m])[0, 1], 100 * np.nanmean((w - a)[ok])), {n: round(float(100 * np.nanmean(np.abs((w - a)[ok]))), 3) for n in ("mean absolute change",)})


if __name__ == "__main__": {"hourly": hourly, "numbers": numbers}[sys.argv[1]](sys.argv[2])
