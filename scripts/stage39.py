"""Stage 39 (docs/REALFOG39_PLAN.md): RealFog v1.2 against published fog observations on the ridge of northern Osado, Sado Island. Aggregates only."""
import glob
import numpy as np, rasterio as rio
from rasterio.warp import reproject, Resampling
from scipy.stats import t as tt
G = lambda p: glob.glob(p, recursive=True)[0]; lo = lambda p: np.log(p / (1 - p)); si = lambda x: 1 / (1 + np.exp(-x)); B = (138.1, 37.75, 138.65, 38.4)  # noqa: E731
def rd(f, b):
    with rio.open(f) as r: w = rio.windows.from_bounds(*B, r.transform).round_offsets().round_lengths(); a = r.read(b, window=w).astype(float); a[np.isin(a, [r.nodata, 65535, -32768])] = np.nan; return a * 1e-2, r.window_transform(w)
H, T = rd(G("fog/**/*v1.2_fog_by_hour_may-oct.tif"), [4, 5, 6]); M, _ = rd(G("fog/**/*v1.2_fog_by_month.tif"), list(range(5, 11))); W, _ = rd(G("fog/**/*v1.2_fog.tif"), [1]); Z = np.zeros(H.shape[1:]); Z[:] = np.nan
with rio.open("/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_N37_00_E138_00_DEM/Copernicus_DSM_COG_30_N37_00_E138_00_DEM.tif") as a, rio.open("/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_N38_00_E138_00_DEM/Copernicus_DSM_COG_30_N38_00_E138_00_DEM.tif") as b:
    for r in (a, b): q = np.full(Z.shape, np.nan, np.float32); reproject(rio.band(r, 1), q, dst_transform=T, dst_crs="EPSG:4326", resampling=Resampling.average, dst_nodata=np.nan); Z = np.where(np.isnan(q), Z, q)
la = T.f + (np.arange(Z.shape[0]) + .5) * T.e; N = ((la > 38.17) & (la < 38.30))[:, None]; C, tc = rd(G("sc/**/kiri_slope_cloud_500m_total_by_month.tif"), list(range(1, 7)))
f0 = tt.ppf(.84, 22), tt.ppf(.975, 22)
for t, (a, b) in (("730-830 m (fixed)", (730, 830)), ("680-880 m", (680, 880))):
    k = N & (Z >= a) & (Z < b) & np.isfinite(H[0]); d = H[:, k].mean(); e = [100 * si(lo(d / 100) + s * f * .46) for f in f0 for s in (-1, 1)]; m = M[:, k].mean(1)
    print(f"OUT {t}: cells {k.sum()}, mean elevation {Z[k].mean():.0f} | May-Oct 9,12,15 h: {d:.1f} % (by hour", H[:, k].mean(1).round(1).tolist(), f") | 68 % range {e[0]:.1f}-{e[1]:.1f}, 95 % range {e[2]:.1f}-{e[3]:.1f} | observed about 30 | all hours {W[0][k].mean():.1f}"); print("OUT    months May to October", m.round(1).tolist(), "| Jul-Sep %.1f, other %.1f" % (m[2:5].mean(), m[[0, 1, 5]].mean()))
    if C.shape[1:] == Z.shape: c = C[:, k]; print("OUT    low cloud, months May to October", np.nanmean(c, 1).round(1).tolist())
    else: print("OUT low cloud on another grid", C.shape, Z.shape)
    if "fixed" in t: print("OUT decision:", "inside 68 %" if e[0] <= 30 <= e[1] else "inside 95 % only" if e[2] <= 30 <= e[3] else "fail", "| Jul-Sep higher", bool(m[2:5].mean() > m[[0, 1, 5]].mean()), "| highest month", 5 + int(m.argmax()))
I = np.isfinite(Z) & (Z > 1)
for a, b in ((0, 200), (200, 400), (400, 600), (600, 800), (800, 1200)):
    k = I & (Z >= a) & (Z < b); print(f"OUT Sado {a}-{b} m: cells {k.sum()}, with fog {np.isfinite(W[0][k]).sum()}, Jul-Aug fog {np.nanmean(M[2:4][:, k]) if np.isfinite(W[0][k]).any() else float('nan'):.1f}, Jul-Aug low cloud {np.nanmean(C[2:4][:, k]) if C.shape[1:] == Z.shape else float('nan'):.1f}")
