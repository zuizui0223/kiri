"""Pictures of the winter 100 m map of Kyushu (V2.1): four mountains at 500 m and 100 m, and all of Kyushu."""
import glob
from pathlib import Path
import numpy as np, rasterio as rio, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LC
from matplotlib.ticker import MaxNLocator
for x in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in x: fm.fontManager.addfont(x)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 15}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#e4eefb", "#a9c8ef", "#6fa3e4", "#2a6fc9", "#0f3468"]); SEQ.set_bad("#f3f3ef")


def rd(f, n, b):
    """A band inside a box (west, south, east, north), in percent, with its extent."""
    with rio.open(f"pkg/{f}.tif") as s: w = rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths(); a = s.read(s.descriptions.index(n) + 1, window=w).astype(float); a[a == s.nodata] = np.nan; return a * 100 * (s.scales[0] or 1)


M = {"屋久島": (130.36, 30.2, 130.7, 30.48), "背振": (130.2, 33.34, 130.55, 33.56), "祖母・傾": (131.25, 32.7, 131.6, 32.98), "霧島": (130.72, 31.8, 131.02, 32.05)}; Z = np.load(glob.glob("ko/**/k100.npz", recursive=True)[0])["z"].astype(float); fig, ax = plt.subplots(2, 4, figsize=(21, 10.8), dpi=110, layout="constrained")
for c, (t, b) in enumerate(M.items()):
    A = rd("kiri_slope_cloud_500m_nov_apr_day", "day_total_nov_apr", b), rd("kiri_slope_cloud_100m_kyushu_nov_apr", "day_total_nov_apr", b); lim = np.nanpercentile(A[1], [2, 98]); w, s, e, n = b; i, j = int(round((35 - n) / .001)), int(round((w - 128.5) / .001)); z = Z[i:i + int(round((n - s) / .001)), j:j + int(round((e - w) / .001))]
    for r, (a, g) in enumerate(zip(A, ("500 m（V2.0）", "100 m（V2.1）"))):
        y = ax[r, c]; im = y.imshow(a, extent=(w, e, s, n), cmap=SEQ, vmin=lim[0], vmax=lim[1], interpolation="nearest"); y.contour(np.linspace(w, e, z.shape[1]), np.linspace(n, s, z.shape[0]), z, levels=range(200, 2000, 200), colors="#4a4a45", linewidths=.35, alpha=.8); y.set_aspect(1 / np.cos(np.radians(s))); y.set_xticks([]); y.set_yticks([]); y.set_title(f"{t}　{g}", fontsize=16); k = fig.colorbar(im, ax=y, shrink=.78, pad=.02); k.outline.set_visible(False); k.ax.tick_params(length=0, labelsize=12); k.locator = MaxNLocator(5, integer=True); k.update_ticks()
fig.suptitle("冬半年（11〜4月）の昼に低い雲がかかる割合（総量の推定、%）　等高線は200 mごと。色の範囲は山ごとに違う", fontsize=17); fig.savefig("pv/kyushu_winter_100m.png", bbox_inches="tight"); plt.close(fig)
b = (129.3, 30.1, 132.15, 34.0); A = {"5〜10月の昼": rd("kiri_slope_cloud_100m_kyushu_may_oct", "day_total_may_oct", b), "11〜4月の昼": rd("kiri_slope_cloud_100m_kyushu_nov_apr", "day_total_nov_apr", b)}; lim = np.nanpercentile(np.stack(list(A.values())), [1, 99]); fig, ax = plt.subplots(1, 2, figsize=(19, 15.2), dpi=88, layout="constrained")
for y, (t, a) in zip(ax, A.items()): im = y.imshow(a, extent=(b[0], b[2], b[1], b[3]), cmap=SEQ, vmin=lim[0], vmax=lim[1], interpolation="antialiased"); y.set_aspect(1 / np.cos(np.radians(32))); y.set_xticks([]); y.set_yticks([]); y.set_title(t, fontsize=21, loc="left"); [v.set_visible(False) for v in y.spines.values()]
k = fig.colorbar(im, ax=ax, shrink=.45, location="bottom", pad=.01); k.outline.set_visible(False); k.ax.tick_params(length=0); k.set_label("低い雲がかかる割合（総量の推定、%）", fontsize=17); fig.suptitle("九州の昼の低い雲、100 m（V2.1）", fontsize=23); fig.savefig("pv/kyushu_100m_summer_winter.png", bbox_inches="tight"); print("OUT pictures", [x.name for x in Path("pv").iterdir()], "range", {t: np.nanpercentile(a, [1, 50, 99]).round(1).tolist() for t, a in A.items()})
