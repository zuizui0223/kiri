"""Pictures of V2.0: the twelve months over Kyushu, and the two half-years, day and night. Reads the published files in pkg/."""
from pathlib import Path
import numpy as np, rasterio as rio
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 15}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#eef4fc", "#b7d0f1", "#6fa3e4", "#2a6fc9", "#0f3468"]); DIV = LC.from_list("d", ["#2a6fc9", "#a9c6ee", "#f4f4f1", "#f0b493", "#c2551b"]); [c.set_bad("#dcdcd6") for c in (SEQ, DIV)]
SEA = "#f8f8f6"


def rd(f, n):
    with rio.open(f"pkg/{f}.tif") as s: a = s.read(s.descriptions.index(n) + 1).astype(np.float32); return np.where(a == s.nodata, np.nan, a * 1e-2)


def panel(a, x, land, t, cmap, lim, asp):
    a.imshow(np.where(land, np.nan, 1), cmap=LC.from_list("w", [SEA, SEA]), aspect=asp, interpolation="nearest", zorder=2); i = a.imshow(x, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect=asp, interpolation="nearest", zorder=1); a.set_title(t, loc="left"); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False); return i


def main():
    lat = 46 - (np.arange(4400) + .5) * .005; lon = 122 + (np.arange(5000) + .5) * .005; W = ("may", "jun", "jul", "aug", "sep", "oct"); C = ("nov", "dec", "jan", "feb", "mar", "apr"); F = {m: ("kiri_slope_cloud_500m_total_by_month", f"total_{m}") for m in W} | {m: ("kiri_slope_cloud_500m_nov_apr_day_by_month", f"day_total_{m}") for m in C}; J = dict(zip(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), range(1, 13)))
    with rio.open("pkg/kiri_slope_cloud_500m_total_estimate.tif") as s: land = s.read(1) < 65535
    for nm_, b, st, asp, size in (("kyushu", (129.2, 30.1, 132.2, 34.1), 2, 1.18, (17, 17.5)), ("japan", (128.6, 30, 146, 45.6), 6, 1.25, (20, 16))):
        w = np.s_[np.searchsorted(-lat, -b[3]):np.searchsorted(-lat, -b[1]):st, np.searchsorted(lon, b[0]):np.searchsorted(lon, b[2]):st]; X = {m: rd(*F[m])[w] for m in J}; lim = np.nanquantile(np.stack(list(X.values())), [.005, .995]); fig, ax = plt.subplots(3, 4, figsize=size, layout="constrained")
        for a, (m, k) in zip(ax.ravel(), J.items()): i = panel(a, X[m], land[w], f"{k}月", SEQ, lim, asp)
        fig.colorbar(i, ax=ax, shrink=.5, location="bottom", label="低い雲の総量の推定（昼、%）" + ("" if nm_ == "kyushu" else "。灰色は雪のため値なし")); fig.savefig(f"pv/v20_{nm_}_months.png", dpi=66, bbox_inches="tight", pad_inches=.15); plt.close(fig)
    w = np.s_[np.searchsorted(-lat, -34.1):np.searchsorted(-lat, -30.1), np.searchsorted(lon, 129.2):np.searchsorted(lon, 132.2)]; night = Path("pkg/kiri_slope_cloud_500m_nov_apr_night.tif").exists(); d = {"夏半年（5〜10月）の昼": rd("kiri_slope_cloud_500m_total_estimate", "total_low_cloud_estimate")[w], "冬半年（11〜4月）の昼": rd("kiri_slope_cloud_500m_nov_apr_day", "day_total_nov_apr")[w], "夏半年の夜（1時40分ごろ）": rd("kiri_slope_cloud_500m_night", "night_total")[w]}
    if night: d["冬半年の夜（1時40分ごろ）"] = rd("kiri_slope_cloud_500m_nov_apr_night", "night_total_nov_apr")[w]
    e = {"夏半年の昼：同じ標高での差": rd("kiri_slope_cloud_500m_equal_elevation_difference", "warm_minus_local_mean_at_same_elevation")[w], "冬半年の昼：同じ標高での差": rd("kiri_slope_cloud_500m_nov_apr_equal_elevation_difference", "day_low_nov_apr_minus_local_mean_at_same_elevation")[w], "夏半年の夜：同じ標高での差": rd("kiri_slope_cloud_500m_night_equal_elevation_difference", "night_low_minus_local_mean_at_same_elevation")[w]}
    if night: e["冬半年の夜：同じ標高での差"] = rd("kiri_slope_cloud_500m_nov_apr_equal_elevation_difference", "night_low_minus_local_mean_at_same_elevation")[w]
    n = len(d); fig, ax = plt.subplots(2, n, figsize=(5.4 * n, 15), layout="constrained"); lim = np.nanquantile(np.stack(list(d.values())), [.005, .995]); h = np.ceil(np.nanquantile(abs(np.stack(list(e.values()))), .985))
    for a, (t, x) in zip(ax[0], d.items()): i = panel(a, x, land[w], t, SEQ, lim, 1.18)
    for a, (t, x) in zip(ax[1], e.items()): j = panel(a, x, land[w], t, DIV, (-h, h), 1.18)
    fig.colorbar(i, ax=ax[0], shrink=.6, location="bottom", label="低い雲の総量の推定（%）"); fig.colorbar(j, ax=ax[1], shrink=.6, location="bottom", label="ポイント（橙＝まわりの同じ標高より多い。灰色は標高200 m未満）"); fig.savefig("pv/v20_kyushu_seasons.png", dpi=62, bbox_inches="tight", pad_inches=.15)


if __name__ == "__main__": main()
