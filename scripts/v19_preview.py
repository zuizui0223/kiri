"""Pictures of V1.9 for a phone: low cloud by day and at night over Kyushu, and the difference. Run with pkg."""
from pathlib import Path
import numpy as np, rasterio as rio
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
import matplotlib.patheffects as pe
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 17}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#e4eefb", "#a9c8ef", "#6fa3e4", "#2a6fc9", "#0f3468"]); DIV = LC.from_list("d", ["#2a6fc9", "#a9c6ee", "#f4f4f1", "#f0b493", "#c2551b"]); [c.set_bad("#e9e9e4") for c in (SEQ, DIV)]


def rd(n, layer, b):
    with rio.open(f"pkg/{n}.tif") as s: w = rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths(); a = s.read(s.descriptions.index(layer) + 1, window=w).astype(np.float32); return np.where(a == s.nodata, np.nan, a * .01)


def draw(name, b, asp, size, places, title):
    D, N = rd("kiri_slope_cloud_500m_total_estimate", "total_low_cloud_estimate", b), rd("kiri_slope_cloud_500m_night", "night_total", b); X = N - D; lim = np.nanquantile(np.stack([D, N]), [.005, .995]); h = np.ceil(np.nanquantile(abs(X), .99)); fig, ax = plt.subplots(1, 3, figsize=size, layout="constrained")
    for a, x, t, c, v in ((ax[0], D, "昼（9〜15時）", SEQ, lim), (ax[1], N, "夜（1時半ごろ）", SEQ, lim), (ax[2], X, "夜 − 昼", DIV, (-h, h))): im = a.imshow(x, cmap=c, vmin=v[0], vmax=v[1], extent=(b[0], b[2], b[1], b[3]), aspect=asp, interpolation="nearest"); a.set_title(t, loc="left", fontsize=20); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False); fig.colorbar(im, ax=a, location="bottom", shrink=.85, label="低い雲の総量（%）" if c is SEQ else "ポイント（橙＝夜に多い）")
    for n, la, lo, dx, dy, ha in places:
        for a in ax[1:]: a.plot(lo, la, "o", ms=5, mfc="none", mec="#1d1d1b", mew=1.4); a.annotate(n, (lo, la), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=14, color="#1d1d1b", path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    fig.get_layout_engine().set(rect=(0, 0, 1, .93)); fig.text(.008, .965, title, fontsize=20, ha="left", va="center"); fig.savefig(f"pv/{name}.png", dpi=75); plt.close(fig)


draw("v19_kyushu_day_night", (129.3, 30.1, 132.15, 34.0), 1.18, (15.5, 9.6), (("人吉盆地", 32.21, 130.75, -8, -14, "right"), ("高千穂の谷", 32.71, 131.31, 10, 12, "left"), ("椎葉・諸塚の谷", 32.47, 131.20, 12, -10, "left"), ("屋久島", 30.34, 130.51, 14, 14, "left"), ("九重山", 33.09, 131.25, 8, 12, "left")), "九州の低い雲（5〜10月の推定。上空の雲の下も含む）")
draw("v19_japan_day_night", (128.6, 30.0, 146.0, 45.6), 1.25, (17, 8.6), (), "日本の低い雲（5〜10月の推定。上空の雲の下も含む）")
