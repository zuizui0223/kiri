"""Pictures of the monthly totals (Kyushu, Japan) and of the change from V1.6. Run with pkg and z16."""
import numpy as np, rasterio as rio
from pathlib import Path
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 15}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#e4eefb", "#a9c8ef", "#6fa3e4", "#2a6fc9", "#0f3468"]); DIV = LC.from_list("d", ["#2a6fc9", "#a9c6ee", "#f4f4f1", "#f0b493", "#c2551b"]); [c.set_bad("#dcdcd6") for c in (SEQ, DIV)]; MN = ("may", "jun", "jul", "aug", "sep", "oct"); T = "kiri_slope_cloud_500m_total_estimate.tif"
def rd(p, n, b):  # noqa: E302
    with rio.open(p) as s: a = s.read(s.descriptions.index(n) + 1, window=rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths()).astype(np.float32); return np.where(a == s.nodata, np.nan, a * .01)
for nm, b, st, asp, sz in (("kyushu", (129.2, 30.1, 132.2, 34.1), 1, 1.18, (19, 14)), ("japan", (128.6, 30, 146, 45.6), 4, 1.25, (20, 12.5))):
    X = [rd("pkg/kiri_slope_cloud_500m_total_by_month.tif", f"total_{m}", b)[::st, ::st] for m in MN]; S = rd(f"pkg/{T}", "total_low_cloud_estimate", b)[::st, ::st]; O = rd(f"z16/{T}", "total_low_cloud_estimate", b)[::st, ::st]; lim = np.nanquantile(np.stack(X), [.005, .995]); fig, ax = plt.subplots(2, 4, figsize=sz, layout="constrained")
    for a, x, t in zip(ax.ravel()[[0, 1, 2, 4, 5, 6, 3]], [*X, S], [*(f"{m}月" for m in range(5, 11)), "5〜10月の平均"]): im = a.imshow(x, cmap=SEQ, vmin=lim[0], vmax=lim[1], aspect=asp, interpolation="nearest"); a.set_title(t, loc="left")
    d = S - O; h = np.ceil(np.nanquantile(abs(d), .995)); i2 = ax[1, 3].imshow(d, cmap=DIV, vmin=-h, vmax=h, aspect=asp, interpolation="nearest"); ax[1, 3].set_title("5〜10月：V1.6からの変化", loc="left"); [(a.set_xticks([]), a.set_yticks([]), a.spines[:].set_visible(False)) for a in ax.ravel()]; fig.colorbar(im, ax=ax[:, :3], shrink=.6, location="bottom", label="昼の低い雲の総量の推定（%）"); fig.colorbar(i2, ax=ax[:, 3], shrink=.8, location="bottom", label="ポイント"); fig.savefig(f"pv/{nm}.png", dpi=66)
