"""Pictures for a visual check of V1.5."""
import numpy as np, rasterio as rio
from pathlib import Path
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 13}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#f1f5fb", "#b7d0f1", "#6fa3e4", "#2a6fc9", "#123f7a"]); DIV = LC.from_list("d", ["#1c5cab", "#86b6ef", "#e9e8e4", "#f0a57f", "#b8441c"])
def rd(p, n, b):  # noqa: E302
    with rio.open(p) as s: k = 1 if n is None else s.descriptions.index(n) + 1; a = s.read(k, window=rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths()).astype(np.float32); return np.where(a == s.nodata, np.nan, a * .01)
F5, F1, F2 = "pkg/kiri_slope_cloud_500m.tif", "pkg/kiri_slope_cloud_100m.tif", "pkg/kiri_slope_cloud_250m_early_afternoon.tif"
for nm, b in {"okuchichibu": (138.55, 35.7, 139.1, 36.1), "fuji_borders": (138.35, 35.2, 139.15, 35.7), "yakushima": (130.35, 30.2, 130.7, 30.5), "shiretoko": (144.8, 43.9, 145.4, 44.35)}.items():
    P = [rd(F5, "warm_1030", b), rd("z132/kiri_slope_cloud_100m.tif", None, b), rd(F1, None, b), (rd(F5, "warm_1200", b) + rd(F5, "warm_1500", b)) / 2, rd(F2, None, b)]; fig, ax = plt.subplots(2, 3, figsize=(17, 10), layout="constrained"); v = [np.nanquantile(np.concatenate([p.ravel() for p in q]), [.01, .99]) for q in (P[:3], P[3:])]
    for a, p, t, u in zip((*ax[0], *ax[1, :2]), P, ("朝10:30　500 m", "朝10:30　100 m（V1.3.2）", "朝10:30　100 m（V1.5）", "12時と15時の平均　500 m", "昼すぎ　250 m（V1.5、新規）"), (0, 0, 0, 1, 1)): im = a.imshow(p, cmap=SEQ, vmin=v[u][0], vmax=v[u][1], interpolation="nearest", aspect=1 / np.cos(np.radians(b[1]))); a.set_title(t, loc="left"); a.axis("off"); fig.colorbar(im, ax=a, shrink=.55)
    d = P[2] - P[1]; im = ax[1, 2].imshow(d, cmap=DIV, vmin=-2, vmax=2, interpolation="nearest", aspect=1 / np.cos(np.radians(b[1]))); ax[1, 2].set_title("朝100 m：V1.5 − V1.3.2（ポイント）", loc="left"); ax[1, 2].axis("off"); fig.colorbar(im, ax=ax[1, 2], shrink=.55); fig.savefig(f"pv/{nm}.png", dpi=62); plt.close(fig)
b = (128.6, 30, 146, 45.6); x = rd(F2, None, b); y = (rd(F5, "warm_1200", b) + rd(F5, "warm_1500", b)) / 2; h, w = y.shape; z = np.nanmean(x[:h * 2, :w * 2].reshape(h, 2, w, 2), (1, 3)) - y; fig, ax = plt.subplots(1, 2, figsize=(16, 9.5), layout="constrained"); im = ax[0].imshow(x[::4, ::4], cmap=SEQ, vmin=5, vmax=35, aspect=1.25); ax[0].set_title("昼すぎ 250 m版（%）", loc="left"); fig.colorbar(im, ax=ax[0], shrink=.5); im = ax[1].imshow(z[::2, ::2], cmap=DIV, vmin=-2, vmax=2, aspect=1.25, interpolation="nearest"); ax[1].set_title("250 m版 − 500 m版（12・15時）（ポイント）", loc="left"); fig.colorbar(im, ax=ax[1], shrink=.5); [a.axis("off") for a in ax]; fig.savefig("pv/japan_afternoon.png", dpi=70)
