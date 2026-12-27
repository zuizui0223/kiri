"""Picture of the total estimate next to the visible frequency."""
import numpy as np, rasterio as rio
from pathlib import Path
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 13}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#f1f5fb", "#b7d0f1", "#6fa3e4", "#2a6fc9", "#123f7a"]); b = (128.6, 30, 146, 45.6)
def rd(p, n, b):  # noqa: E302
    with rio.open(p) as s: a = s.read(s.descriptions.index(n) + 1, window=rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths()).astype(np.float32); return np.where(a == s.nodata, np.nan, a * .01)
P = [rd("pkg/kiri_slope_cloud_500m.tif", "warm", b), rd("pkg/kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate", b), rd("pkg/kiri_slope_cloud_500m_total_estimate.tif", "part_estimated_under_high_cloud", b)]; fig, ax = plt.subplots(1, 3, figsize=(20, 8.4), layout="constrained")
for a, p, t in zip(ax, P, ("見えた低い雲（warm、%）", "低い雲の総量の推定（V1.6、%）", "そのうち上空の雲の下と推定した分（%）")): v = np.nanquantile(p, [.01, .99]); im = a.imshow(p[::2, ::2], cmap=SEQ, vmin=v[0], vmax=v[1], aspect=1.25, interpolation="nearest"); a.set_title(t, loc="left"); a.axis("off"); fig.colorbar(im, ax=a, shrink=.55)
fig.savefig("pv/total.png", dpi=62)
