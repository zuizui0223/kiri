"""Pictures for a visual check of V1.3.2 next to V1.3.1 (10:30)."""
import numpy as np, rasterio as rio
from pathlib import Path
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 13}); Path("pv").mkdir(exist_ok=True); SEQ = LC.from_list("s", ["#f1f5fb", "#b7d0f1", "#6fa3e4", "#2a6fc9", "#123f7a"]); DIV = LC.from_list("d", ["#1c5cab", "#86b6ef", "#e9e8e4", "#f0a57f", "#b8441c"])
def rd(d, f, n, b):  # noqa: E302
    with rio.open(Path(d) / f) as s: k = 1 if n is None else s.descriptions.index(n) + 1; a = s.read(k, window=rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths()).astype(np.float32); return np.where(a == 65535, np.nan, a * .01)
for nm, b in {"okuchichibu": (138.55, 35.7, 139.1, 36.1), "echigo": (138.75, 36.75, 139.25, 37.2), "yakushima": (130.35, 30.2, 130.7, 30.5)}.items():
    P = [rd("z131", "kiri_slope_cloud_500m.tif", "warm_1030", b), rd("pkg", "kiri_slope_cloud_500m.tif", "warm_1030", b), rd("z131", "kiri_slope_cloud_100m.tif", None, b), rd("pkg", "kiri_slope_cloud_100m.tif", None, b)]; v = np.nanquantile(np.concatenate([p.ravel() for p in P]), [.01, .99]); fig, ax = plt.subplots(2, 2, figsize=(12, 10.5), layout="constrained")
    for a, p, t in zip(ax.ravel(), P, ("V1.3.1 500 m", "V1.3.2 500 m", "V1.3.1 100 m", "V1.3.2 100 m")): im = a.imshow(p, cmap=SEQ, vmin=v[0], vmax=v[1], interpolation="nearest", aspect=1 / np.cos(np.radians(b[1]))); a.set_title(t, loc="left"); a.axis("off")
    fig.colorbar(im, ax=ax, shrink=.5, label="10:30の低い雲（%）"); fig.savefig(f"pv/{nm}.png", dpi=75); plt.close(fig)
b = (128.6, 30, 146, 45.6); d = rd("pkg", "kiri_slope_cloud_500m.tif", "warm_1030", b) - rd("z131", "kiri_slope_cloud_500m.tif", "warm_1030", b); fig, ax = plt.subplots(figsize=(9, 10), layout="constrained"); im = ax.imshow(d[::2, ::2], cmap=DIV, vmin=-2.5, vmax=2.5, aspect=1.25, interpolation="nearest"); ax.axis("off"); ax.set_title("V1.3.2 − V1.3.1（10:30、ポイント）", loc="left"); fig.colorbar(im, ax=ax, shrink=.5); fig.savefig("pv/change_japan.png", dpi=80)
H = "kiri_slope_cloud_hourly_500m.tif"  # noqa: E305
def rh(d, n, b):  # noqa: E302
    with rio.open(Path(d) / H) as s: a = s.read(s.descriptions.index(n) + 1, window=rio.windows.from_bounds(*b, s.transform).round_offsets().round_lengths()).astype(np.float32); return np.where(a == -32768, np.nan, a * .01)
for nm, b in {"okhotsk_coast": (142.3, 44.4, 143.3, 45.2), "daisetsu": (142.4, 43.2, 143.3, 43.9)}.items():
    P = [rd("z131", "kiri_slope_cloud_500m.tif", "warm_1030", b), rh("z131", "low_1000", b), rh("pkg", "low_1000", b)]; v = np.nanquantile(P[0], [.01, .99]); v = [max(0, v[0] - 12), v[1] + 6]; fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    for a, p, t in zip(ax, P, ("ひまわり 10:30", "GK2A 10時 V1.3.1（誤りあり）", "GK2A 10時 V1.3.2（修正）")): a.set_facecolor("#d9d6cf"); im = a.imshow(p, cmap=SEQ, vmin=v[0], vmax=v[1], interpolation="nearest", aspect=1 / np.cos(np.radians(b[1]))); a.set_title(t, loc="left"); a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=.7, label="低い雲（%）"); fig.savefig(f"pv/{nm}.png", dpi=75); plt.close(fig)
