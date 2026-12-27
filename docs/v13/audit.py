"""Run in the extracted V1.3.2 directory: python /path/to/audit.py (numpy, scipy, rasterio, matplotlib). Writes sensitivity_by_cell.csv, kiri_v13_sensitivity.tif and comparison.jpg there."""
import csv
import numpy as np
import rasterio
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def read(name):
    with rasterio.open("kiri_slope_cloud_500m.tif") as s:
        i = s.descriptions.index(name) + 1
        assert s.scales[i - 1] == .0001
        a = s.read(i).astype("float32")
        a[a == s.nodata] = np.nan
        return a / 100, s.transform, s.profile


a, gt, prof = read("warm")
b, h = read("warm_corrected")[0], read("warm_high")[0]
with rasterio.open("kiri_slope_cloud_500m_quality.tif") as s:
    assert s.transform == gt
    mask = (s.read(1) == 1) & np.isfinite(a + b + h)
x, y = a[mask], b[mask]
upper = lambda v: v >= np.quantile(v, .75)  # noqa: E731
print("pixels", len(x), "median warm %.2f%%" % np.median(x), "median warm_corrected %.2f%%" % np.median(y), "median paired change %.2f points" % np.median(y - x), "hidden >= 50%%: %.2f%% of pixels" % (100 * (h[mask] >= 50).mean()), "rank correlation %.3f" % spearmanr(x, y)[0], "top quarter kept %.1f%%" % (100 * upper(y)[upper(x)].mean()))
prof.update(count=3, dtype="float32", nodata=-9999, compress="deflate", predictor=3, driver="GTiff", tiled=True)
prof.pop("interleave", None)
with rasterio.open("kiri_v13_sensitivity.tif", "w", **prof) as o:
    for i, (n, v) in enumerate([("warm_percent", a), ("upper_cloud_percent", h), ("conditional_minus_warm_pp", b - a)], 1):
        o.write(np.where(mask, v, -9999).astype("float32"), i)
        o.set_band_description(i, n)
with open("sensitivity_by_cell.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lat_sw", "lon_sw", "paired_pixels", "median_warm_pct", "median_conditional_pct", "median_change_pp", "spearman"])
    for row in csv.DictReader(open("validation_500m_cells.csv")):
        lat, lon = int(row["lat"]), int(row["lon"])
        i, j = round((lat + 1 - gt.f) / gt.e), round((lon - gt.c) / gt.a)
        s = np.s_[i:i + 200, j:j + 200]
        u, v = a[s][mask[s]], b[s][mask[s]]
        if len(u) > 1:
            w.writerow([lat, lon, len(u), *[round(float(z), 4) for z in (np.median(u), np.median(v), np.median(v - u), spearmanr(u, v)[0])]])
cmap = LinearSegmentedColormap.from_list("cloud", ["#c1dcd8", "#68b9ad", "#187b88", "#274979", "#322351"])
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), facecolor="#f6f8f8")
for ax, data, title, sub in zip(axes, (a, b), ("All valid observations", "Upper cloud excluded"), ("warm   /   Upper cloud counts as no visible low cloud", "warm_corrected   /   Upper-cloud observations excluded")):
    ax.set_facecolor("#f6f8f8")
    im = ax.imshow(data, extent=(gt.c, gt.c + gt.a * data.shape[1], gt.f + gt.e * data.shape[0], gt.f), aspect=1.19, cmap=cmap, vmin=0, vmax=60, interpolation="nearest")
    ax.set_axis_off()
    for t, py, size, c, k in ((title, .98, 15, "#142b43", "bold"), (sub, .91, 9, "#34516b", "normal"), ("Himawari-8/9 and GK2A   ·   May–October", .845, 9, "#34516b", "normal")):
        ax.text(.01, py, t, fontsize=size, color=c, weight=k, transform=ax.transAxes, va="top")
fig.subplots_adjust(left=.015, right=.985, top=.99, bottom=.13, wspace=.02)
cb = fig.colorbar(im, cax=fig.add_axes([.23, .086, .54, .021]), orientation="horizontal", extend="max", ticks=range(0, 61, 10))
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=9, length=2)
fig.text(.5, .012, "Daytime low-cloud frequency (%)    /    kiri slope cloud V1.3.2    ·    500 m grid", ha="center", fontsize=10, color="#142b43")
fig.savefig("comparison.jpg", dpi=135, pil_kwargs={"quality": 89, "optimize": True})
