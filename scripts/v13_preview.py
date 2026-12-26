"""Look at the V1.3 files next to the public V1.2 ones: numbers for the README and pictures for a visual check."""
import numpy as np, rasterio as rio
from pathlib import Path
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E702
A, B = Path("pkg"), Path("v12z"); Path("pv").mkdir(exist_ok=True)
def rd(d, f, n=None, w=None):  # noqa: E302
    with rio.open(d / f) as s: b = 1 if n is None else s.descriptions.index(n) + 1; a = s.read(b, window=w).astype(np.float32); a[a == s.nodata] = np.nan; return a * (s.scales[b - 1] or 1)
q3, q2 = (rd(d, "kiri_slope_cloud_500m_quality.tif") for d in (A, B)); w3, w2 = (rd(d, "kiri_slope_cloud_500m.tif", "warm") for d in (A, B)); c3, h3 = (rd(A, "kiri_slope_cloud_500m.tif", n) for n in ("warm_corrected", "warm_high")); d3, d2 = (rd(d, "kiri_slope_cloud_500m_equal_elevation_difference.tif") for d in (A, B)); m = (q3 == 1) & np.isfinite(w3 + c3 + h3); x, y = w3[m], c3[m]; top = x >= np.quantile(x, .75)
print("OUT sensitivity n", len(x), "median warm %.2f corrected %.2f hidden %.2f" % tuple(100 * np.median(v) for v in (x, y, h3[m])), "rank r %.3f" % spearmanr(x, y)[0], "top quarter kept %.1f%%" % (100 * (y >= np.quantile(y, .75))[top].mean()))
k = np.isfinite(d3) & np.isfinite(d2); print("OUT V1.3 against V1.2: difference layer r %.3f" % np.corrcoef(d3[k], d2[k])[0, 1], "warm mean %.4f %.4f" % (np.nanmean(w3[q3 > 0]), np.nanmean(w2[q2 > 0])), "valid", int(np.isfinite(w3).sum()), int(np.isfinite(w2).sum()), "pass pixels", int((q3 == 1).sum()), int((q2 == 1).sum()), "max abs diff %.3f" % np.nanmax(abs(w3 - w2)))
for n in ("warm_0800", "warm_1500", "warm_1030"):
    for nm, (la, lo) in {"chubu": (36.7, 137.2), "kii": (34.5, 135.6), "yaku": (30.6, 130.2)}.items():
        s = rio.windows.from_bounds(lo, la - .9, lo + 1.1, la, rio.open(A / "kiri_slope_cloud_500m.tif").transform).round_offsets().round_lengths(); P = [rd(d, "kiri_slope_cloud_500m.tif", n, s) for d in (B, A)]; v = np.nanquantile(np.stack(P), [.01, .99]); fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
        for a, p, t in zip(ax, P, ("V1.2", "V1.3")): a.imshow(p, vmin=v[0], vmax=v[1], cmap="viridis", interpolation="nearest"); a.set_title(f"{t} {n} {nm}"); a.axis("off")
        fig.tight_layout(); fig.savefig(f"pv/{nm}_{n}.png", dpi=75); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(14, 7.5)); ax[0].imshow(w3[::3, ::3], cmap="viridis", vmin=0, vmax=.4, interpolation="nearest"); ax[0].set_title("V1.3 warm"); i = ax[1].imshow(100 * (w3 - w2)[::3, ::3], cmap="RdBu", vmin=-6, vmax=6, interpolation="nearest"); ax[1].set_title("V1.3 - V1.2 (points)"); fig.colorbar(i, ax=ax[1], shrink=.6); [a.axis("off") for a in ax]; fig.tight_layout(); fig.savefig("pv/japan.png", dpi=80)
with rio.open(A / "kiri_slope_cloud_100m.tif") as s: w = rio.windows.from_bounds(130.35, 30.2, 130.72, 30.5, s.transform).round_offsets().round_lengths()
fig, ax = plt.subplots(1, 2, figsize=(13, 5.8)); [(a.imshow(rd(d, "kiri_slope_cloud_100m.tif", None, w), cmap="viridis", vmin=.1, vmax=.4, interpolation="nearest"), a.set_title(t + " 100 m"), a.axis("off")) for a, d, t in zip(ax, (B, A), ("V1.2", "V1.3"))]; fig.tight_layout(); fig.savefig("pv/yaku_100m.png", dpi=75)
