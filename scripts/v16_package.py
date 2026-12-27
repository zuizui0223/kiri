"""V1.6: the public V1.5 files plus the estimate of the total low-cloud amount (docs/SYNOP_LOW_PLAN.md). Run with z15 and syn; argument: output folder."""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio, rasterio.shutil  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parent)); import slope_japan as sj  # noqa: E402,E702
A, B = .570, .107; o = Path(sys.argv[1]); KEEP = {"README.md", "ATTRIBUTION.md", "CITATION.cff", "LICENSE.txt", "example.py", "example.R", "SHA256SUMS.txt"}
F = json.load(open("syn/formula.json")); assert F["elevation"] and abs(F["a"] - A) < 5e-4 and abs(F["b"] - B) < 5e-4 and json.load(open("syn/verdict_unused.json"))["ok"]
for x in Path("z15").iterdir():
    if x.name not in KEEP: shutil.copy(x, o / x.name)
with rio.open("z15/kiri_slope_cloud_500m.tif") as s: P = s.profile; b = {k: (lambda a: np.where(a == 65535, np.nan, a * 1e-4))(s.read(s.descriptions.index(k) + 1).astype(np.float32)) for k in ("warm", "warm_high", "warm_corrected")}
with rio.open("z15/kiri_slope_cloud_500m_quality.tif") as s: z = s.read(4).astype(np.float32) * 20; ok = s.read(1)
add = b["warm_high"] * (A + B * np.clip(z / 1000, 0, 2)); tot = b["warm"] + add; assert np.nanmax(tot) <= 1; n = "kiri_slope_cloud_500m_total_estimate.tif"
with rio.open("t.tif", "w", driver="GTiff", width=P["width"], height=P["height"], count=2, dtype="uint16", crs=P["crs"], transform=P["transform"], nodata=65535, compress="deflate") as f:
    for i, (x, d) in enumerate(((tot, "total_low_cloud_estimate"), (add, "part_estimated_under_high_cloud")), 1): f.write(np.where(np.isfinite(x), np.round(np.nan_to_num(x) * 1e4), 65535).astype(np.uint16), i); f.set_band_description(i, d)
    f.scales = [1e-4, 1e-4]
rio.shutil.copy("t.tif", o / n, driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")
v = np.isfinite(tot); hill = z >= 200; k = v & (ok == 1); r = lambda x: pd.Series(x).rank().to_numpy(); t = lambda x: x >= np.quantile(x, .75); print("OUT pixels", int(v.sum()), "mean total %.1f%%, warm %.1f%%, range %.1f-%.1f%%" % (100 * tot[v].mean(), 100 * b["warm"][v].mean(), 100 * tot[v].min(), 100 * tot[v].max()), "above 2,000 m", int((v & (z > 2000)).sum()))  # noqa: E731
print("OUT checked mountain cells: rank correlation warm-total %.3f, warm_corrected-total %.3f, top quarter of warm kept %.3f" % (np.corrcoef(r(b["warm"][k]), r(tot[k]))[0, 1], np.corrcoef(r(b["warm_corrected"][k]), r(tot[k]))[0, 1], (t(b["warm"][k]) & t(tot[k])).sum() / t(b["warm"][k]).sum()))
u, w = sj.local_diff(np.where(v, b["warm"], np.nan), z, hill), sj.local_diff(np.where(v, tot, np.nan), z, hill); q = np.isfinite(u + w); print("OUT equal-elevation differences, warm against total: r %.3f" % np.corrcoef(u[q], w[q])[0, 1])
for a, c in ((0, 200), (200, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 3800)): m = v & (z >= a) & (z < c); print("OUT", f"{a}-{c} m", "warm %.1f total %.1f warm_corrected %.1f" % tuple(100 * np.nanmean(x[m]) for x in (b["warm"], tot, b["warm_corrected"])))
T = [("fitting, box left out", "lowland (below 400 m)", 57, 2.62, .40), ("fitting, box left out", "mountains (420-1,946 m)", 12, 2.06, .62), ("not used for fitting", "4-357 m", 75, 3.00, .78)]; pd.DataFrame(T, columns=["stations_role", "elevation", "stations", "mean_absolute_error_points", "bias_points"]).to_csv(o / "validation_total_estimate.csv", index=False)
