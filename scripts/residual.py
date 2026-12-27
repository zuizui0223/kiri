"""Where the corrected GK2A layers still differ from Himawari by 10 points or more, and in which months (description only, docs/GK2A_FIX.md)."""
import glob, sys
from pathlib import Path
import numpy as np, rasterio as rio
from scipy.ndimage import label
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj
def rd(p, *n):
    with rio.open(p) as s: return [np.where((a := s.read(s.descriptions.index(k) + 1).astype(np.float32)) == s.nodata, np.nan, a * .01) for k in n]
q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; H = "kiri_slope_cloud_hourly_500m.tif"; hh = [f"low_{h:02d}00" for h in range(8, 16)]; G = np.stack(rd(f"pkg/{H}", *hh)); D = rd(f"pkg/{H}", "afternoon_minus_morning")[0]; W = np.stack(rd("z131/kiri_slope_cloud_500m.tif", "warm_0800", "warm_1200", "warm_1500")); E = G[[0, 4, 7]] - W; v = np.isfinite(E).all(0) & (z >= 200)
for k, n in enumerate(("8", "12", "15")): e = E[k][v]; print("OUT hour", n, "pixels", int(v.sum()), "above by 5/10/20:", int((e >= 5).sum()), int((e >= 10).sum()), int((e >= 20).sum()), "below by 5/10:", int((e <= -5).sum()), int((e <= -10).sum()), "sd %.2f" % e.std())
print("OUT D above 15 points", int((D > 15).sum()), "above 20", int((D > 20).sum()))
bad = v & ((E >= 10).any(0)); print("OUT pixels with 10 points or more at any of the three hours", int(bad.sum()), "elevation quantiles", np.quantile(z[bad], [.05, .25, .5, .75, .95]).round().tolist())
K, Q = (sum(np.load(f)[k].astype(np.float32) for f in sorted(glob.glob("ct/**/hr_*.npz", recursive=True))).sum(2) for k in "KQ"); b = bad[q["i"], q["j"]]; mid = (v & (np.abs(E) < 5).all(0))[q["i"], q["j"]] & (q["z"] >= np.median(z[bad]) - 300)
for n, m in (("those pixels", b), ("other high pixels", mid)): print("OUT", n, int(m.sum()), "GK2A frequency (%) by month at 8, 12, 15 h:", {k: (100 * K[a, [0, 4, 7]][:, m].sum(1) / np.maximum(Q[a, [0, 4, 7]][:, m].sum(1), 1)).round(1).tolist() for a, k in enumerate((5, 6, 7, 8, 9, 10))})
l, n = label(bad, np.ones((3, 3))); c = np.bincount(l.ravel())[1:]; print("OUT clusters", n)
for k in np.argsort(-c)[:30]: i, j = np.nonzero(l == k + 1); print("OUT", c[k], "px %.3fN %.3fE" % (sj.N - (i.mean() + .5) * sj.D, sj.W + (j.mean() + .5) * sj.D), "z %.0f" % z[i, j].mean(), "GK2A", G[:, i, j].mean(1).round(0).tolist(), "Himawari 8/12/15", W[:, i, j].mean(1).round(0).tolist())
