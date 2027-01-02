"""How many public records of Theligonum japonicum fall where RealFog Japan v1.2 and slope cloud V2.2 have values; elevation from Copernicus DEM GLO-90. Aggregates only, no positions. Descriptive; no test of fog."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
sys.path.insert(0, str(Path(__file__).resolve().parent)); import theligonum as th
th.fetch(); d = pd.read_csv("th/th.csv"); d["a"] = np.where(d.unc.isna(), "not stated", np.where(d.unc <= 1000, "1 km or better", "1-5 km")); print("OUT accuracy", d.a.value_counts().to_dict())
def z(la, lo):
    s, e = int(np.floor(la)), int(np.floor(lo)); n = f"Copernicus_DSM_COG_30_N{s:02d}_00_E{e:03d}_00_DEM"
    if n not in D: D[n] = rio.open(f"/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif")
    return float(next(D[n].sample([(lo, la)]))[0])
D = {}; d["z"] = [z(a, b) for a, b in zip(d.lat, d.lon)]; G = lambda p: glob.glob(p, recursive=True)[0]  # noqa: E731
def at(f, b, s=1e-4):
    with rio.open(f) as r: v = np.array(list(r.sample(d[["lon", "lat"]].to_numpy(), b)), float); return np.where(np.isin(v, [r.nodata, 65535, -32768]), np.nan, v) * s
d["fog"] = at(G("fog/**/*v1.2_fog_by_month.tif"), [7, 8]).mean(1); c = G("sc/**/kiri_slope_cloud_500m_total_by_month.tif")
with rio.open(c) as r: print("OUT cloud layers", r.count, r.descriptions, r.nodata)
b = [n + 1 for n, t in enumerate(rio.open(c).descriptions) if t and any(k in t.lower() for k in ("jul", "aug", "month_07", "month_08", "_7", "_8", "07", "08"))][:2]; print("OUT bands", b); d["cloud"] = at(c, b).mean(1) if b else np.nan
S = d.lat.between(37.7, 38.4) & d.lon.between(138.1, 138.7); u = d.sort_values("unc").drop_duplicates("cell")
for t, x in (("all records", d), ("one per 5 km cell", u), ("accurate to 1 km, one per cell", u[u.unc <= 1000])):
    print(f"OUT {t}: n {len(x)} | elevation quantiles", x.z.quantile([0, .1, .25, .5, .75, .9, 1]).round().astype(int).tolist(), "| at or above 600 m %.0f%%" % (100 * (x.z >= 600).mean()), "| with a fog value %d (%.0f%%)" % (x.fog.notna().sum(), 100 * x.fog.notna().mean()), "| with a low-cloud value %d (%.0f%%)" % (x.cloud.notna().sum(), 100 * x.cloud.notna().mean()), "| Jul-Aug fog where it has one, median %.0f%%" % (100 * x.fog.median()))
print("OUT Sado records", int(S.sum()), "elevations", sorted(d.z[S].round().astype(int).tolist()))
with rio.open(G("fog/**/*v1.2_fog_by_month.tif")) as r:
    w = rio.windows.from_bounds(138.1, 37.7, 138.7, 38.4, r.transform); a = r.read([7, 8], window=w).astype(float); a[a == 65535] = np.nan; a = a.mean(0) * 1e-2; print("OUT Sado, cells with a fog value", int(np.isfinite(a).sum()), "(about %.0f km2)" % (np.isfinite(a).sum() * .5557 * .4385), "Jul-Aug fog median and range %.0f%% (%.0f-%.0f)" % (np.nanmedian(a), np.nanmin(a), np.nanmax(a)))
with rio.open(c) as r:
    w = rio.windows.from_bounds(138.1, 37.7, 138.7, 38.4, r.transform); a = r.read(b, window=w).astype(float); a[np.isin(a, [r.nodata, 65535, -32768])] = np.nan; a = a.mean(0) * 1e-2; print("OUT Sado, cells with a low-cloud value", int(np.isfinite(a).sum()), "Jul-Aug median and range %.0f%% (%.0f-%.0f)" % (np.nanmedian(a), np.nanmin(a), np.nanmax(a)))
