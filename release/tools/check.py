"""Sanity checks of the package before release."""
import glob, rasterio as rio

for f in sorted(glob.glob("pkg/*.tif")):
    with rio.open(f) as s:
        for i, d in enumerate(s.descriptions, 1):
            a = s.read(i); v = a[a != s.nodata] if s.nodata is not None else a; x = v * s.scales[i - 1]; print("OUT", f[4:], d, "n", v.size, "min %.3f mean %.3f max %.3f" % (x.min(), x.mean(), x.max()))
            if s.scales[i - 1] != 1 and "difference" not in f and "minus" not in d: assert 0 <= x.min() and x.max() <= 1, (f, d)
        assert s.crs.to_epsg() == 4326
with rio.open("b/kiri_slope_cloud_v1_japan_100m.tif") as p, rio.open("pkg/kiri_slope_cloud_100m.tif") as q: assert q.count == 1 and (p.read(1) == q.read(1)).all() and q.descriptions[0] == "warm_1030"; print("OUT 100 m band identical", q.scales, q.nodata)
