"""Read the cloud layers at points (rasterio does not apply the scale by itself). pip install rasterio numpy"""
import numpy as np
import rasterio

points = [(130.505, 30.336), (138.727, 35.361)]          # longitude, latitude: Yakushima (Miyanoura-dake), Mt. Fuji


def read(path, layer=None):
    with rasterio.open(path) as src:
        band = 1 if layer is None else src.descriptions.index(layer) + 1
        v = np.array([x[0] for x in src.sample(points, indexes=band)], float)
        v[v == src.nodata] = np.nan
        return v * src.scales[band - 1]


quality = read("kiri_slope_cloud_500m_quality.tif", "cell_check_1ok_2untested_3failed_0below200m")
warm = read("kiri_slope_cloud_500m.tif", "warm")                        # frequency, May-October daytime (0-1)
total = read("kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate")   # includes low cloud estimated under high cloud
july, october = (read("kiri_slope_cloud_500m_total_by_month.tif", f"total_{m}") for m in ("jul", "oct"))   # one map per month, May to October
winter = read("kiri_slope_cloud_500m_nov_apr_day.tif", "day_total_nov_apr")            # November-April by day (nan where snow lies)
january = read("kiri_slope_cloud_500m_nov_apr_day_by_month.tif", "day_total_jan")      # one map per month, November to April
winter100 = read("kiri_slope_cloud_100m_kyushu_nov_apr.tif", "day_total_nov_apr")      # the same at 100 m, Kyushu only (nan elsewhere); May-October: kiri_slope_cloud_100m_kyushu_may_oct.tif, day_total_may_oct
night = read("kiri_slope_cloud_500m_night.tif", "night_total")           # total at about 01:30 local time
diff = read("kiri_slope_cloud_500m_equal_elevation_difference.tif")     # minus the local mean at the same elevation
fine = read("kiri_slope_cloud_100m.tif", "warm_1030")                   # 100 m, 10:30 local time
noon = read("kiri_slope_cloud_250m_early_afternoon.tif", "warm_1300")       # 250 m, about 13:00 local time
timing = read("kiri_slope_cloud_hourly_500m.tif", "afternoon_minus_morning")   # GK2A: mean of 13-15 h minus mean of 8-10 h (nan where snow remains in May)
for p, q, w, a, c, k, e, g, j, o, d, f, n, t in zip(points, quality, warm, total, winter, winter100, january, night, july, october, diff, fine, noon, timing):
    print(p, f"check={q:.0f} warm={w:.3f} total={a:.3f} winter={c:.3f} winter_100m={k:.3f} January={e:.3f} night={g:.3f} July={j:.3f} October={o:.3f} difference={d:+.3f} 100m_1030={f:.3f} 250m_1300={n:.3f} afternoon-morning={t:+.3f}")
