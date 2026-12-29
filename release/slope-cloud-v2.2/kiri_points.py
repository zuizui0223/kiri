"""Read every kiri slope cloud layer at your survey points. The points stay on your computer.

python kiri_points.py points.csv out.csv [folder with the GeoTIFF files]
points.csv: columns lon and lat (degrees, WGS84); any other column is kept. Optional: uncertainty_m (position error in metres).
500 m layers are means of 3 x 3 pixels (about 1.5 km); 100 m and 250 m layers are the pixel at the point. pip install rasterio numpy pandas
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio

F = [("kiri_slope_cloud_500m.tif", ["warm", "warm_corrected", "warm_high", "warm_0800", "warm_1030", "warm_1200", "warm_1500"], "visible_", 1),
     ("kiri_slope_cloud_500m_equal_elevation_difference.tif", None, "equal_elevation_difference", 1),
     ("kiri_slope_cloud_500m_total_estimate.tif", ["total_low_cloud_estimate"], "total_may_oct", 1),
     ("kiri_slope_cloud_500m_total_by_month.tif", ["total_may", "total_jun", "total_jul", "total_aug", "total_sep", "total_oct"], "", 1),
     ("kiri_slope_cloud_500m_total_morning_afternoon.tif", ["total_0900", "total_1500"], "", 1),
     ("kiri_slope_cloud_500m_night.tif", ["night_low", "night_high", "night_total"], "", 1),
     ("kiri_slope_cloud_500m_night_by_month.tif", ["night_total_may", "night_total_jun", "night_total_jul", "night_total_aug", "night_total_sep", "night_total_oct"], "", 1),
     ("kiri_slope_cloud_500m_night_equal_elevation_difference.tif", None, "equal_elevation_difference_night", 1),
     ("kiri_slope_cloud_500m_nov_apr_day.tif", ["day_low_nov_apr", "day_high_nov_apr", "day_total_nov_apr"], "", 1),
     ("kiri_slope_cloud_500m_nov_apr_day_by_month.tif", ["day_total_nov", "day_total_dec", "day_total_jan", "day_total_feb", "day_total_mar", "day_total_apr"], "", 1),
     ("kiri_slope_cloud_500m_nov_apr_equal_elevation_difference.tif", None, "equal_elevation_difference_nov_apr_day", 1),
     ("kiri_slope_cloud_hourly_500m.tif", ["afternoon_minus_morning"], "visible_", 1),
     ("kiri_slope_cloud_100m.tif", None, "visible_100m_1030", 0), ("kiri_slope_cloud_100m_equal_elevation_difference.tif", None, "equal_elevation_difference_100m_1030", 0),
     ("kiri_slope_cloud_100m_japan_may_oct.tif", ["day_low_may_oct", "day_total_may_oct"], "_100m", 0), ("kiri_slope_cloud_100m_japan_may_oct_equal_elevation_difference.tif", None, "equal_elevation_difference_100m_may_oct_day", 0),
     ("kiri_slope_cloud_100m_japan_nov_apr.tif", ["day_low_1030_nov_apr", "day_low_nov_apr", "day_total_nov_apr"], "_100m", 0), ("kiri_slope_cloud_100m_japan_nov_apr_equal_elevation_difference.tif", None, "equal_elevation_difference_100m_nov_apr_day", 0),
     ("kiri_slope_cloud_250m_early_afternoon.tif", None, "visible_250m_1300", 0), ("kiri_slope_cloud_250m_early_afternoon_equal_elevation_difference.tif", None, "equal_elevation_difference_250m_1300", 0)]


def sample(src, band, lon, lat, k):
    row, col = np.floor((src.bounds.top - lat) / src.res[1]).astype(int), np.floor((lon - src.bounds.left) / src.res[0]).astype(int); v = np.full(len(lon), np.nan)
    for i, (r, c) in enumerate(zip(row, col)):
        if not (0 <= r < src.height and 0 <= c < src.width): continue
        a = src.read(band, window=((max(r - k, 0), min(r + k + 1, src.height)), (max(c - k, 0), min(c + k + 1, src.width)))).astype(float); a[a == src.nodata] = np.nan
        if np.isfinite(a).any(): v[i] = np.nanmean(a) * src.scales[band - 1]
    return v


def main(points, out, folder="."):
    d = pd.read_csv(points); d.columns = [c.strip() for c in d.columns]; lon, lat = d["lon"].to_numpy(float), d["lat"].to_numpy(float); folder = Path(folder)
    for f, bands, name, k in F:
        if not (folder / f).exists(): print("not found, skipped:", f); continue
        with rasterio.open(folder / f) as s:
            for b in bands or [None]: i = s.descriptions.index(b) + 1 if b else 1; d[b + name if name == "_100m" else name + (b if b and name in ("visible_", "") else "")] = sample(s, i, lon, lat, k).round(4)
    with rasterio.open(folder / "kiri_slope_cloud_500m_quality.tif") as s: check = sample(s, 1, lon, lat, 0); d["elevation_500m"] = (sample(s, 4, lon, lat, 0) * 20)
    with rasterio.open(folder / "kiri_slope_cloud_100m_quality.tif") as s: fine = sample(s, 1, lon, lat, 0)
    with rasterio.open(folder / "kiri_slope_cloud_100m_japan_nov_apr_quality.tif") as s: finew = sample(s, 1, lon, lat, 0)
    with rasterio.open(folder / "kiri_slope_cloud_500m_night_quality.tif") as s: dark = sample(s, 1, lon, lat, 0)
    with rasterio.open(folder / "kiri_slope_cloud_500m_nov_apr_quality.tif") as s: cold, snow = (sample(s, k, lon, lat, 0) for k in (1, 2)); snow[snow == 255] = np.nan
    with rasterio.open(folder / "kiri_slope_cloud_100m_japan_may_oct_quality.tif") as s: fines = sample(s, 1, lon, lat, 0)
    d["land_100m_may_oct"] = pd.Series(fines).map({1: "forest", 2: "other_land", 3: "forest_without_modis", 4: "value_of_500m"})
    d["check_500m"] = pd.Series(check).map({1: "ok", 2: "untested", 3: "failed", 0: "below_200m"}); d["check_night"] = pd.Series(dark).map({1: "ok", 2: "untested", 3: "failed", 0: "below_200m"}); d["check_nov_apr_day"] = pd.Series(cold).map({1: "ok", 2: "untested", 3: "failed", 0: "below_200m_or_no_value"}); d["snow_mark_percent"] = snow; d["land_100m"] = pd.Series(fine).map({1: "forest", 2: "other_land", 3: "forest_without_modis"}); d["land_100m_nov_apr"] = pd.Series(finew).map({1: "forest", 2: "other_land", 3: "forest_from_terrain", 4: "value_of_500m"}); note = [[] for _ in range(len(d))]; u = d["uncertainty_m"].to_numpy(float) if "uncertainty_m" in d else np.full(len(d), np.nan)
    for i in range(len(d)):
        if not np.isfinite(d["visible_warm"].iloc[i]): note[i].append("outside the map (sea or outside Japan)")
        if check[i] == 3: note[i].append("cell failed the check: do not use")
        if dark[i] == 3: note[i].append("cell failed the check at night: do not use the night layers")
        if np.isfinite(d["visible_warm"].iloc[i]) and not np.isfinite(d["day_low_nov_apr"].iloc[i]): note[i].append("no daytime value for November-April because of snow")
        if cold[i] == 3: note[i].append("cell failed the check for November-April: do not use those layers")
        if u[i] > 100: note[i].append("position too uncertain for the 100 m map")
        if u[i] > 250: note[i].append("and for the 250 m map")
        if u[i] > 1500: note[i].append("and for the 500 m layers")
        if lat[i] < 30: note[i].append("monthly totals not better than the May-October total here")
    d["note"] = ["; ".join(n) for n in note]; d.to_csv(out, index=False); print(len(d), "points written to", out)


if __name__ == "__main__": main(*sys.argv[1:])
