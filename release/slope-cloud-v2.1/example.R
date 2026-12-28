# Read the cloud layers at points. terra applies the scale (0.0001) by itself. install.packages("terra")
library(terra)
pts <- vect(data.frame(lon = c(130.505, 138.727), lat = c(30.336, 35.361)), geom = c("lon", "lat"), crs = "EPSG:4326")
freq <- rast("kiri_slope_cloud_500m.tif")
diff <- rast("kiri_slope_cloud_500m_equal_elevation_difference.tif")
qual <- rast("kiri_slope_cloud_500m_quality.tif")[[1]]
print(names(freq))
print(data.frame(check = extract(qual, pts)[, 2], warm = extract(freq[["warm"]], pts)[, 2], difference = extract(diff, pts)[, 2]))
print(extract(rast("kiri_slope_cloud_500m_total_estimate.tif"), pts))      # total low cloud (estimate) and the part under high cloud
print(extract(rast("kiri_slope_cloud_500m_total_by_month.tif"), pts))    # the same total, one layer per month (May to October)
print(extract(rast("kiri_slope_cloud_500m_nov_apr_day.tif"), pts))       # November to April by day: visible low cloud, hidden share, total estimate (NA where snow lies)
print(extract(rast("kiri_slope_cloud_500m_nov_apr_day_by_month.tif"), pts))   # the same total, one layer per month (November to April)
print(extract(rast("kiri_slope_cloud_100m_kyushu_nov_apr.tif"), pts))    # the same at 100 m, Kyushu only: visible at 10:30, visible by day, total by day
print(extract(rast("kiri_slope_cloud_100m_kyushu_may_oct.tif"), pts))    # May to October by day at 100 m, Kyushu only: visible, total
print(extract(rast("kiri_slope_cloud_500m_night.tif"), pts))             # about 01:30: visible low cloud, hidden share, total estimate
hourly <- rast("kiri_slope_cloud_hourly_500m.tif")                      # GK2A, 08:00 to 15:00
print(extract(hourly, pts))
fine <- c(morning = extract(rast("kiri_slope_cloud_100m.tif"), pts)[, 2], early_afternoon = extract(rast("kiri_slope_cloud_250m_early_afternoon.tif"), pts)[, 2])
print(fine)                                                              # 100 m at 10:30, 250 m at about 13:00
# Use only the areas that passed the check, for example as a predictor in a distribution model
predictor <- mask(diff, qual, maskvalues = c(0, 2, 3))
