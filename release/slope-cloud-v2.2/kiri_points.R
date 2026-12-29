# Read every kiri slope cloud layer at your survey points. The points stay on your computer.
#   Rscript kiri_points.R points.csv out.csv [folder with the GeoTIFF files]
# points.csv: columns lon and lat (degrees, WGS84); any other column is kept. Optional: uncertainty_m (position error in metres).
# 500 m layers are means of 3 x 3 pixels (about 1.5 km); 100 m and 250 m layers are the pixel at the point. install.packages("terra")
suppressPackageStartupMessages(library(terra))
a <- commandArgs(TRUE); folder <- if (length(a) > 2) a[3] else "."
d <- read.csv(a[1], check.names = FALSE, fileEncoding = "UTF-8-BOM"); names(d) <- trimws(names(d))
p <- function(f) file.path(folder, f)
pixel <- function(r) extract(r, cbind(d$lon, d$lat))[, 1]
mean3 <- function(r) {                                         # mean of the 3 x 3 pixels around each point
  rw <- rowFromY(r, d$lat); cl <- colFromX(r, d$lon); s <- matrix(NA_real_, nrow(d), 9); k <- 0
  for (i in -1:1) for (j in -1:1) { k <- k + 1; x <- rw + i; y <- cl + j; ok <- !is.na(x) & !is.na(y) & x >= 1 & x <= nrow(r) & y >= 1 & y <= ncol(r); if (any(ok)) s[ok, k] <- r[cellFromRowCol(r, x[ok], y[ok])][, 1] }
  v <- rowMeans(s, na.rm = TRUE); v[is.nan(v)] <- NA; v
}
layers <- list(
  list("kiri_slope_cloud_500m.tif", c("warm", "warm_corrected", "warm_high", "warm_0800", "warm_1030", "warm_1200", "warm_1500"), "visible_", mean3),
  list("kiri_slope_cloud_500m_equal_elevation_difference.tif", NULL, "equal_elevation_difference", mean3),
  list("kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate", "total_may_oct", mean3),
  list("kiri_slope_cloud_500m_total_by_month.tif", paste0("total_", c("may", "jun", "jul", "aug", "sep", "oct")), "", mean3),
  list("kiri_slope_cloud_500m_total_morning_afternoon.tif", c("total_0900", "total_1500"), "", mean3),
  list("kiri_slope_cloud_500m_night.tif", c("night_low", "night_high", "night_total"), "", mean3),
  list("kiri_slope_cloud_500m_night_by_month.tif", paste0("night_total_", c("may", "jun", "jul", "aug", "sep", "oct")), "", mean3),
  list("kiri_slope_cloud_500m_night_equal_elevation_difference.tif", NULL, "equal_elevation_difference_night", mean3),
  list("kiri_slope_cloud_500m_nov_apr_day.tif", c("day_low_nov_apr", "day_high_nov_apr", "day_total_nov_apr"), "", mean3),
  list("kiri_slope_cloud_500m_nov_apr_day_by_month.tif", paste0("day_total_", c("nov", "dec", "jan", "feb", "mar", "apr")), "", mean3),
  list("kiri_slope_cloud_500m_nov_apr_equal_elevation_difference.tif", NULL, "equal_elevation_difference_nov_apr_day", mean3),
  list("kiri_slope_cloud_hourly_500m.tif", "afternoon_minus_morning", "visible_", mean3),
  list("kiri_slope_cloud_100m.tif", NULL, "visible_100m_1030", pixel),
  list("kiri_slope_cloud_100m_equal_elevation_difference.tif", NULL, "equal_elevation_difference_100m_1030", pixel),
  list("kiri_slope_cloud_100m_japan_may_oct.tif", c("day_low_may_oct", "day_total_may_oct"), "_100m", pixel),
  list("kiri_slope_cloud_100m_japan_may_oct_equal_elevation_difference.tif", NULL, "equal_elevation_difference_100m_may_oct_day", pixel),
  list("kiri_slope_cloud_100m_japan_nov_apr.tif", c("day_low_1030_nov_apr", "day_low_nov_apr", "day_total_nov_apr"), "_100m", pixel),
  list("kiri_slope_cloud_100m_japan_nov_apr_equal_elevation_difference.tif", NULL, "equal_elevation_difference_100m_nov_apr_day", pixel),
  list("kiri_slope_cloud_250m_early_afternoon.tif", NULL, "visible_250m_1300", pixel),
  list("kiri_slope_cloud_250m_early_afternoon_equal_elevation_difference.tif", NULL, "equal_elevation_difference_250m_1300", pixel))
for (x in layers) {
  if (!file.exists(p(x[[1]]))) { cat("not found, skipped:", x[[1]], "\n"); next }
  r <- rast(p(x[[1]])); b <- x[[2]]
  if (is.null(b)) d[[x[[3]]]] <- round(x[[4]](r[[1]]), 4) else for (n in b) d[[if (x[[3]] == "_100m") paste0(n, x[[3]]) else if (x[[3]] %in% c("visible_", "")) paste0(x[[3]], n) else x[[3]]]] <- round(x[[4]](r[[n]]), 4)
}
q <- rast(p("kiri_slope_cloud_500m_quality.tif")); check <- pixel(q[[1]]); d$elevation_500m <- pixel(q[[4]]) * 20; land <- pixel(rast(p("kiri_slope_cloud_100m_quality.tif"))[[1]])
dark <- pixel(rast(p("kiri_slope_cloud_500m_night_quality.tif"))[[1]]); landw <- pixel(rast(p("kiri_slope_cloud_100m_japan_nov_apr_quality.tif"))[[1]])
cq <- rast(p("kiri_slope_cloud_500m_nov_apr_quality.tif")); cold <- pixel(cq[[1]]); snow <- pixel(cq[[2]]); snow[!is.na(snow) & snow == 255] <- NA
lands <- pixel(rast(p("kiri_slope_cloud_100m_japan_may_oct_quality.tif"))[[1]])
d$land_100m_may_oct <- c("forest", "other_land", "forest_without_modis", "value_of_500m")[replace(lands, !(lands %in% 1:4), NA)]
d$check_500m <- c("below_200m", "ok", "untested", "failed")[check + 1]; d$check_night <- c("below_200m", "ok", "untested", "failed")[dark + 1]; d$check_nov_apr_day <- c("below_200m_or_no_value", "ok", "untested", "failed")[cold + 1]; d$snow_mark_percent <- snow; d$land_100m <- c("forest", "other_land", "forest_without_modis")[replace(land, !(land %in% 1:3), NA)]; d$land_100m_nov_apr <- c("forest", "other_land", "forest_from_terrain", "value_of_500m")[replace(landw, !(landw %in% 1:4), NA)]
u <- if ("uncertainty_m" %in% names(d)) as.numeric(d$uncertainty_m) else rep(NA_real_, nrow(d)); yes <- function(x) !is.na(x) & x
notes <- data.frame(ifelse(is.na(d$visible_warm), "outside the map (sea or outside Japan)", ""), ifelse(yes(check == 3), "cell failed the check: do not use", ""), ifelse(yes(dark == 3), "cell failed the check at night: do not use the night layers", ""), ifelse(!is.na(d$visible_warm) & is.na(d$day_low_nov_apr), "no daytime value for November-April because of snow", ""), ifelse(yes(cold == 3), "cell failed the check for November-April: do not use those layers", ""), ifelse(yes(u > 100), "position too uncertain for the 100 m map", ""), ifelse(yes(u > 250), "and for the 250 m map", ""), ifelse(yes(u > 1500), "and for the 500 m layers", ""), ifelse(d$lat < 30, "monthly totals not better than the May-October total here", ""))
d$note <- apply(notes, 1, function(z) paste(z[z != ""], collapse = "; "))
write.csv(d, a[2], row.names = FALSE, na = "", fileEncoding = "UTF-8"); cat(nrow(d), "points written to", a[2], "\n")
