# Fog at survey points. terra applies the scale (0.0001) by itself: do not multiply again.
library(terra)
fog <- rast("RealFog_Japan_v1.1_fog.tif")               # 1 May-Oct, 2 Nov-Apr, 3 year
dry <- rast("RealFog_Japan_v1.1_fog_without_rain.tif")
pts <- vect(data.frame(lon = c(130.504, 131.244), lat = c(30.336, 33.085)), geom = c("lon", "lat"), crs = "EPSG:4326")
print(cbind(extract(fog, pts), extract(dry, pts)[, -1]))
