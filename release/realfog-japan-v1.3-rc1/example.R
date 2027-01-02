# Fog at survey points. terra applies the scale (0.0001) by itself: do not multiply again.
library(terra)
fog <- rast("RealFog_Japan_v1.3-rc1_fog.tif")           # 1 May-Oct, 2 Nov-Apr, 3 year
rng <- rast("RealFog_Japan_v1.3-rc1_range68.tif")       # low and high of May-Oct, Nov-Apr, year
met <- rast("RealFog_Japan_v1.3-rc1_method.tif")        # sum of 1 v1.1, 2 photographs, 4 Yakushima, 8 Aso, 16 station, 32 order
pts <- vect(data.frame(lon = c(130.504, 131.244), lat = c(30.336, 33.085)), geom = c("lon", "lat"), crs = "EPSG:4326")
print(cbind(extract(fog, pts), extract(rng, pts)[, 2:3], method = extract(met, pts)[, 2]))
