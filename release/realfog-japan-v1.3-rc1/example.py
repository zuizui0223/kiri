"""Fog at survey points with the range: python example.py points.csv   (columns lon, lat). Without a file, three places are used."""
import sys
import numpy as np, pandas as pd, rasterio

pts = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else pd.DataFrame(dict(name=["Miyanoura", "Kuju", "Fukuoka city (lowland, no value)"], lon=[130.504, 131.244, 130.40], lat=[30.336, 33.085, 33.59]))
xy = pts[["lon", "lat"]].to_numpy()


def read(layer, band=1, scale=1e-4, missing=65535):
    with rasterio.open(f"RealFog_Japan_v1.3-rc1_{layer}.tif") as f:
        v = np.array([x[band - 1] for x in f.sample(xy)], float)
    v[v == missing] = np.nan                                 # no value: below 600 m, or sea
    return v * scale


pts["fog_may_oct"], pts["low68"], pts["high68"] = read("fog"), read("range68", 1), read("range68", 2)
pts["fog_nov_apr"], pts["dryfog_may_oct"] = read("fog", 2), read("fog_without_rain")
pts["method"], pts["local_weight"] = read("method", scale=1, missing=0), read("local_weight")
s, x = read("uncertainty_logodds"), np.log(pts.fog_may_oct / (1 - pts.fog_may_oct))      # the same shift for the whole mountain, not pixel by pixel
pts["low95"], pts["high95"] = 1 / (1 + np.exp(-(x - 2.11 * s))), 1 / (1 + np.exp(-(x + 2.11 * s)))
print(pts.round(3).to_string(index=False))
