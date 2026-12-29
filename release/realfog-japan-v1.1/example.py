"""Fog at survey points: python example.py points.csv   (columns lon, lat). Without a file, two summits and one lowland location are used."""
import sys
import numpy as np, pandas as pd, rasterio

pts = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else pd.DataFrame(dict(name=["Miyanoura", "Kuju", "Fukuoka city (lowland, no value)"], lon=[130.504, 131.244, 130.40], lat=[30.336, 33.085, 33.59]))
for name, label in (("fog", "fog"), ("fog_without_rain", "dryfog")):
    with rasterio.open(f"RealFog_Japan_v1.1_{name}.tif") as f:
        v = np.array(list(f.sample(pts[["lon", "lat"]].to_numpy())), float)
    v[v == 65535] = np.nan                                   # no value: below 600 m, or sea
    pts[label + "_may_oct"], pts[label + "_nov_apr"] = v[:, 0] * 1e-4, v[:, 1] * 1e-4
with rasterio.open("RealFog_Japan_v1.1_flag.tif") as f:
    pts["flag"] = [int(x[0]) for x in f.sample(pts[["lon", "lat"]].to_numpy())]
print(pts.round(3).to_string(index=False))
