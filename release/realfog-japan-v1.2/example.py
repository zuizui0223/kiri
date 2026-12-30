"""Fog at survey points: python example.py points.csv   (columns lon, lat). Without a file, two summits and one lowland location are used."""
import sys
import numpy as np, pandas as pd, rasterio

pts = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else pd.DataFrame(dict(name=["Miyanoura", "Kuju", "Fukuoka city (lowland, no value)"], lon=[130.504, 131.244, 130.40], lat=[30.336, 33.085, 33.59]))
xy = pts[["lon", "lat"]].to_numpy()
for name, label in (("fog", "fog"), ("fog_without_rain", "dryfog")):
    with rasterio.open(f"RealFog_Japan_v1.2_{name}.tif") as f:
        v = np.array(list(f.sample(xy)), float)
    v[v == 65535] = np.nan                                   # no value: below 600 m, or sea
    pts[label + "_may_oct"], pts[label + "_nov_apr"] = v[:, 0] * 1e-4, v[:, 1] * 1e-4
for name in ("flag", "method"):                              # method: 1 as v1.1, 2 photographs, 3 Yakushima, 5 high Honshu (May-Oct), 7 Aso; 4, 6, 8 the same with photographs
    with rasterio.open(f"RealFog_Japan_v1.2_{name}.tif") as f:
        pts[name] = [int(x[0]) for x in f.sample(xy)]

def band(p, w):                                              # range for a mountain without photographs: w = 0.34 (two thirds) or 0.74 (95 %); the same shift for the whole mountain
    x = np.log(p / (1 - p)); return 1 / (1 + np.exp(-(x - w))), 1 / (1 + np.exp(-(x + w)))


pts["fog_may_oct_low95"], pts["fog_may_oct_high95"] = band(pts["fog_may_oct"], .74)
print(pts.round(3).to_string(index=False))
