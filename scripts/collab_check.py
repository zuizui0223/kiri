"""Made-up surveys on the mountains of Kyushu for trying fog_ready.R with the published map: a species that likes fog, one that does not care, and places only. Not observations."""
import glob, sys
import numpy as np, pandas as pd, rasterio
g = np.random.default_rng(2701); f = rasterio.open(sys.argv[1]); v = f.read(1).astype(float); i, j = np.nonzero(v < 65535); lo, la = f.xy(i, j); d = pd.DataFrame(dict(lon=np.array(lo), lat=np.array(la), fog=v[i, j] * 1e-4)); d = d[d.lat.between(30, 33.9) & d.lon.between(129.3, 132.1)]
z = rasterio.open(glob.glob("land/**/*elev*.tif", recursive=True)[0]) if glob.glob("land/**/*elev*.tif", recursive=True) else None
d["m"] = (d.lat // .2).astype(int) * 10000 + (d.lon // .2).astype(int); q = d.m.value_counts(); S = pd.concat([x.sample(min(10, len(x)), random_state=1) for m, x in d.groupby("m") if q[m] >= 20]); x = np.log(S.fog / (1 - S.fog)); S["elevation"] = (1000 + 260 * (x - x.mean()) + g.normal(0, 140, len(S))).clip(600, 1950).round(); S["rain"] = (2500 + 600 * g.normal(size=len(S))).round()
u = {m: g.normal(0, .5) for m in S.m.unique()}; e = {m: g.normal(0, .46) for m in S.m.unique()}; t = x + S.m.map(e) + g.normal(0, .27, len(S)); h = (S.elevation - S.elevation.mean()) / S.elevation.std(); C = ["lon", "lat", "elevation", "rain"]
for n, b in (("likes_fog", 1.2), ("no_fog_effect", 0.)): S.assign(presence=(g.random(len(S)) < 1 / (1 + np.exp(-(b * (t - t.mean()) + .5 * h - .4 + S.m.map(u))))).astype(int))[C + ["presence"]].round(4).to_csv(f"{n}.csv", index=False)
S[C].round(4).to_csv("places_only.csv", index=False); S[C].head(40).round(4).to_csv("too_few.csv", index=False); print("OUT mountains", S.m.nunique(), "places", len(S))
