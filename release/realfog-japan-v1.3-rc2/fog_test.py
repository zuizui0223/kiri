"""Does fog matter for my species?   python fog_test.py survey.csv
survey.csv needs: lon, lat, presence (1 = found, 0 = looked for and not found), elevation (m). Optional: mountain (a name), and any other numeric columns (temperature, rain), which are taken into account.
The fog of May to October is read from the map. The uncertainty is worked out by leaving out one mountain at a time."""
import sys
import numpy as np, pandas as pd, rasterio
from scipy.stats import t as student


def fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); w = np.maximum(p * (1 - p), 1e-8); step = np.linalg.solve((X * w[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p)); b = b + np.clip(step, -5, 5)
        if abs(step).max() < 1e-9: break
    return b


def fog_test(d, fog="RealFog_Japan_v1.3-rc2_fog.tif"):
    d = d.copy()
    if "fog" not in d:
        with rasterio.open(fog) as f: v = np.array([x[0] for x in f.sample(d[["lon", "lat"]].to_numpy())], float)
        d["fog"] = np.where(v == 65535, np.nan, v * 1e-4)                    # no value below 600 m
    if "mountain" not in d: d["mountain"] = [f"{a}_{b}" for a, b in zip((d.lat // .2).astype(int), (d.lon // .2).astype(int))]
    n0 = len(d); d = d.dropna(subset=["fog", "elevation", "presence"]); more = [c for c in d.select_dtypes("number") if c not in ("lon", "lat", "presence", "elevation", "fog")]; x = np.log(d.fog.clip(1e-4, .9999) / (1 - d.fog.clip(1e-4, .9999))); z = lambda v: (v - v.mean()) / v.std()
    X = np.column_stack([z(x), z(d.elevation), z(d.elevation) ** 2, *[z(d[c]) for c in more], np.ones(len(d))]); y = d.presence.to_numpy(float); m = d.mountain.to_numpy(); u = np.unique(m); M = len(u)
    if M < 20: return dict(answer=f"山が足りません（{M}）。20以上の山で調べてください", mountains=M, sites=len(d))
    b = fit(X, y)[0]; j = np.array([fit(X[m != k], y[m != k])[0] for k in u]); se = np.sqrt((M - 1) / M * ((j - b) ** 2).sum()); p = 2 * student.sf(abs(b) / se, M - 1); q = student.ppf(.975, M - 1) * se
    return dict(answer="はっきりしない" if p >= .05 else "霧の多い山ほど、いる" if b > 0 else "霧の少ない山ほど、いる", odds_ratio=round(float(np.exp(b)), 2), low95=round(float(np.exp(b - q)), 2), high95=round(float(np.exp(b + q)), 2), p=round(float(p), 4), mountains=M, sites=len(d), no_fog_value=n0 - len(d), also_in_the_model=["elevation", *more])


if __name__ == "__main__":
    for k, v in fog_test(pd.read_csv(sys.argv[1])).items(): print(f"{k}: {v}")
