"""Is the Himawari image placed correctly on the ground? Clear-sky brightness against Sentinel-2 / Landsat, no clouds involved (docs/SLOPE_V12_FULL_PLAN.md)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, fine100 as ff, fine_japan as fj  # noqa: F401
from scipy.ndimage import uniform_filter

q = np.load("p/px.npz"); P = len(q["z"]); R = []; H = 3
for sat, mons in ((8, ("2021-08", "2021-09")), (9, ("2024-08", "2024-09"))):
    T = pd.to_datetime(np.concatenate([np.load(glob.glob(f"o/**/m_{m}.npz", recursive=True)[0])["t"] for m in mons]), format="ISO8601"); hr = np.asarray(T.hour)
    G = {h: np.full((sj.NR, sj.NC), np.nan, np.float32) for h in (23, 1, 3, 6)}
    for k, ix in enumerate(np.array_split(np.arange(P), sj.NCH)):
        a = np.concatenate([np.load(glob.glob(f"o/**/c{k}_{m}.npz", recursive=True)[0])["a"] for m in mons])
        for h in G: b = a[hr == h].copy(); b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); c = b[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), np.arange(len(ix))].astype(np.float32); G[h][q["i"][ix], q["j"][ix]] = np.where((n >= 25) & (c < 60), c, np.nan)
    for key, (_, w, s, e, n) in ff.RG.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); hh, ww = g["s2_clr"].shape; i, j = int(round((sj.N - n) / sj.D)), int(round((w - sj.W) / sj.D)); ag = lambda x: np.where(np.isfinite(y := x.reshape(hh // 5, 5, ww // 5, 5).mean((1, 3))), y, np.nan)  # noqa: E731
        for rn in ("s2_clr", "ls_clr"):
            r = ag(g[rn].astype(np.float32)); r = np.where(r < .3, r, np.nan)
            for h, M in G.items():
                m = np.isfinite(r) & np.logical_and.reduce([np.isfinite(M[i + dy:i + dy + hh // 5, j + dx:j + dx + ww // 5]) for dy in range(-H, H + 1) for dx in range(-H, H + 1)])
                if m.sum() < 400: continue
                def hp(x): b = uniform_filter(m.astype(float), 15); return (x - uniform_filter(np.where(m, x, 0), 15) / np.maximum(b, 1e-6))[m]
                rr = hp(np.nan_to_num(r)); X = np.array([[np.corrcoef(hp(np.nan_to_num(M[i + dy:i + dy + hh // 5, j + dx:j + dx + ww // 5])), rr)[0, 1] for dx in range(-H, H + 1)] for dy in range(-H, H + 1)]); a, b = np.unravel_index(X.argmax(), X.shape)
                if not (0 < a < 2 * H and 0 < b < 2 * H): R.append(dict(sat=sat, region=key, lon=(w + e) / 2, ref=rn, hour=h, n=int(m.sum()), dy=np.nan, dx=np.nan, peak=X.max(), zero=X[H, H])); continue
                pf = lambda l, c, u: .5 * (l - u) / (l - 2 * c + u)  # noqa: E731
                R.append(dict(sat=sat, region=key, lon=(w + e) / 2, ref=rn, hour=h, n=int(m.sum()), dy=a - H + pf(X[a - 1, b], X[a, b], X[a + 1, b]), dx=b - H + pf(X[a, b - 1], X[a, b], X[a, b + 1]), peak=X.max(), zero=X[H, H]))
D = pd.DataFrame(R); Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/geocheck.csv", index=False); G_ = D[D.peak > .4]
print("OUT all", len(D), "usable (peak > 0.4)", len(G_)); print("OUT positive = our map shows the ground feature too far south / east; unit 0.005 deg")
for by in (["sat", "ref"], ["sat", "hour"], ["sat"], ["region"]): print("OUT by", by); print(G_.groupby(by).agg(n=("dy", "size"), dy=("dy", "median"), dy_mean=("dy", "mean"), dy_sd=("dy", "std"), dx=("dx", "median"), dx_mean=("dx", "mean"), dx_sd=("dx", "std"), peak=("peak", "mean"), zero=("zero", "mean")).round(3).to_string())
