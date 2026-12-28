"""Was the clear-sky reference of a pixel taken from fog where fog is very frequent? VIIRS 500 m (V1.9) and Himawari 2 km. The reference of one month is compared with the other months of the same pixel, after the regional level of each month is removed: bright or bare ground is odd in all months, fog only in its season."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates as mc, label, gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night_score as ns
PL = (("人吉盆地", 32.21, 130.75), ("都城盆地", 31.73, 131.07), ("日田盆地", 33.32, 130.94), ("由布院", 33.265, 131.355), ("阿蘇谷", 32.955, 131.10), ("大口盆地", 32.05, 130.61), ("小国", 33.12, 131.06), ("高千穂", 32.71, 131.31), ("椎葉", 32.47, 131.16), ("三次盆地", 34.80, 132.85), ("大洲盆地", 33.51, 132.55), ("津山盆地", 35.06, 134.00), ("亀岡盆地", 35.02, 135.56), ("福知山盆地", 35.30, 135.13), ("豊岡盆地", 35.54, 134.82), ("上野盆地", 34.76, 136.13), ("高山盆地", 36.14, 137.25), ("大野盆地", 35.98, 136.49), ("遠野盆地", 39.33, 141.53), ("横手盆地", 39.31, 140.55), ("富良野盆地", 43.34, 142.39), ("名寄盆地", 44.36, 142.46))


def regional(a, la, lo, step=.25, use=None):
    """Median of the values in 0.25-degree boxes (at least 20 pixels), smoothed and interpolated to the pixels."""
    i, j = ((46 - la) / step).astype(int), ((lo - 122) / step).astype(int); k = np.isfinite(a) & (True if use is None else use); d = pd.DataFrame(dict(b=i[k] * 1000 + j[k], a=a[k])).groupby("b").a.agg(["size", "median"]); d = d[d["size"] >= 20]; G, W = np.zeros((88, 100)), np.zeros((88, 100)); G[d.index // 1000, d.index % 1000] = d["median"]; W[d.index // 1000, d.index % 1000] = 1; G, W = gaussian_filter(G, .7), gaussian_filter(W, .7); p = [(46 - la) / step - .5, (lo - 122) / step - .5]; w = mc(W, p, order=1, mode="nearest"); return np.where(w > 1e-3, mc(G, p, order=1, mode="nearest") / np.maximum(w, 1e-9), np.nan)


def odd(a0, la, lo):
    """Departure of each month's reference from the pixel's own level (median over the months of the difference from the region)."""
    r = np.stack([regional(a, la, lo) for a in a0]); e = a0 - r; own = np.nanmedian(e, 0); return e - own, r + own, own


def report(name, a0, vis, n, la, lo, z, near, big):
    d, exp, own = odd(a0, la, lo); print("OUT ==", name, "| departure of a month's reference from the pixel's own level (K): sd %.2f; quantiles 0.1, 1, 5, 50, 95, 99, 99.9 %%:" % np.nanstd(d), np.round(np.nanquantile(d, [.001, .01, .05, .5, .95, .99, .999]), 2).tolist()); print("OUT pixels below -0.6 / -1.0 / -1.5 by month:", [(m, int((d[k] < -.6).sum()), int((d[k] < -1).sum()), int((d[k] < -1.5).sum())) for k, m in enumerate(range(5, 11))], "of", len(la), "| no reference by month", np.isnan(a0).sum(1).tolist())
    for k in range(6):
        w = d[k] < -.8
        if w.any(): print("OUT month", k + 5, "odd pixels", int(w.sum()), "elevation quartiles", np.quantile(z[w], [.25, .5, .75]).round().tolist(), "low share of the visible looks there %.2f; pixels within 0.4 K %.2f" % (np.nanmean(vis[k][w]), np.nanmean(vis[k][abs(d[k]) < .4])))
    for n_, a, b in PL: w = near(a, b); print("OUT", n_, "pixels", int(w.sum()), "| departure by month (median, lowest tenth)", [(round(float(np.nanmedian(d[k][w])), 2), round(float(np.nanquantile(d[k][w], .1)), 2)) for k in range(6)], "| own level %.2f" % np.nanmedian(own[w]), "| low among visible (%)", np.round(100 * np.nanmean(vis[:, w], 1)).astype(int).tolist(), flush=True)
    return d


def main():
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"]; L = ns.load(); al = L["all"].astype(np.float32); vis = np.where(al[:, 1] - al[:, 2] >= 20, al[:, 0] / np.maximum(al[:, 1] - al[:, 2], 1), np.nan); fl = lambda la, lo, z: lambda a, b: (lambda d: (d < 5) & (z < np.min(z[d < 5]) + 100))(111.2 * np.hypot(la - a, (lo - b) * np.cos(np.radians(a))))  # noqa: E731
    d = report("VIIRS 500 m (V1.9)", L["a0"] / 20., vis, al[:, 1], la, lo, z, fl(la, lo, z), None); G = np.zeros((sj.NR, sj.NC), bool)
    for k in (0, 2, 4, 5):
        G[:] = False; G[q["i"], q["j"]] = d[k] < -.8; lb, c = label(G, np.ones((3, 3))); s = np.bincount(lb.ravel()); s[0] = 0; big = np.argsort(-s)[:15]; I = lb[q["i"], q["j"]]; print("OUT month", k + 5, "groups", c, "largest (pixels, lat, lon, elevation, low among visible %, departure, own level):", [(int(s[b]), round(float(la[I == b].mean()), 2), round(float(lo[I == b].mean()), 2), int(z[I == b].mean()), int(100 * np.nanmean(vis[k][I == b])), round(float(np.nanmean(d[k][I == b])), 2)) for b in big if s[b] > 3])
    import predawn_dev as pv
    f = np.load(glob.glob("pc/**/classes.npz", recursive=True)[0]); g = pv.geometry(); mon = np.array([int(x[4:6]) for x in f["d"].astype(str)])
    for s in pv.SLOT: Y = f["Y" + s]; V = np.stack([(lambda y: np.where((y <= 200).sum(0) >= 15, np.where(y <= 200, y, 0).sum(0) / 200 / np.maximum((y <= 200).sum(0), 1), np.nan))(Y[mon == m]) for m in range(5, 11)]); report("Himawari 2 km, " + s, f["a" + s] / 20., V, None, g["la"], g["lo"], g["z"], fl(g["la"], g["lo"], g["z"]), None)


if __name__ == "__main__": main()
