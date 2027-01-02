"""Stage 35 (docs/REALFOG35_PLAN.md): public cloud data, the low cloud of kiri and RealFog v1.1 against measured and photographed fog. Prints names and frequencies, no positions."""
import glob, sys, time, types
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio, requests
import stage32 as s3, cloudline as cl
m_ = types.ModuleType("rf37_fern_traits"); sys.modules["rf37_fern_traits"] = m_; r_ = types.ModuleType("rf52_targeted_lichen"); r_.pull = None; r_.FIELDS = []; sys.modules["rf52_targeted_lichen"] = r_  # not needed here
import stage34b as b
lo, si = (lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))), (lambda x: 1 / (1 + np.exp(-x)))
A = dict(KARUIZAWA=(4.86, 4.11), NIKKO=(8.57, 8.32), IBUKIYAMA=(39.0, 28.1), UNZENDAKE=(5.82, 8.79), Aso=(17.8, 19.3), TSURUGISAN=(34.8, 30.6), Kawaguchiko=(1.35, 3.22), Matsumoto=(.7, .28), Suwa=(.42, .5), Oyama=(30., 33.3), Rokko=(16.2, 12.8), Yashima=(21.2, 11.8), Sugadaira=(2.26, 2.82), Akagi=(15.0, 29.3))  # observed and v1.1, percent: runs 53248488857, 53273492143, 53273708058
LEVEL = ("KARUIZAWA", "NIKKO", "IBUKIYAMA", "UNZENDAKE", "Aso", "TSURUGISAN")


def earthenv():
    fs = requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json(); out = []
    for m in range(1, 13):
        x = next(a for a in fs if a["name"] == f"MCD09_mean_{m:02d}.tif")
        for k in range(5):
            try:
                with requests.get(x["download_url"], stream=True, timeout=180) as r:
                    r.raise_for_status()
                    with open("ee.tif", "wb") as w: [w.write(c) for c in r.iter_content(1 << 20)]
                assert Path("ee.tif").stat().st_size == x["size"]; break
            except Exception as e: print("OUT", str(e)[:100]); time.sleep(10 * (k + 1))  # noqa: BLE001
        with rio.open("ee.tif") as g: w = rio.windows.from_bounds(128, 30, 146, 46, g.transform).round_offsets().round_lengths(); a = g.read(1, window=w).astype(float); tr = g.window_transform(w); a[a == g.nodata] = np.nan; a[a > 10000] = np.nan; out.append(a * 1e-4)
        print("OUT EarthEnv month", m, "median %.2f" % np.nanmedian(out[-1]), flush=True)
    return np.stack(out), tr


def at(a, tr, la, ln, km):
    """mean within km of the place (0: the pixel itself), per layer"""
    r, c = (la - tr.f) / tr.e, (ln - tr.c) / tr.a
    if km == 0: return a[:, int(r), int(c)]
    dr, dc = int(np.ceil(km / 111.2 / -tr.e)) + 1, int(np.ceil(km / 91 / tr.a)) + 1; i, j = np.mgrid[int(r) - dr:int(r) + dr + 1, int(c) - dc:int(c) + dc + 1]; d = np.hypot((i + .5 - r) * -tr.e * 111.2, (j + .5 - c) * tr.a * 111.2 * np.cos(np.radians(la))); return np.nanmean(np.where(d <= km, a[:, i, j], np.nan), axis=(1, 2))


def rho(x, y): return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def loo(x, y):
    e = np.zeros(len(y))
    for i in range(len(y)): k = np.arange(len(y)) != i; s, c = np.polyfit(x[k], lo(y[k]), 1); e[i] = 100 * abs(si(c + s * x[i]) - y[i])
    return e


def score(tag, D, cols):
    y = D.obs.to_numpy(float); g = np.random.default_rng(35); J = g.integers(0, len(y), (5000, len(y))); J = J[[len(set(j)) >= 4 for j in J]]; base = 100 * np.array([abs(y[np.arange(len(y)) != i].mean() - y[i]) for i in range(len(y))]); print("OUT ==", tag, "places", len(y), "| spread of the fog %.1f points | the mean of the others %.2f" % (100 * y.std(), base.mean())); E, R = {}, {}
    for c in cols: x = D[c].to_numpy(float); x = x / 1000 if c == "elevation" else lo(x); E[c] = loo(x, y); R[c] = rho(x, y); print("OUT  ", c, "| rank %.2f" % R[c], "| error after the same conversion %.2f" % E[c].mean())
    for c in cols:
        if c != "RealFog v1.1": q = (E["RealFog v1.1"] - E[c])[J].mean(1); z = [rho(D["RealFog v1.1"].to_numpy()[j], y[j]) - rho(D[c].to_numpy()[j], y[j]) for j in J[:2000]]; print("OUT   RealFog minus", c, "| error %.2f (%.2f to %.2f)" % (E["RealFog v1.1"].mean() - E[c].mean(), *np.quantile(q, [.025, .975])), "| rank %.2f (%.2f to %.2f)" % (R["RealFog v1.1"] - R[c], *np.nanquantile(z, [.025, .975])))
    return {c: (R[c], float(E[c].mean())) for c in cols}


def main():
    EE, te = earthenv(); W = glob.glob("z21/**/kiri_slope_cloud_500m.tif", recursive=True)[0]; U = glob.glob("z21/**/kiri_slope_cloud_500m_total_estimate.tif", recursive=True)[0]; rd = lambda f, n: (lambda g: (np.where(np.isin(v := g.read([n]).astype(float), [g.nodata, -32768, 65535]), np.nan, v) * 1e-4, g.transform, g.descriptions))(rio.open(f)); w, tw, dw = rd(W, 1); u, tu, du = rd(U, 1); print("OUT layers", dw[0], du[0]); G, i, j, z = s3.grid(); dem = np.full((1, int(max(i)) + 50, int(max(j)) + 50), np.nan); dem[0, i, j] = z; td = rio.transform.Affine(.005, 0, 122, 0, -.005, 46)  # noqa: E731
    P = b.places(); L = []
    for n, (o, m) in A.items(): la, ln = P[n][0] if n != "Aso" else P["ASO"][0]; e = at(EE, te, la, ln, 0); L.append(dict(place=n, obs=o / 100, elevation=float(at(dem, td, la, ln, 0)[0]), **{"EarthEnv": float(np.mean(e[4:11] if n == "Akagi" else e)), "low cloud seen": float(at(w, tw, la, ln, 0)[0]), "low cloud total": float(at(u, tu, la, ln, 0)[0]), "RealFog v1.1": m / 100}))
    D = pd.DataFrame(L); print("OUT " + D.round(3).to_string(index=False).replace("\n", "\nOUT ")); cols = ["elevation", "EarthEnv", "low cloud seen", "low cloud total", "RealFog v1.1"]; D = D.dropna(); S = dict(A=score("A all measured, year", D, cols), B=score("B not used for the level of v1.1", D[~D.place.isin(LEVEL)], cols))
    F = s3.photos(); F = F[F.warm & F.hr.isin([9, 12, 15])]; L = []
    for n, nm in s3.CAMS.items(): q = F[F.cam == n].groupby(["hr", "h"])[["seen", "v11"]].mean(); a, d, r = cl.VIEW[n]; y, x = cl.POS[n]; x += d * np.sin(np.deg2rad(a)) / (111320 * np.cos(np.deg2rad(y))); y += d * np.cos(np.deg2rad(a)) / 111200; km = max(1., r / 2000); L.append(dict(place=nm, obs=q.seen.mean(), elevation=float(np.mean(q.index.get_level_values("h"))), **{"EarthEnv": float(at(EE, te, y, x, km)[4:10].mean()), "low cloud seen": float(at(w, tw, y, x, km)[0]), "low cloud total": float(at(u, tu, y, x, km)[0]), "RealFog v1.1": q.v11.mean()}))
    D = pd.DataFrame(L); print("OUT " + D.round(3).to_string(index=False).replace("\n", "\nOUT ")); S["C"] = score("C eleven photographed slopes, May-October, 9 12 15 h", D.dropna(), cols); ok = {p: all(S[p]["RealFog v1.1"][0] > S[p][c][0] and S[p]["RealFog v1.1"][1] < S[p][c][1] for c in ("EarthEnv", "elevation")) for p in "BC"}; print("OUT decision: RealFog better than EarthEnv and elevation, B and C:", ok)


if __name__ == "__main__": main()
