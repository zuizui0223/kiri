"""Real fog, eighth stage: does the level correction of Japan belong on mountains surrounded by sea (docs/REALFOG8_PLAN.md)?"""
import glob, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
SEA = ("桜島", "中之島", "諏訪之瀬島", "薩摩硫黄島", "口永良部島"); lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def sea(la, lo_, km=15):
    """Share of sea within km of the points (500 m land grid; water not joined to the open sea counts as land)."""
    from scipy.ndimage import label
    A = pd.read_pickle(G1("land/**/jp.pkl")); L = np.zeros((4400, 5000), bool); L[A.i.astype(int), A.j.astype(int)] = True; w, _ = label(~L); L = w == w[0, -1]; o = []                     # L: open sea
    for a, b in zip(la, lo_):
        i, j = (46 - a) * 200, (b - 122) * 200; r = int(km / .4) + 2; y, x = np.mgrid[max(int(i) - r, 0):min(int(i) + r, 4400), max(int(j) - r, 0):min(int(j) + r, 5000)]; d = np.hypot((y + .5 - i) * .556, (x + .5 - j) * .556 * np.cos(np.radians(a))) <= km; o.append(float(L[y[d], x[d]].mean()))
    return np.array(o)


def weight(s): return 1 - np.clip((np.asarray(s) - .1) / .3, 0, 1)


def hourly(g, T, M):
    """Third-stage probability (no level correction) at the points g for the UTC times T."""
    import realfog as r, realfog_fit2 as r2, xarray as xr
    ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); stop = pd.Timestamp(ds.attrs.get("valid_time_stop_era5t", "2026-12-24")) + pd.Timedelta("23h"); print("OUT ERA5 until", str(stop)[:10], "times", len(T), "usable", sum(t <= stop for t in T)); T = [t for t in T if t <= stop]; la, lon = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= g.lat.min() - .6) & (la <= g.lat.max() + .6)), np.flatnonzero((lon >= g.lon.min() - .6) & (lon <= g.lon.max() + .6)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lon = la[bi], lon[bj]; y, x = (la[0] - g.lat.to_numpy()) * 4, (g.lon.to_numpy() - lon[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; nc = len(lon); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = g.e.to_numpy(float); sec, gx, gy = r.sector(g); V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); O = []
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    for t in T:
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None or not np.isfinite(q[0]).any() for q in R[:1]) or any(q is None for q in R): continue
        Y = {}
        for (k, _, _), q in zip(V, R): q = np.nan_to_num(q, nan=9e3 if k == "cbh" else 0); q = q.reshape(-1, q.shape[-2] * q.shape[-1]); o = sum(q[:, a] * w for a, w in zip(ix, W)); Y["e_" + k] = o.T if o.shape[0] > 1 else o[0]
        f = r2.era(Y, z); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["elev"], D["above"], D["pos"] = z / 1000, (g.e - g.zm).to_numpy() / 1000, ((g.e - g.zlo) / (g.zhi - g.zlo)).to_numpy(); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), sec, gx, gy, z); O.append(pd.DataFrame(dict(t=t, m=g.name.to_numpy(), p0=r2.ens(M, D))))
    return pd.concat(O, ignore_index=True)


def cameras(first="21", last="31"):
    """The thirteen summits of the JMA volcano cameras, days first-last of December 2026: level with and without the correction."""
    import joblib, camera as cm
    from realfog6 import ramp
    from sklearn.metrics import roc_auc_score as auc
    g = pd.read_pickle(G1("cs/**/st.pkl")).reset_index(drop=True); g["sea"] = sea(g.lat, g.lon); g["w"] = weight(g.sea); print("OUT sea share", {n: (round(a, 2), round(b, 2)) for n, a, b in zip(g.name, g.sea, g.w)}); K = cm.table(); K = K[(K.state < 9) & K.day.between(int(first), int(last))].copy(); K["t"] = pd.to_datetime([f"2026-12-{d:02d}" for d in K.day]) + pd.to_timedelta(K.hour - 9, unit="h"); P = hourly(g, sorted(K.t.unique().tolist()) and [pd.Timestamp(v) for v in sorted(K.t.unique())], joblib.load(G1("frozen/models.joblib"))); W = K.merge(P, on=["m", "t"]).merge(g[["name", "e", "sea", "w"]].rename(columns={"name": "m"}), on="m"); r = ramp(W.e.to_numpy(float), "c"); W["v11"], W["rule"] = si(lo(W.p0) + r), si(lo(W.p0) + r * W.w); W["full"], W["any"] = (W.state == 2).astype(float), (W.state > 0).astype(float); W["obs"] = (W.full + W["any"]) / 2; h = W.groupby("m").agg(n=("obs", "size"), days=("day", "nunique"), e=("e", "first"), sea=("sea", "first"), full=("full", "mean"), any=("any", "mean"), obs=("obs", "mean"), p0=("p0", "mean"), v11=("v11", "mean"), rule=("rule", "mean")); print("OUT hours", len(W), "days", sorted(W.day.unique().tolist())); print((h.assign(**{k: 100 * h[k] for k in ("full", "any", "obs", "p0", "v11", "rule")})).round(1).sort_values("sea").to_string())
    for nm, k in (("sea, five mountains", h.index.isin(SEA)), ("Unzen", h.index.str.contains("雲仙")), ("inland, seven", h.sea < .1)):
        q = h[k]; print("OUT", nm, "n", int(q.n.sum()), {c: ("mean abs %.1f" % (100 * abs(q[c] - q.obs).mean()), "signed %.1f" % (100 * (q[c] - q.obs).mean())) for c in ("p0", "v11", "rule")})
    y = W["any"].astype(int); print("OUT AUC", {c: round(float(auc(y, W[c])), 3) for c in ("p0", "v11", "rule")}, "sea", {c: round(float(auc(y[W.m.isin(SEA)], W[c][W.m.isin(SEA)])), 3) for c in ("p0", "v11", "rule")}); Path("r8").mkdir(exist_ok=True); W.to_pickle("r8/cameras.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
