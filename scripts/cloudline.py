"""Height at which cloud cuts a mountain slope, read from fixed cameras, against RealFog v1.1 at the same hours (docs/CLOUDLINE_PLAN.md)."""
import glob, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
POS = {60: (30.304434, 130.57124), 58: (32.843614, 131.147853), 59: (31.946017, 130.844218), 101: (33.119797, 131.229501)}
VIEW = {60: (331, 1200, 2000), 58: (356, 4000, 3000), 59: (111, 1500, 2200), 101: (143, 2000, 2700)}                 # direction, distance to the middle of the slope, radius (m)


def slots():
    """UTC times of the photographs: every third day, 9, 12, 15 h JST, and 6, 18 h in May-August."""
    o = []
    for y in (*range(2015, 2019), *range(2023, 2027)):
        for d in pd.date_range(f"{y}-01-01", f"{y}-12-31"):
            if d.day % 3 == 1: o += [d + pd.Timedelta(hours=h - 9) for h in ((6, 9, 12, 15, 18) if 5 <= d.month <= 8 else (9, 12, 15))]
    return [t for t in o if t < pd.Timestamp("2026-12-23")]


def model(part, n):
    """RealFog v1.1 (frozen) hour by hour at the 500 m land pixels around the four slopes."""
    import joblib, realfog as r, realfog_fit2 as r2, xarray as xr
    from realfog6 import ramp, lo, si
    A = pd.read_pickle(G1("land/**/jp.pkl")); L = []
    for no, (la, lo_) in POS.items(): a, d, R = VIEW[no]; y, x = la + d * np.cos(np.radians(a)) / 111200, lo_ + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(la))); L.append(A[np.hypot((A.la - y) * 111200, (A.lo - x) * 111320 * np.cos(np.radians(la))) <= R].assign(no=no))
    G = pd.concat(L, ignore_index=True); M, Q = joblib.load("frozen/models.joblib"), joblib.load("frozen/dry.joblib"); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lon = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= 29.5) & (la <= 34)), np.flatnonzero((lon >= 130) & (lon <= 132)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lon = la[bi], lon[bj]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lon[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; nc = len(lon); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = G.z.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(np.float32); T = slots()[int(part)::int(n)]; V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); t0 = time.time(); O, D2, RN, TT = [], [], [], []
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    for c, t in enumerate(T):
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None for q in R): continue
        Y = {}
        for (k, _, _), q in zip(V, R): q = np.nan_to_num(q, nan=9e3 if k == "cbh" else 0); q = q.reshape(-1, q.shape[-2] * q.shape[-1]); o = sum(q[:, a] * w for a, w in zip(ix, W)); Y["e_" + k] = o.T if o.shape[0] > 1 else o[0]
        f = r2.era(Y, z); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["elev"], D["above"], D["pos"] = G.elev.to_numpy(), G.above.to_numpy(), G.pos.to_numpy(); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[:, :16], K[:, 16], K[:, 17], z); g = si(lo(r2.ens(M, D)) + ramp(z, "c")); O.append(g.astype(np.float32)); D2.append(np.minimum(r2.ens(Q, D), g).astype(np.float32)); TT.append(np.datetime64(t, "s")); RN.append(np.stack([D.rain, D.u, D.v, D.lclz * 1000 + z, D.cbz * 1000 + z], 1).astype(np.float32))
        if c % 20 == 0: print("TIME", c, len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("cm").mkdir(exist_ok=True); np.savez_compressed(f"cm/m_{int(part):02d}.npz", t=np.array(TT), fog=np.stack(O), dry=np.stack(D2), met=np.stack(RN), no=G.no.to_numpy(), z=z, la=G.la.to_numpy(), lo=G.lo.to_numpy()); print("OUT part", part, "times", len(TT), "of", len(T), "pixels", G.no.value_counts().to_dict(), "%.0f s" % (time.time() - t0))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
