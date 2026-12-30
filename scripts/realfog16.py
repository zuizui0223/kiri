"""Real fog, sixteenth stage: stations and photographed slopes learnt together, for Kyushu (docs/REALFOG16_PLAN.md). feat PART N WHICH | fit | ..."""
import glob, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
BAND = {60: (1100, 1550), 58: (700, 1400), 59: (1300, 1650), 101: (1100, 1750), 68: (1000, 1400), 100: (950, 1700), 99: (650, 1200), 93: (2000, 3150), 80: (1150, 1600), 74: (400, 1600)}; SETS = {"kyushu": (60, 58, 59, 101), "test": (68, 93, 80, 74), "twelve": (58, 99, 100)}


def points(which):
    """Slope and elevation band: middle of the slope, terrain as the mean of the 500 m pixels around the band (sd 50 m)."""
    import cloudline as c
    A = pd.read_pickle(G1("land/**/jp.pkl")); O = []
    for no in SETS[which]:
        a, d, R = c.VIEW[no]; la, lo = c.POS[no]; y, x = la + d * np.cos(np.radians(a)) / 111200, lo + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(la))); g = A[np.hypot((A.la - y) * 111200, (A.lo - x) * 111320 * np.cos(np.radians(la))) <= R]; K = ["above", "pos", *[f"k{v}" for v in range(18)]]; Q = g[K].to_numpy(float); z = g.z.to_numpy(float)
        for h in range(BAND[no][0] + 25, BAND[no][1], 50): q = -.5 * ((z - h) / 50) ** 2; w = np.exp(q - q.max()); w /= w.sum(); O.append((no, h, y, x, *(w @ Q)))
    return pd.DataFrame(O, columns=["no", "h", "la", "lo", *K])


def feat(part, n, which):
    """The ERA5 and terrain variables of v1.1 at the slopes and bands for the hours of the photographs, and the share of sea of ERA5."""
    import cloudline as c, realfog as r, realfog_fit2 as r2, xarray as xr
    G = points(which); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= G.la.min() - .6) & (la <= G.la.max() + .6)), np.flatnonzero((lo >= G.lo.min() - .6) & (lo <= G.lo.max() + .6)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lo = la[bi], lo[bj]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lo[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; nc = len(lo); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = G.h.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(float); T = {"test": c.testslots, "twelve": c.slots12}.get(which, c.slots)()[int(part)::int(n)]; V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); t0 = time.time(); O, TT = [], []; itp = lambda q: sum(q.reshape(-1, q.shape[-2] * q.shape[-1])[:, a] * w for a, w in zip(ix, W)); lsm = ds["land_sea_mask"]; lsm = np.asarray((lsm.isel(time=0) if "time" in lsm.dims else lsm).values, float)[bi, bj]; sea = 1 - itp(lsm)[0]  # noqa: E731
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    for m, t in enumerate(T):
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None for q in R): continue
        Y = {}
        for (k, _, _), q in zip(V, R): o = itp(np.nan_to_num(q, nan=9e3 if k == "cbh" else 0)); Y["e_" + k] = o.T if o.shape[0] > 1 else o[0]
        f = r2.era(Y, z); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[:, :16], K[:, 16], K[:, 17], z); O.append(D.to_numpy(np.float32)); TT.append(np.datetime64(t, "s"))
        if m % 50 == 0: print("TIME", m, len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("f16").mkdir(exist_ok=True); np.savez_compressed(f"f16/{which}_{int(part):02d}.npz", x=np.stack(O), t=np.array(TT), cols=np.array(list(D.columns)), no=G.no.to_numpy(), h=G.h.to_numpy(), above=G.above.to_numpy(), pos=G.pos.to_numpy(), sea=sea); print("OUT", which, part, "times", len(TT), "of", len(T), "points", len(G), "sea", {int(k): round(float(v), 2) for k, v in pd.Series(sea).groupby(G.no.to_numpy()).first().items()}, "%.0f s" % (time.time() - t0))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
