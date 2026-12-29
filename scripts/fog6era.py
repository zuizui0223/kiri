from realfog import *
def slots(part,n):
    # Random day from each bimonthly stratum (three per half year), shared by all six hours.
    prng=np.random.default_rng(291226)
    dates=[]
    for y in range(1991,2021):
        for m in [1,3,5,7,9,11]:
            start=pd.Timestamp(y,m,1)
            dates.append(start+pd.Timedelta(days=int(prng.integers(((start+pd.DateOffset(months=2))-start).days))))
    return [d+pd.Timedelta(hours=h-9) for d in dates[int(part)::int(n)] for h in [3,9,12,15,18,21]]

def columns(part, n):
    """ERA5 at the stations and across Japan for one share of the times."""
    import xarray as xr
    g = pd.read_pickle(glob.glob("p2/**/st.pkl", recursive=True)[0]); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; ei, ej = [abs(la - y).argmin() for y in g.lat], [abs(lo - x).argmin() for x in g.lon]; lv = [list(ds.level.values).index(v) for v in LV]; I, J = np.flatnonzero((la >= 23) & (la <= 47)), np.flatnonzero((lo >= 121) & (lo <= 155)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); T = slots(part, n); t0 = time.time(); V = [*((k, v, 0) for k, v in SL.items()), *((k, v, 1) for k, v in PL.items())]; pool = ThreadPoolExecutor(8)
    def one(a):
        t, (k, v, pl) = a
        for r in range(4):
            try: x = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (x[lv][:, ei, ej].T.copy(), x[lv, bi, bj].copy()) if pl else (x[ei, ej].copy(), x[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60], flush=True); return None
    S, B, K = {k: [] for k, _, _ in V}, {k: [] for k, _, _ in V}, []
    for c in range(0, len(T), 2):
        U = T[c:c + 2]; R = list(pool.map(one, [(t, v) for t in U for v in V]))
        for i, t in enumerate(U):
            r = R[i * len(V):(i + 1) * len(V)]
            if any(x is None for x in r): continue
            K.append(np.datetime64(t, "s"))
            for (k, _, _), x in zip(V, r): S[k].append(x[0]); B[k].append(x[1])
        if c % 40 == 0: print("TIME", c, "of", len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("ex").mkdir(exist_ok=True); np.savez_compressed(f"ex/st_{int(part):02d}.npz", t=np.array(K), s=g.s.to_numpy().astype(str), **{"e_" + k: np.stack(v) for k, v in S.items()}); np.savez_compressed(f"ex/box_{int(part):02d}.npz", t=np.array(K), la=la[bi], lo=lo[bj], **{"e_" + k: np.stack(v) for k, v in B.items()}); print("OUT part", part, "times", len(K), "of", len(T), "%.0f s" % (time.time() - t0))




if __name__=="__main__": columns(*sys.argv[1:])