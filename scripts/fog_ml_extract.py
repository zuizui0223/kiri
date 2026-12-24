"""Himawari-9 / ERA5 / terrain samples at fog stations (docs/FOG_ML_PLAN.md). dem | truth | extract MONTH [LIMIT]"""
import sys, glob, time, re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sat_contact as sc

LAT, LON = (20.5, 46.0), (119.0, 146.5)
K = 8                                       # 17 x 17 pixel patches
CH = ["CloudMask", "CloudPhase", "CldTopHght", "CldOptDpth", "B07", "B13", "B15"]
E5 = ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "boundary_layer_height",
      "cloud_base_height", "low_cloud_cover", "surface_pressure", "geopotential_at_surface", "total_precipitation", "skin_temperature"]


def nav(lon, lat):
    a = np.vectorize(sc.nav, otypes=[int, int])
    return a(np.asarray(lon, float), np.asarray(lat, float))


def box():
    la, lo = np.meshgrid(np.linspace(*LAT, 60), np.linspace(*LON, 60))
    r, c = nav(lo, la)
    return r.min() - 20, r.max() + 20, c.min() - 20, c.max() + 20


def stations():
    s = pd.read_csv(glob.glob("s2st/**/stations.csv", recursive=True)[0], dtype={"sid": str})[["sid", "name", "lat", "lon", "elev"]].assign(src="isd")
    t = pd.read_csv(glob.glob("sc/**/stations.csv", recursive=True)[0], dtype={"sid": str, "code": str}); t = t[t.country == "TW"]
    s = pd.concat([s, t[["sid", "name", "lat", "lon", "elev"]].assign(src="codis")], ignore_index=True)
    s = s[s.lat.between(LAT[0] + .4, LAT[1] - .4) & s.lon.between(LON[0] + .4, LON[1] - .4)].reset_index(drop=True)
    s["row"], s["col"] = nav(s.lon, s.lat)
    return s


def dem():
    import rasterio as rio
    r0, r1, c0, c1 = box(); H, W = r1 - r0, c1 - c0
    n, s, lo, hi = np.zeros(H * W), np.zeros(H * W), np.full(H * W, np.inf), np.full(H * W, -np.inf)
    import stewartia_species as ss

    def one(q):
        try:
            with rio.open(ss.glo90(q[1], q[0])) as f:
                m = 240; z = f.read(1, out_shape=(m, m), resampling=rio.enums.Resampling.average).astype(float)
                x = f.bounds.left + (np.arange(m) + .5) / m * (f.bounds.right - f.bounds.left)
                y = f.bounds.top - (np.arange(m) + .5) / m * (f.bounds.top - f.bounds.bottom)
            return (*np.meshgrid(x, y), z)
        except Exception:  # noqa: BLE001  sea-only tiles do not exist
            return None
    with ThreadPoolExecutor(8) as ex:
        for g in ex.map(one, [(a, b) for a in range(20, 46) for b in range(119, 147)]):
            if g is None: continue
            r, c = nav(g[0].ravel(), g[1].ravel()); z = g[2].ravel()
            k = (r >= r0) & (r < r1) & (c >= c0) & (c < c1); i = (r[k] - r0) * W + c[k] - c0; z = z[k]
            np.add.at(n, i, 1); np.add.at(s, i, z); np.minimum.at(lo, i, z); np.maximum.at(hi, i, z)
    ok = n > 0; f = lambda a: np.where(ok, a, 0).reshape(H, W).astype(np.float32)  # noqa: E731
    Path("dem").mkdir(exist_ok=True)
    np.savez_compressed("dem/dem.npz", mean=f(s / np.maximum(n, 1)), lo=f(lo), hi=f(hi), land=ok.reshape(H, W), box=(r0, r1, c0, c1))
    st = stations(); m = f(s / np.maximum(n, 1))[st.row - r0, st.col - c0]
    print("OUT dem", H, W, "land share %.2f" % ok.mean(), "station elev vs pixel mean: corr %.2f, median abs %.0f m" % (np.corrcoef(st.elev, m)[0, 1], np.median(abs(st.elev - m))))


def truth():
    st = stations(); st = st[st.src == "isd"]
    def one(s):
        try: d = sc.isd_truth(s)
        except Exception as e: print("OUT truthfail", s, str(e)[:80]); return None  # noqa: BLE001
        return d.assign(sid=s) if len(d) else None
    with ThreadPoolExecutor(6) as ex: L = [x for x in ex.map(one, st.sid) if x is not None]
    d = pd.concat(L); Path("tr").mkdir(exist_ok=True); d.to_csv("tr/truth_isd.csv.gz", index=False)
    v = d[d.fog.notna()]; m = v.sid.isin(st[st.elev >= 500].sid)
    print("OUT truth stations", v.sid.nunique(), "hours", len(v), "fog", int(v.fog.sum()), "| >=500 m: stations", v[m].sid.nunique(), "hours", int(m.sum()), "fog", int(v[m].fog.sum()))


def l2(t, B):
    import fsspec, h5py
    keys = sc.s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/"); o = {}
    for prod, vs in {"CMSK": ["CloudMask"], "CPHS": ["CloudPhase"], "CHGT": ["CldTopHght", "CldOptDpth"]}.items():
        k = [x for x in keys if f"AHI-{prod}_" in x]
        if not k: return {}
        with fsspec.filesystem("http", block_size=2 ** 21).open(f"{sc.H9}/{k[0]}") as fh, h5py.File(fh) as f:
            for v in vs:
                a = np.asarray(f[v][B[0]:B[1], B[2]:B[3]], np.float32); a[(a <= -998) | ((a < 0) & (v in ("CloudMask", "CloudPhase")))] = np.nan; o[v] = a
    return o


def l1(t, B, tmp):
    from satpy import Scene
    ks = [k for k in sc.s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/") if re.search(r"_B(07|13|15)_FLDK_R\d+_S0(1|2|3|4)10\.DAT", k)]
    if len(ks) != 12: return {}
    def dl(k):
        p = tmp / Path(k).name; p.write_bytes(sc.get(f"{sc.H9}/{k}").content); return str(p)
    with ThreadPoolExecutor(6) as ex: fs = list(ex.map(dl, ks))
    s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B07", "B13", "B15"])
    o = {b: np.asarray(s[b][B[0]:B[1], B[2]:B[3]].values, np.float32) for b in ("B07", "B13", "B15")}   # segments 1-4 start at full-disk row 0
    for p in fs: Path(p).unlink()
    return o


def extract(month, limit=None):
    import xarray as xr
    st = stations(); D = np.load("dem/dem.npz"); B = D["box"]; H, W = D["mean"].shape
    ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"})
    la, lo = ds.latitude.values, ds.longitude.values
    ei, ej = [abs(la - y).argmin() for y in st.lat], [abs(lo - x).argmin() for x in st.lon]
    p = pd.Period(month, "M"); T = [datetime(p.year, p.month, d, h, tzinfo=timezone.utc) for d in range(1, p.days_in_month + 1, 3) for h in range(0, 24, 3)]
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); X, rows = [], []
    ri, ci = st.row.values - B[0], st.col.values - B[2]; off = np.arange(-K, K + 1)
    R, C = ri[:, None, None] + off[None, :, None], ci[:, None, None] + off[None, None, :]
    for t in T[:limit]:
        t0 = time.time()
        try: a = l2(t, B)
        except Exception as e: print("OUT L2FAIL", t, str(e)[:90]); a = {}  # noqa: BLE001
        t1 = time.time()
        try: b = l1(t, B, tmp) if a else {}
        except Exception as e: print("OUT L1FAIL", t, str(e)[:90]); b = {}  # noqa: BLE001
        if not a: continue
        t2 = time.time(); e5 = {}
        def g(v):
            for k in range(4):
                try: return v, ds[v].sel(time=np.datetime64(t.replace(tzinfo=None), "h")).values[ei, ej]
                except Exception:  # noqa: BLE001
                    time.sleep(3)
            return v, np.full(len(st), np.nan)
        with ThreadPoolExecutor(4) as ex: e5 = dict(ex.map(g, E5))
        full = np.stack([{**a, **b}.get(c, np.full((H, W), np.nan, np.float32)) for c in CH])
        X.append(full[:, R, C].transpose(1, 0, 2, 3).astype(np.float16))
        rows.append(pd.DataFrame(dict(sid=st.sid, t=t.isoformat(), sza=[sc.solar_zenith(t, x, y) for x, y in zip(st.lon, st.lat)], l1=int(bool(b)), **e5)))
        print("TIME", t, f"l2 {t1 - t0:.0f}s l1 {t2 - t1:.0f}s era {time.time() - t2:.0f}s", flush=True)
    Path("f").mkdir(exist_ok=True)
    pd.concat(rows).to_csv(f"f/rows_{month}.csv.gz", index=False); np.savez_compressed(f"f/x_{month}.npz", x=np.concatenate(X))
    x = np.concatenate(X); print("OUT", month, x.shape, "finite", {c: round(float(np.isfinite(x[:, i]).mean()), 2) for i, c in enumerate(CH)},
                                 "B13 median", float(np.nanmedian(x[:, 5].astype(np.float32))), f"{Path(f'f/x_{month}.npz').stat().st_size / 1e6:.0f} MB")
    if limit:                                   # geometry check: clear-sky cloud mask vs B13 should agree in space
        m, b13 = x[:, 0].astype(np.float32), x[:, 5].astype(np.float32); print("OUT B13 clear %.1f cloudy %.1f" % (np.nanmean(b13[m == 0]), np.nanmean(b13[m == 3])))


if __name__ == "__main__":
    {"dem": dem, "truth": truth}[sys.argv[1]]() if sys.argv[1] != "extract" else extract(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
