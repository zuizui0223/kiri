"""Monthly gridded sums of the Himawari / ERA5 fog features (docs/FOG_MAP90_PLAN.md). grid MONTH [LIMIT]"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fog_ml_extract as fx
CTHB, DPDB, CBB = np.arange(0, 6001, 100.), np.arange(-15, 25.01, .1), np.arange(-3000, 6001, 25.)
V = ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "boundary_layer_height", "cloud_base_height", "low_cloud_cover", "skin_temperature", "geopotential_at_surface"]


def sza(t, lon, lat):
    g = 2 * np.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
    de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g) - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    ha = np.radians((t.hour * 60 + eq + 4 * lon) / 4 - 180); la = np.radians(lat)
    return np.degrees(np.arccos(np.clip(np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de) * np.cos(ha), -1, 1)))


def lonlat(B, sub=140.7, fac=20466275, off=2750.5):
    """Inverse CGMS navigation of the crop's pixel centres."""
    r, c = np.meshgrid(np.arange(B[0], B[1]) + 1, np.arange(B[2], B[3]) + 1, indexing="ij"); x, y = (np.radians((a - off) * 2 ** 16 / fac) for a in (c, r))
    h, k = 42164.0, 1.006739501; cc = np.cos(x) * np.cos(y); D = (h * cc) ** 2 - (np.cos(y) ** 2 + k * np.sin(y) ** 2) * 1737122264.0; D = np.where(D < 0, np.nan, D)
    sn = (h * cc - np.sqrt(D)) / (np.cos(y) ** 2 + k * np.sin(y) ** 2); s1, s2, s3 = h - sn * cc, sn * np.sin(x) * np.cos(y), -sn * np.sin(y)
    return np.degrees(np.arctan(s2 / s1)) + sub, np.degrees(np.arctan(k * s3 / np.hypot(s1, s2)))


def nmean(a, w):
    m = np.isfinite(a); return ndimage.uniform_filter(np.where(m, a, 0).astype(np.float64), w) / np.where((q := ndimage.uniform_filter(m.astype(np.float64), w)) > 1e-6, q, np.nan)


def main(month, limit=None):
    import xarray as xr
    B = np.load("dem/dem.npz")["box"]; lon, lat = lonlat(B); H, W = lon.shape; r, c = fx.nav([130.5, 139.7, 141.3], [31.4, 35.7, 43.1])
    print("OUT nav check", [(round(float(lon[a - B[0], b - B[2]]), 3), round(float(lat[a - B[0], b - B[2]]), 3)) for a, b in zip(r, c)])
    ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values
    i, j = np.flatnonzero((la >= 23) & (la <= 47)), np.flatnonzero((lo >= 121) & (lo <= 148)); LO, LA = np.meshgrid(lo[j], la[i])
    S = {k: np.zeros((H, W), np.float32) for k in "n water cloud n_ng nfog n_ng3 nfog3 n_dw wat_dawn cod n_cod".split()}; hist = np.zeros((len(CTHB), H * W), np.uint16)
    E = {k: np.zeros(LO.shape) for k in ("lcc", "wind", "blh", "sst")}; hd, hdw, hb = (np.zeros((len(b) + 1, LO.size), np.uint16) for b in (DPDB, DPDB, CBB)); sd = np.zeros(LO.shape); ne = ndw = 0
    p = pd.Period(month, "M"); T = [datetime(p.year, p.month, d, h, tzinfo=timezone.utc) for d in range(1, p.days_in_month + 1, 3) for h in range(0, 24, 3)]; tmp = Path("tmp"); tmp.mkdir(exist_ok=True); ix = np.arange(LO.size)
    dawn = lambda t, x: (np.sin(((t.hour + x / 15) % 24) * np.pi / 12) > .3) & (np.cos(((t.hour + x / 15) % 24) * np.pi / 12) < .8)  # noqa: E731
    for t in T[:limit]:
        t0 = time.time()
        try: a = fx.l2(t, B)
        except Exception as e: print("OUT L2FAIL", t, str(e)[:80]); a = {}  # noqa: BLE001
        try: b = fx.l1(t, B, tmp) if a else {}
        except Exception as e: print("OUT L1FAIL", t, str(e)[:80]); b = {}  # noqa: BLE001
        if a:
            m, ph, ct, od = (a[k] for k in fx.CH[:4]); wat = (m >= 2) & (ph >= 1) & (ph <= 2); dw = dawn(t, lon); ng = sza(t, lon, lat) > 95
            S["n"] += 1; S["water"] += wat; S["cloud"] += m >= 2; S["n_dw"] += dw; S["wat_dawn"] += wat & dw
            q = nmean(od, 17); k = np.isfinite(q); S["cod"] += np.where(k, q, 0); S["n_cod"] += k
            z = np.flatnonzero(wat & np.isfinite(ct)); u = np.clip(np.floor(ct.ravel()[z] / 100).astype(int), 0, len(CTHB) - 1); hist[u, z] += 1
            S["n_ng"] += ng; S["n_ng3"] += ng                     # missing 3.9 um counts as "no", as in the station table
            if b: f = b["B13"] - b["B07"]; S["nfog"] += ng & (f > 2); S["nfog3"] += ng & (nmean(b["B13"], 3) - nmean(b["B07"], 3) > 1.5)
        def g(v):
            for _ in range(4):
                try: return v, ds[v].sel(time=np.datetime64(t.replace(tzinfo=None), "h")).values[np.ix_(i, j)].astype(float)
                except Exception: time.sleep(3)  # noqa: BLE001
            raise IOError(v)
        with ThreadPoolExecutor(4) as ex: e = dict(ex.map(g, V))
        d = e[V[0]] - e[V[1]]; u = np.digitize(d.ravel(), DPDB); hd[u, ix] += 1; dd = dawn(t, LO); hdw[u, ix] += dd.ravel(); sd += d; ne += 1
        cb = e["cloud_base_height"]; k = np.isfinite(cb).ravel(); hb[np.digitize(cb.ravel()[k], CBB), ix[k]] += 1
        E["lcc"] += e["low_cloud_cover"]; E["wind"] += np.hypot(e[V[2]], e[V[3]]); E["blh"] += e["boundary_layer_height"]; E["sst"] += e["skin_temperature"] - e[V[0]]
        print("TIME", t, f"{time.time() - t0:.0f}s", flush=True)
    Path("g").mkdir(exist_ok=True); np.savez_compressed(f"g/g_{month}.npz", hist=hist.reshape(-1, H, W), hd=hd, hdw=hdw, hb=hb, sd=sd, ne=ne, zs=e[V[8]] / 9.80665, elon=lo[j], elat=la[i], box=B, **S, **{"e_" + k: v for k, v in E.items()})
    print("OUT", month, "times", ne, "sat", int(S["n"].max()), f"{Path(f'g/g_{month}.npz').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
