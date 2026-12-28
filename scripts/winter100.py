"""Winter (November-April) 100 m low-cloud map, 10:30, Kyushu first (docs/WINTER100_PLAN.md). extra KEY | modis YEAR | hourly | dev | final"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, fine_japan as fj, modis250 as md, winterfine as wf
f.RG.update(wf.AR); DEV = [k for k in wf.AR if k not in wf.HOLD]; MS = wf.MS; WT = {"cloud_DJF": 3, "cloud_SON": 1, "cloud_MAM": 2}
assert len(DEV) == 17 and len(wf.HOLD) == 6


def s2cog(key, cache):
    """Winter cloud frequency of Sentinel-2 (seasonal COGs, weighted to stand for November-April) and the share of snow, on the 100 m grid of an area."""
    import mgrs, shutil, subprocess, rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, W, tr = f.grid(key); _, w, s, e, n = f.RG[key]; M = mgrs.MGRS(); S, C, Q = (np.zeros((H, W), np.float32) for _ in range(3))
    for t in sorted({M.toMGRS(a, b, MGRSPrecision=0) for a in np.linspace(s, n, 13) for b in np.linspace(w, e, 13)}):
        if t not in cache:
            if len(cache) > 6: k = next(iter(cache)); shutil.rmtree(f"dl/{k}", ignore_errors=True); cache.pop(k)
            for _ in range(3):
                if subprocess.run(["gh", "run", "download", "50450289907", "-n", f"jp-cog-{t}", "-D", f"dl/{t}"], capture_output=True).returncode == 0: break
            cache[t] = (glob.glob(f"dl/{t}/*_s2cloud_20m.tif") or [None])[0]
        if cache[t] is None: print("OUT no COG", t); continue
        with rio.open(cache[t]) as r:
            ds = [x or "" for x in r.descriptions]; g = []
            for b in (*WT, "snow_annual"): q = np.full((H, W), np.nan, np.float32); reproject(rio.band(r, ds.index(b) + 1), q, src_nodata=65535, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average); g.append(q * 1e-4)
        v = sum(a * x for a, x in zip(WT.values(), g)) / sum(WT.values()); k = np.isfinite(v + g[3]); S[k] += v[k]; Q[k] += g[3][k]; C[k] += 1
    return np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float32), np.where(C > 0, Q / np.maximum(C, 1), np.nan).astype(np.float32)


def extra(key):
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); z, m = f.glo30(key); O = {"g_" + k: v for k, v in f.terrain(z, m, wf.AR[key][2]).items()}; O["s2w"], O["s2snow"] = s2cog(key, {}); Path("g").mkdir(exist_ok=True); np.savez_compressed(f"g/g_{key}.npz", **O); print("OUT", key, "winter Sentinel-2 finite %.2f mean %.3f snow %.3f" % (np.isfinite(O["s2w"]).mean(), np.nanmean(O["s2w"]), np.nanmean(O["s2snow"])), "dem max", O["g_z"].max())


def modis(year):
    """Terra 250 m images of the 23 areas on the days of January-April and November-December when the satellite passes within 250 km."""
    year = int(year); md.AR = wf.AR; md.CUR[0] = "terra"; S = md.session(); O, T, N, nt = {k: [] for k in wf.AR}, {k: [] for k in wf.AR}, 0, 0; D = [d for d in pd.date_range(f"{year}-01-01", f"{year}-12-31") if d.month in MS]
    for d in D:
        L, _ = md.track(S, d); nt += bool(L)
        for k, (_, w, s, e, n) in wf.AR.items():
            if not L or md.near(L, (s + n) / 2, (w + e) / 2) > md.MAXD: continue
            p = md.image(S, k, d); N += 1
            if p is None: continue
            c = md.code(p)
            if (c == 255).mean() > .5: continue
            O[k].append(c); T[k].append(f"{d:%Y%m%d}")
        if d.day == 1: print("OUT", f"{d:%Y-%m-%d}", "requests", N, flush=True)
    Path("m").mkdir(exist_ok=True); np.savez_compressed(f"m/w_{year}.npz", **{f"a_{k}": np.array(v, np.uint8) for k, v in O.items() if v}, **{f"d_{k}": np.array(v) for k, v in T.items() if v}); print("OUT done", year, "days with a track", nt, "of", len(D), "requests", N, "scenes per area", {k: len(v) for k, v in T.items()})


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
