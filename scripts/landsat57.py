"""Landsat 5 and 7 as a direct 100 m observation for the 10:30 map (docs/LANDSAT57_PLAN.md). area KEY | score"""
import sys, glob, json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, modis250 as md
PC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"; LF = ["lc", "lc3", "lc7"]


def scenes(bb, plat, y0, y1):
    """Scenes by day: {day: {id: [(href, scale, offset) red, swir16, qa]}}"""
    R = {}
    for y in range(y0, y1 + 1):
        for x in f.stac(PC, dict(collections=["landsat-c2-l2"], bbox=bb, datetime=f"{y}-04-01T00:00:00Z/{y}-11-30T23:59:59Z", limit=200, query={"platform": {"in": [plat]}})):
            a = x["assets"]
            if not all(k in a for k in ("red", "swir16", "qa_pixel")): continue
            q = []
            for b in ("red", "swir16"): rb = (a[b].get("raster:bands") or [{}])[0]; q.append((a[b]["href"], rb.get("scale", 2.75e-5), rb.get("offset", -.2)))
            R.setdefault(x["properties"]["datetime"][:10], {})[x["id"]] = q + [a["qa_pixel"]["href"]]
    return R


def rqa(href, shp, tr):
    import rasterio as rio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    for k in range(3):
        try:
            with rio.open(href + "?" + f.Token.get()) as s, WarpedVRT(s, crs="EPSG:4326", transform=tr, width=shp[1], height=shp[0], resampling=Resampling.nearest, src_nodata=1, nodata=1) as v: return v.read(1).astype(np.uint16)
        except Exception as e: err = e; time.sleep(4 * (k + 1))  # noqa: BLE001
    raise IOError(str(err)[:120])


def stack(shp, tr, R, color=True, name=""):
    """Codes of the red band (255 none, 253 snow) and of the USGS mask (0 clear, 1 cloud, 2 snow, 255 none) by day."""
    A, Q, T, bad = [], [], [], []; f.Token.get()
    def day(d):
        o, c = np.full((2, *shp), np.nan, np.float32), np.full(shp, 255, np.uint8)
        for r, s, qa in R[d].values():
            q = rqa(qa, shp, tr); ok = (q & 1) == 0
            if not ok.any(): continue
            m = ok & (c == 255); c[m] = np.where(q & 8, 1, np.where(q & 32, 2, 0))[m]
            if color: b = np.stack([f.read(x, "ls", shp, tr) for x in (r, s)]); m = np.isfinite(b).all(0) & ~np.isfinite(o[0]); o[:, m] = b[:, m]
        return o, c
    def safe(d):
        try: return d, day(d)
        except Exception as e: return d, str(e)  # noqa: BLE001
    with ThreadPoolExecutor(8) as ex:
        for d, x in ex.map(safe, sorted(R)):
            if isinstance(x, str): bad.append((d, x)); continue
            o, c = x
            if (c < 255).mean() < .2: continue
            r, s = o; nd = (r - s) / np.maximum(r + s, 1e-3); snow = (r > .15) & ((nd > .4) | ((nd > .2) & (r < .45))); A.append(np.where(~np.isfinite(r), 255, np.where(snow, 253, np.clip(np.maximum(r, 0) * 200, 0, 250))).astype(np.uint8)); Q.append(c); T.append(d)
    print("OUT", name, "days", len(R), "kept", len(T), "failed", len(bad), bad[:2], flush=True); return np.array(A), np.array(Q), pd.to_datetime(T)


def qfreq(Q, T, sel):
    """Warm-season cloud frequency of the USGS mask with equal month weights, and the number of days."""
    K, N = [], []
    for m in range(5, 11): x = Q[sel & (T.month == m)]; K.append((x == 1).sum(0)); N.append((x < 2).sum(0))
    K, N = np.array(K, float), np.array(N, float); return np.where((N >= 4).all(0), (K / np.maximum(N, 1)).mean(0), np.nan).astype(np.float32), N.sum(0).astype(np.float32)


def area(key):
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE", GDAL_CACHEMAX="1024"); f.RG.update(md.AR); H, W, tr = f.grid(key); bb = list(f.RG[key][1:]); O = {}
    for s, plat, y0, y1 in (("l5", "landsat-5", 1984, 2012), ("l7", "landsat-7", 1999, 2021), ("l8", ["landsat-8", "landsat-9"], 2013, 2026)):
        R = {}
        for p in ([plat] if isinstance(plat, str) else plat):
            for d, x in scenes(bb, p, y0, y1).items(): R.setdefault(d, {}).update(x)
        A, Q, T = stack((H, W), tr, R, s != "l8", f"{key} {s}"); odd = np.asarray(T.year % 2 == 1); al = np.ones(len(T), bool)
        for t, w in (("", al), ("_a", odd), ("_b", ~odd)):
            O[f"{s}q{t}"], O[f"{s}qn{t}"] = qfreq(Q, T, w)
            if s != "l8": O[f"{s}{t}"], c, O[f"{s}n{t}"] = f.freq(A, T, w)
            if s != "l8" and t == "": O[f"{s}_clr"] = c
        O[f"{s}q_snow"] = ((Q == 2).sum(0) / np.maximum((Q < 255).sum(0), 1)).astype(np.float32)
        if s != "l8":
            x = A[np.isin(T.month, range(5, 11))]; y = Q[np.isin(T.month, range(5, 11))]; print("OUT", key, s, "frequency %.3f, USGS mask %.3f" % (np.nanmean(O[s]), np.nanmean(O[f"{s}q"])), "| red missing where the mask has a value %.4f (cloudy %.4f, clear %.4f)" % (((x == 255) & (y < 255)).sum() / max((y < 255).sum(), 1), ((x == 255) & (y == 1)).sum() / max((y == 1).sum(), 1), ((x == 255) & (y == 0)).sum() / max((y == 0).sum(), 1)), "| cloudy red codes", np.percentile(x[(y == 1) & (x < 251)], [5, 50, 95]).tolist(), "| days", float(np.median(O[f"{s}n"])), flush=True)
        else: print("OUT", key, s, "USGS mask %.3f" % np.nanmean(O["l8q"]), "days", float(np.median(O["l8qn"])), flush=True)
    Path("l").mkdir(exist_ok=True); np.savez_compressed(f"l/l_{key}.npz", **O)


def mix(o, t="", k=""):
    """Landsat 5 and 7 frequencies averaged by the number of days (k = 'q' for the USGS mask)."""
    a, b = o[f"l5{k}{t}"], o[f"l7{k}{t}"]; n = [np.where(np.isfinite(x), o[f"{s}{k}n{t}"], 0) for x, s in ((a, "l5"), (b, "l7"))]; w = n[0] + n[1]; return np.where(w > 0, (np.nan_to_num(a) * n[0] + np.nan_to_num(b) * n[1]) / np.maximum(w, 1), np.nan).astype(np.float32)


if __name__ == "__main__": area(sys.argv[2]) if sys.argv[1] == "area" else __import__("landsat57_score").score()
