"""Terra MODIS 250 m daily red images (NASA GIBS) as a finer observation for the 100 m map (docs/MODIS250_PLAN.md). probe | fetch YEAR | extra KEY | score"""
import sys, glob, io, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afternoon as af, fine100 as f, fine_japan as fj, holdout12 as h
G = 360 / 163840; LAY = "MODIS_Terra_CorrectedReflectance_TrueColor"; MAXD = 250.                       # GIBS 250 m grid: 0.002197265625 deg
A13 = {k: f.RG[k] for k in fj.DEV}; A16 = {**h.H12, **fj.NEW}; AR = {**A13, **A16}


def shape(la):
    """Longitude of the descending ground track relative to its longitude at 35 N (inclination 98.2 deg, period 98.88 min)."""
    i = np.radians(98.2)
    def g(a): u = np.arcsin(np.clip(np.sin(np.radians(a)) / np.sin(i), -1, 1)); return -(np.degrees(np.arctan2(np.cos(i) * np.sin(u), np.cos(u))) - u / (2 * np.pi) * 98.88 / 1436.07 * 360)
    return g(np.asarray(la, float)) - g(35.)


def near(L, la, lo):
    """Distance (km) from the nearest ground track; L = track longitudes at 35 N."""
    lean = np.gradient(shape(np.array([34.9, 35.1])), .2)[0] * np.cos(np.radians(35)); return min(abs(lo - (l + float(shape(la)))) for l in L) * 111.2 * np.cos(np.radians(la)) / np.sqrt(1 + lean ** 2)


def track(S, d):
    """Longitudes at 35 N of the day's descending tracks between 110 and 160 E (the 34.5-35.5 N strip), and the scatter of the fitted lean."""
    from PIL import Image
    b = af.get(S, "OrbitTracks_Terra_Descending", d, (110, 34.5, 160, 35.5), 5000, 100, "image/png")
    if not b: return [], np.nan
    x = np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))[..., 3] > 128; o = []
    for r in range(0, 100, 5): c = np.flatnonzero(x[r]); o += [(110 + float(v.mean()) / 100 - float(shape(35.5 - (r + .5) / 100))) for v in np.split(c, np.flatnonzero(np.diff(c) > 30) + 1) if 0 < len(v) < 60] if len(c) else []
    if not o: return [], np.nan
    o = np.sort(o); s = [v for v in np.split(o, np.flatnonzero(np.diff(o) > 5) + 1) if len(v) >= 5]; return [float(np.median(v)) for v in s], float(np.max([v.std() for v in s])) if s else np.nan


def win(key, pad=4):
    """Native GIBS window of an area: first column, first row, columns, rows."""
    _, w, s, e, n = AR[key]; c0, r0 = int(np.floor((w + 180) / G)) - pad, int(np.floor((90 - n) / G)) - pad; return c0, r0, int(np.ceil((e + 180) / G)) + pad - c0, int(np.ceil((90 - s) / G)) + pad - r0


def image(S, key, d, fmt="image/png"):
    from PIL import Image
    c, r, w, k = win(key); b = af.get(S, LAY, d, (-180 + c * G, 90 - (r + k) * G, -180 + (c + w) * G, 90 - r * G), w, k, fmt)
    return None if b is None else np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def code(p):
    r = np.interp(p[..., 0].astype(float), af.OUTV, af.INV) / 255 * 1.11 - .01; return np.where(p.max(-1) <= 2, 255, np.clip(np.round(r * 200), 0, 250)).astype(np.uint8)


def session():
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; return S


def probe():
    from PIL import Image
    S = session()
    for y in (2001, 2010, 2019):
        for d in pd.date_range(f"{y}-07-01", periods=17): L, s = track(S, d); print("OUT", f"{d:%Y-%m-%d}", np.round(L, 2).tolist(), "scatter %.3f" % s)
    d = pd.Timestamp("2010-07-01"); D = pd.date_range("2010-08-01", periods=16); key = "minamialps"; _, w, s, e, n = AR[key]
    for d in D:
        L, _ = track(S, d); q = near(L, (s + n) / 2, (w + e) / 2) if L else np.nan
        if q > MAXD: continue
        t = time.time(); a = image(S, key, d); t1 = time.time() - t; c, r, wd, k = win(key); tx, ty = (c + wd // 2) // 512, (r + k // 2) // 512; u = S.get(f"https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{LAY}/default/{d:%Y-%m-%d}/250m/8/{ty}/{tx}.jpg", timeout=60); b = np.asarray(Image.open(io.BytesIO(u.content)).convert("RGB")); y0, x0 = max(r, ty * 512), max(c, tx * 512); y1, x1 = min(r + k, ty * 512 + 512), min(c + wd, tx * 512 + 512); p, z = a[y0 - r:y1 - r, x0 - c:x1 - c].astype(int), b[y0 - ty * 512:y1 - ty * 512, x0 - tx * 512:x1 - tx * 512].astype(int)
        print("OUT", f"{d:%Y-%m-%d}", "distance %.0f km" % q, a.shape, "%.2f s" % t1, "WMS against the original tile: size", p.shape, "largest difference", int(abs(p - z).max()), "mean %.3f" % abs(p - z).mean(), "| red quantiles", np.quantile(code(a), [.05, .5, .95]).tolist(), "tile bytes", len(u.content))


def fetch(year):
    S = session(); D = pd.date_range(f"{year}-05-01", f"{year}-10-31"); O, T, N, nt = {k: [] for k in AR}, {k: [] for k in AR}, 0, 0
    for d in D:
        L, _ = track(S, d); nt += bool(L)
        for k, (_, w, s, e, n) in AR.items():
            if not L or near(L, (s + n) / 2, (w + e) / 2) > MAXD: continue
            p = image(S, k, d); N += 1
            if p is None: continue
            c = code(p)
            if (c == 255).mean() > .5: continue
            O[k].append(c); T[k].append(f"{d:%Y%m%d}")
        if d.day == 1: print("OUT", f"{d:%Y-%m-%d}", "requests", N, flush=True)
    Path("m").mkdir(exist_ok=True); np.savez_compressed(f"m/m_{year}.npz", **{f"a_{k}": np.array(v, np.uint8) for k, v in O.items() if v}, **{f"d_{k}": np.array(v) for k, v in T.items() if v}); print("OUT done", year, "days with a track", nt, "of", len(D), "requests", N, "scenes per area", {k: len(v) for k, v in T.items()})


def freq(key):
    """MODIS cloud frequency on the 100 m grid (all days, odd and even years) from the native 250 m pixels, and the number of days."""
    import rasterio as rio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    A, T = [], []
    for x in sorted(glob.glob("m/**/m_*.npz", recursive=True)):
        q = np.load(x)
        if f"a_{key}" in q.files: A.append(q[f"a_{key}"]); T += q[f"d_{key}"].astype(str).tolist()
    A = np.concatenate(A); T = pd.to_datetime(T); odd = np.asarray(T.year % 2 == 1); c, r, _, _ = win(key); H, W, tr = f.grid(key); src = from_origin(-180 + c * G, 90 - r * G, G, G); o, raw = [], []
    for sel in (np.ones(len(T), bool), odd, ~odd):
        k, _, n = f.freq(A, T, sel); z = np.full((H, W), np.nan, np.float32); reproject(k, z, src_transform=src, src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); o.append(z); raw.append((k, n))
    return o, raw[0]


if __name__ == "__main__":
    c = sys.argv[1]; probe() if c == "probe" else fetch(sys.argv[2]) if c == "fetch" else (f.RG.update(AR), f.extra(sys.argv[2])) if c == "extra" else __import__("modis250_score").score()
