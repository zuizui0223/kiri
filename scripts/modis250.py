"""Terra MODIS 250 m daily red images (NASA GIBS) as a finer observation for the 100 m map (docs/MODIS250_PLAN.md). probe | fetch YEAR | extra KEY | score | japan YEAR | jfreq | jtrain | jtiles K N | jcheck"""
import sys, glob, io, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afternoon as af, fine100 as f, fine_japan as fj, holdout12 as h
G = 360 / 163840; LAY = "MODIS_Terra_CorrectedReflectance_TrueColor"; MAXD = 250.                       # GIBS 250 m grid: 0.002197265625 deg
A13 = {k: f.RG[k] for k in fj.DEV}; A16 = {**h.H12, **fj.NEW}; AR = {**A13, **A16}


SATS = {"terra": (LAY, "OrbitTracks_Terra_Descending", 98.2, 98.88, -1), "aqua": ("MODIS_Aqua_CorrectedReflectance_TrueColor", "OrbitTracks_Aqua_Ascending", 98.2, 98.83, 1), "npp": ("VIIRS_SNPP_CorrectedReflectance_TrueColor", "OrbitTracks_Suomi_NPP_Ascending", 98.7, 101.44, 1), "j01": ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "OrbitTracks_NOAA-20_Ascending", 98.7, 101.44, 1), "j02": ("VIIRS_NOAA21_CorrectedReflectance_TrueColor", "OrbitTracks_NOAA-21_Ascending", 98.7, 101.44, 1)}; CUR = ["terra"]


def shape(la):
    """Longitude of the ground track of the current satellite relative to its longitude at 35 N."""
    _, _, inc, per, sg = SATS[CUR[0]]; i = np.radians(inc)
    def g(a): u = np.arcsin(np.clip(np.sin(np.radians(a)) / np.sin(i), -1, 1)); return sg * (np.degrees(np.arctan2(np.cos(i) * np.sin(u), np.cos(u))) - u / (2 * np.pi) * per / 1436.07 * 360)
    return g(np.asarray(la, float)) - g(35.)


def near(L, la, lo):
    """Distance (km) from the nearest ground track; L = track longitudes at 35 N."""
    lean = np.gradient(shape(np.array([34.9, 35.1])), .2)[0] * np.cos(np.radians(35)); return min(abs(lo - (l + float(shape(la)))) for l in L) * 111.2 * np.cos(np.radians(la)) / np.sqrt(1 + lean ** 2)


def track(S, d):
    """Longitudes at 35 N of the day's descending tracks between 110 and 160 E (the 34.5-35.5 N strip), and the scatter of the fitted lean."""
    from PIL import Image
    b = af.get(S, SATS[CUR[0]][1], d, (110, 34.5, 160, 35.5), 5000, 100, "image/png")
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
    c, r, w, k = win(key); b = af.get(S, SATS[CUR[0]][0], d, (-180 + c * G, 90 - (r + k) * G, -180 + (c + w) * G, 90 - r * G), w, k, fmt)
    return None if b is None else np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def code(p):
    r = np.interp(p[..., 0].astype(float), af.OUTV, af.INV) / 255 * 1.11 - .01; return np.where(p.max(-1) <= 2, 255, np.clip(np.round(r * 200), 0, 250)).astype(np.uint8)


def session():
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; return S


def probe2():
    S = session()
    for sat, y in (("aqua", 2003), ("aqua", 2021), ("npp", 2022), ("npp", 2026), ("j01", 2022), ("j02", 2024), ("j02", 2026)):
        CUR[0] = sat; n = 0
        for d in pd.date_range(f"{y}-08-01", periods=8):
            L, sc = track(S, d); q = {k: round(float(near(L, (a[2] + a[4]) / 2, (a[1] + a[3]) / 2))) for k, a in AR.items()} if L else {}; k = min(q, key=q.get) if q else None; p = image(S, k, d) if k else None; print("OUT", sat, f"{d:%Y-%m-%d}", np.round(L, 2).tolist(), "scatter %.3f" % sc, "| nearest area", k, q.get(k), "km, red codes", None if p is None else np.quantile(code(p), [.05, .5, .95]).tolist())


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


def fetch(year, sat="terra"):
    CUR[0] = sat; S = session(); D = pd.date_range(f"{year}-05-01", f"{year}-10-31"); O, T, N, nt = {k: [] for k in AR}, {k: [] for k in AR}, 0, 0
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
    Path("m").mkdir(exist_ok=True); np.savez_compressed(f"m/m_{year}.npz" if sat == "terra" else f"m/{sat}_{year}.npz", **{f"a_{k}": np.array(v, np.uint8) for k, v in O.items() if v}, **{f"d_{k}": np.array(v) for k, v in T.items() if v}); print("OUT done", year, "days with a track", nt, "of", len(D), "requests", N, "scenes per area", {k: len(v) for k, v in T.items()})


def dephase(k, r, c):
    """Take out the mean pattern that repeats every 8 pixels of the GIBS grid (JPEG blocks)."""
    from scipy.ndimage import uniform_filter as uf
    v = np.isfinite(k); a = np.where(v, k - uf(np.where(v, k, 0), 9) / np.maximum(uf(v.astype(np.float32), 9), 1e-6), np.nan); i, j = np.indices(k.shape); q = ((i + r) % 8) * 8 + (j + c) % 8; return k - np.array([np.nanmean(a[q == u]) for u in range(64)], np.float32)[q]


def freq(key, pat="m", dp=False):
    """MODIS cloud frequency on the 100 m grid (all days, odd and even years) from the native 250 m pixels, and the number of days."""
    import rasterio as rio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    A, T = [], []
    for x in sorted(glob.glob(f"m/**/{pat}_*.npz", recursive=True)):
        q = np.load(x)
        if f"a_{key}" in q.files: A.append(q[f"a_{key}"]); T += q[f"d_{key}"].astype(str).tolist()
    A = np.concatenate(A); T = pd.to_datetime(T); odd = np.asarray(T.year % 2 == 1); c, r, _, _ = win(key); H, W, tr = f.grid(key); src = from_origin(-180 + c * G, 90 - r * G, G, G); o, raw = [], []
    for sel in (np.ones(len(T), bool), odd, ~odd):
        k, _, n = f.freq(A, T, sel); k = dephase(k, r, c) if dp else k; z = np.full((H, W), np.nan, np.float32); reproject(k, z, src_transform=src, src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); o.append(z); raw.append((k, n))
    return o, raw[0]


def subtiles():
    """0.5-degree production tiles with at least five 500 m pixels at 200 m or higher (same list as fine_japan.tiles)."""
    import slope_japan as sj
    q = np.load("p/px.npz"); u = q["z"] >= 200; T = pd.DataFrame(dict(a=(np.floor(sj.latc(q["i"]) * 2) / 2)[u], o=(np.floor(sj.lonc(q["j"]) * 2) / 2)[u])).value_counts().reset_index(name="n"); return T[T.n >= 5].sort_values(["a", "o"])[["a", "o"]].to_numpy()


P_ = .03; NG = 4                                                                                         # padding of a production tile (deg), number of storage groups
def twin(a, o, pad=4):  # noqa: E302
    c0, r0 = int(np.floor((o - P_ + 180) / G)) - pad, int(np.floor((90 - a - .5 - P_) / G)) - pad; return c0, r0, int(np.ceil((o + .5 + P_ + 180) / G)) + pad - c0, int(np.ceil((90 - a + P_) / G)) + pad - r0


def tile(S, d, tx, ty):
    from PIL import Image
    err = None
    for k in range(5):
        try:
            r = S.get(f"https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{LAY}/default/{d:%Y-%m-%d}/250m/8/{ty}/{tx}.jpg", timeout=60)
            if r.status_code == 200: return code(np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")))
            err = r.status_code
            if err == 404: return "gap"                                                                     # no image that day (the instrument was off)
        except Exception as e: err = type(e).__name__  # noqa: BLE001
        time.sleep(4 * (k + 1))
    print("OUT FAIL tile", f"{d:%Y-%m-%d}", tx, ty, err, flush=True); return None


def japan(year):
    """All production tiles for one year, days chosen by the distance of the tile centre as in the trial; sea set to unknown."""
    import slope_japan as sj
    from scipy.ndimage import binary_dilation
    S = session(); L = subtiles(); q = np.load("p/px.npz"); land = np.zeros((sj.NR, sj.NC), bool); land[q["i"], q["j"]] = True; land = binary_dilation(land, iterations=2); O, T, SEA, nreq, fail, gap = [[] for _ in L], [[] for _ in L], [], 0, 0, 0
    for a, o in L: c, r, w, k = twin(a, o); la, lo = 90 - (r + np.arange(k) + .5) * G, -180 + (c + np.arange(w) + .5) * G; SEA.append(~land[np.clip(((sj.N - la) / sj.D).astype(int), 0, sj.NR - 1)][:, np.clip(((lo - sj.W) / sj.D).astype(int), 0, sj.NC - 1)])
    for d in pd.date_range(f"{year}-05-01", f"{year}-10-31"):
        t, _ = track(S, d); C = {}
        if not t: continue
        for n, (a, o) in enumerate(L):
            if near(t, a + .25, o + .25) > MAXD: continue
            c, r, w, k = twin(a, o); z = np.full((k, w), 255, np.uint8)
            for ty in range(r // 512, (r + k - 1) // 512 + 1):
                for tx in range(c // 512, (c + w - 1) // 512 + 1):
                    if (tx, ty) not in C: v = tile(S, d, tx, ty); nreq += 1; fail += v is None; gap += isinstance(v, str); C[tx, ty] = None if isinstance(v, str) else v
                    if C[tx, ty] is None: continue
                    y0, y1, x0, x1 = max(r, ty * 512), min(r + k, ty * 512 + 512), max(c, tx * 512), min(c + w, tx * 512 + 512); z[y0 - r:y1 - r, x0 - c:x1 - c] = C[tx, ty][y0 - ty * 512:y1 - ty * 512, x0 - tx * 512:x1 - tx * 512]
            if (z == 255).mean() > .5: continue
            z[SEA[n]] = 255; O[n].append(z); T[n].append(f"{d:%Y%m%d}")
        if d.day == 1: print("OUT", f"{d:%Y-%m-%d}", "tiles read", nreq, flush=True)
    for g in range(NG): Path(f"mj{g}").mkdir(exist_ok=True); ix = np.array_split(np.arange(len(L)), NG)[g]; np.savez_compressed(f"mj{g}/j_{year}.npz", **{f"a_{L[n][0]:.1f}_{L[n][1]:.1f}": np.array(O[n], np.uint8) for n in ix if O[n]}, **{f"d_{L[n][0]:.1f}_{L[n][1]:.1f}": np.array(T[n]) for n in ix if O[n]})
    print("OUT done", year, "production tiles", len(L), "read", nreq, "failed", fail, "no image", gap, "days per tile", np.quantile([len(x) for x in T], [0, .25, .5, .75, 1]).tolist()); assert fail < .01 * nreq and gap < .15 * nreq


def jfreq():
    """Cloud frequency of each production tile in this storage group on the native 250 m pixels."""
    F = [np.load(x) for x in sorted(glob.glob("mj/**/j_*.npz", recursive=True))]; K = sorted({k[2:] for x in F for k in x.files if k[:2] == "a_"}); Path("mf").mkdir(exist_ok=True); print("OUT years", len(F), "tiles", len(K)); assert len(F) == 19
    for k in K:
        A = np.concatenate([x["a_" + k] for x in F if "a_" + k in x.files]); T = pd.to_datetime(np.concatenate([x["d_" + k] for x in F if "d_" + k in x.files]).astype(str)); v = (A < 255).any(0); z = {}
        for t, sel in (("k", np.ones(len(T), bool)), ("a", np.asarray(T.year % 2 == 1)), ("b", np.asarray(T.year % 2 == 0))): y = np.full(v.shape, np.nan, np.float32); y[v] = f.freq(A[:, v], T, sel)[0]; z[t] = y
        np.savez_compressed(f"mf/f_{k}.npz", days=len(T), **z); print("OUT", k, "days", len(T), "land with a value %.3f" % np.isfinite(z["k"][v]).mean(), "frequency %.3f" % np.nanmean(z["k"]) if np.isfinite(z["k"]).any() else "", flush=True)


def jtrain():
    """The V1.3.2 models again (unchanged settings) and the model with MODIS, all from the 13 training areas."""
    import joblib, modis250_score as ms
    from sklearn.ensemble import HistGradientBoostingRegressor as GB
    fj.train(); f.RG.update(AR); rng = np.random.default_rng(0); X = []
    for key in A13:
        q, g, p, M, _, _, _ = ms.load(key); m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + p + g["s2c"] + M) & (g["g_z"] > 100); d = ms.feats(g, g["s2c"], p, M, m); d["ls"] = q["ls"] - f.box(q["ls"], m); i, j = np.nonzero(m & np.isfinite(d["ls"] + d["hm"])); k = rng.permutation(len(i))[:90_000]; X.append(pd.DataFrame({a: b[i[k], j[k]] for a, b in d.items()}))
    X = pd.concat(X, ignore_index=True); c = [x for x in X if x.startswith("g_")] + ["gz", "hm", "sc", "sc3", "sc7"] + ms.MF; joblib.dump(dict(c=c, m=GB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0).fit(X[c].to_numpy(np.float32), X.ls)), "model/modis.joblib"); print("OUT trained on", len(X), "rows, features", c)


def jtiles(k, n):
    """100 m map by production tile: forest with MODIS (1), other land (2, as in V1.3.2), forest without a MODIS value (3, as in V1.3.2)."""
    import os, joblib, rasterio as rio, modis250_score as ms
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); M0, M1 = joblib.load("model/m.joblib"), joblib.load("model/modis.joblib"); L = np.array_split(subtiles(), n)[k]; cache, P, D = {}, 30, .001; Path("t").mkdir(exist_ok=True)
    for a, o in L:
        f.RG["x"] = ("x", round(o - P * D, 3), round(a - P * D, 3), round(o + .5 + P * D, 3), round(a + .5 + P * D, 3)); z, mg = f.glo30("x"); g = {"g_" + a_: b for a_, b in f.terrain(z, mg, a).items()}; del z; fj.water.tree = None; wt = fj.water("x"); tree = fj.water.tree if fj.water.tree is not None else np.zeros_like(wt); H, W, tr = f.grid("x")
        p, pw = fj.hima("x", "warm_1030"), fj.hima("x", "warm"); land = (g["g_z"] > 0) & np.isfinite(p + pw) & (wt < .5); s2c = fj.s2cog("x", cache); m = land & (tree >= .8) & np.isfinite(s2c); out = np.full((4, *land.shape), np.nan, np.float32); M = np.full((H, W), np.nan, np.float32); x = glob.glob(f"mf/**/f_{a:.1f}_{o:.1f}.npz", recursive=True)
        if x: c, r, _, _ = twin(a, o); reproject(np.load(x[0])["k"], M, src_transform=from_origin(-180 + c * G, 90 - r * G, G, G), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
        mm = m & np.isfinite(M) & (g["g_z"] > 100); kind = np.where(m, 3, np.where(land, 2, 0))
        for mk, use, cols, mod, q in ((land, land & ~m, M0["T"], M0["mT"], 2), (m, m, M0["S"], M0["mS"], 3), (mm, mm, M1["c"], M1["m"], 1)):
            if not use.any(): continue
            d = ms.feats(g, s2c, p, M, mk) if q == 1 else fj.feats(g, s2c if q == 3 else None, p, mk); ok = use & np.isfinite(d["hm"]) & (np.isfinite(d["mc7"]) if q == 1 else True)
            if not ok.any(): continue
            v = mod.predict(np.stack([d[y][ok] for y in cols], 1).astype(np.float32)); out[0][ok] = np.clip(f.box(p, mk)[ok] + v, 0, 1); out[1][ok] = np.clip(f.box(pw, mk)[ok] + v, 0, 1); out[2][ok] = v; kind[ok] = q
        out[3] = kind; c = slice(P, -P); np.savez_compressed(f"t/t_{a:.1f}_{o:.1f}.npz", o=out[:, c, c], z=g["g_z"][c, c], a=a, lo=o); print("OUT", a, o, "land", int(land[c, c].sum()), "kinds", {q: int((kind[c, c] == q).sum()) for q in (1, 2, 3)}, "fine sd %.4f" % np.nanstd(out[2][c, c]), flush=True)


def jcheck():
    """The new map against the public V1.3.2 on the 16 areas, by land kind; steps at the borders of the production tiles."""
    import rasterio as rio
    f.RG.update(A16); rng = np.random.default_rng(0); T = {"V1.3.2": rio.open("z132/kiri_slope_cloud_100m.tif"), "新": rio.open(glob.glob("out/kiri_slope_cloud_v1_japan_100m.tif")[0])}; Qn = rio.open("out/kiri_slope_cloud_v1_quality_100m.tif"); R = []; rd = lambda r, w: r.read(1, window=rio.windows.from_bounds(*w, r.transform).round_offsets().round_lengths())  # noqa: E731
    for k, (nm, w, s, e, n) in A16.items():
        g = np.load(glob.glob(f"f/**/f_{k}.npz", recursive=True)[0]); X = {v: (lambda x: np.where(x < 65535, x * 1e-4, np.nan))(rd(r, (w, s, e, n)).astype(np.float32)) for v, r in T.items()}; m = (rd(Qn, (w, s, e, n)) == 1) & (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(g["ls"] + g["ls_a"] + g["ls_b"] + sum(X.values())) & (g["t_z"] > 100); r = dict(region=k, name=nm)
        for t, dv in (("a", lambda x: x - f.box(x, m)), ("b", lambda x: x - f.cell(x, m))): L, A, B, z = (dv(x) for x in (g["ls"], g["ls_a"], g["ls_b"], g["t_z"])); V = {v: dv(x) for v, x in X.items()}; o = m & np.isfinite(L + A + B + z + sum(V.values())); c = lambda x, y: float(np.corrcoef(x[o], y[o])[0, 1]); q = c(A, B); r.update(n=int(o.sum()), **{f"{t}_rel": 2 * q / (1 + q), f"{t}_elev": c(z, L)}, **{f"{t}_{v}": c(x, L) for v, x in V.items()})  # noqa: E731
        R.append(r)
    R = pd.DataFrame(R); D = {t: h.boot(R[f"{t}_新"] - R[f"{t}_V1.3.2"], rng) for t in "ab"}; F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; o = ["# MODISを足した100 m版（日本全域）：公開中のV1.3.2との比較", "", "手順：docs/MODIS250_PLAN.md　Landsatとの相関、学習に使っていない16山域の森林", "", "|山域|画素|標高（約2.5 km）|V1.3.2|新|Landsat信頼性|500 m内：標高|V1.3.2|新|", "|---|" + "---:|" * 8] + [f"|{r['name']}|{r.n:,}|{r.a_elev:.3f}|{r['a_V1.3.2']:.3f}|{r['a_新']:.3f}|{r.a_rel:.2f}|{r.b_elev:.3f}|{r['b_V1.3.2']:.3f}|{r['b_新']:.3f}|" for _, r in R.iterrows()] + [f"|**平均**||{R.a_elev.mean():.3f}|{R['a_V1.3.2'].mean():.3f}|{R['a_新'].mean():.3f}|{R.a_rel.mean():.2f}|{R.b_elev.mean():.3f}|{R['b_V1.3.2'].mean():.3f}|{R['b_新'].mean():.3f}|", "", f"周囲約2.5 kmとの差：{F(D['a'])}、雑音補正 {(R['a_新'] / np.sqrt(R.a_rel)).mean():.2f}", f"500 m画素の中の差：{F(D['b'])}、雑音補正 {(R['b_新'] / np.sqrt(R.b_rel)).mean():.2f}"]  # noqa: E731
    st = {}
    for v, r in T.items():
        a = r.read(1).astype(np.float32); a[a == 65535] = np.nan; st[v] = []
        for ax in (0, 1): s = np.abs(a[1:] - a[:-1]) if ax == 0 else np.abs(a[:, 1:] - a[:, :-1]); e = (np.arange(s.shape[ax]) + 1) % 500 == 0; st[v].append(float(np.nanmean(np.compress(e, s, ax)) / np.nanmean(np.compress((np.arange(s.shape[ax]) + 1) % 500 == 250, s, ax))))
        del a
    q = Qn.read(1); o += ["", f"0.5°タイルの境目の段差（タイルの中央との比、南北・東西）：V1.3.2 {st['V1.3.2'][0]:.2f}・{st['V1.3.2'][1]:.2f}、新 {st['新'][0]:.2f}・{st['新'][1]:.2f}", f"画素：MODISを使った森林 {int((q == 1).sum()):,}、ほかの土地 {int((q == 2).sum()):,}、MODISの値がない森林 {int((q == 3).sum()):,}"]; Path("chk").mkdir(exist_ok=True); R.round(4).to_csv("chk/areas.csv", index=False); Path("chk/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "extra": f.RG.update(AR); f.extra(a[0])
    elif c == "score": __import__("modis250_score").score()
    elif c == "pm": __import__("modis250_pm").score()
    else: {"probe": probe, "probe2": probe2, "fetch": fetch, "japan": japan, "jfreq": jfreq, "jtrain": jtrain, "jtiles": lambda k, n: jtiles(int(k), int(n)), "jcheck": jcheck}[c](*a)
