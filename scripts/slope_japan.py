"""Japan-wide daytime low-cloud frequency on slopes, 500 m (docs/SLOPE_JAPAN_PLAN.md). prep | probe | extract MONTH | s2 K N | stats K N | merge"""
import sys, glob, re, time, json, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sat_contact as sc, hima500 as hm
D, W, N, NC, NR = .005, 122.0, 46.0, 5000, 4400                    # 122-147 E, 24-46 N, same cell edges as hima500
HM, NCH = [(23, 0), (1, 30), (3, 0), (6, 0)], 10
WLA, WLO = np.arange(46.25, 23.6, -.25), np.arange(121.75, 147.3, .25)
lonc = lambda j: W + (np.asarray(j) + .5) * D  # noqa: E731
latc = lambda i: N - (np.asarray(i) + .5) * D  # noqa: E731


def demtile(q):
    import rasterio as rio, stewartia_species as ss
    for k in range(4):
        try:
            with rio.open(ss.glo90(q[1], q[0])) as f: z = f.read(1).astype(np.float32)
            if z.shape != (1200, 1200): raise ValueError(z.shape)
            v = z.reshape(200, 6, 200, 6); n = (v != 0).sum((1, 3)); return q, np.where(n > 0, v.sum((1, 3)) / np.maximum(n, 1), 0)
        except rio.errors.RasterioIOError as e:
            if "404" in str(e) or "not recognized" in str(e) or "does not exist" in str(e): return q, None
            time.sleep(3)
    return q, None


def prep():
    import requests
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    jp = [f["geometry"] for f in requests.get("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson", timeout=300).json()["features"] if f["properties"]["ADM0_A3"] == "JPN"][0]
    from shapely.geometry import shape, box
    g = shape(jp).buffer(.01); m = rasterize([g.__geo_interface__], (NR, NC), transform=from_origin(W, N, D, D), all_touched=True) > 0; z = np.zeros((NR, NC), np.float32); miss = []
    with ThreadPoolExecutor(8) as ex:
        for (a, o), t in ex.map(demtile, [(a, o) for a in range(24, 46) for o in range(122, 147) if g.intersects(box(o, a, o + 1, a + 1))]):
            if t is None: miss.append((a, o)); continue
            i, j = int(round((N - a - 1) / D)), int(round((o - W) / D)); z[i:i + 200, j:j + 200] = t
    k = m & (z > 0); i, j = np.nonzero(k); Path("p").mkdir(exist_ok=True); np.savez_compressed("p/px.npz", i=i.astype(np.int16), j=j.astype(np.int16), z=z[k]); bad = [q for q in miss if g.buffer(-.02).intersects(box(q[1], q[0], q[1] + 1, q[0] + 1))]
    print("OUT land pixels", k.sum(), ">=200 m", int((z[k] >= 200).sum()), "max", z[k].max(), "area km2 %.0f" % (np.cos(np.radians(latc(i))).sum() * (D * 111.32) ** 2), "tiles without DEM", bad); assert k.sum() > 1.3e6 and not [q for q in bad if q[0] > 30], "DEM incomplete"


def nav(lat, lon, z):
    """0-based fractional full-disk 2 km row / column seen for a point at height z (m)."""
    a, o = np.radians(lat), np.radians(lon - 140.7); q = (6356.7523 / 6378.137) ** 2; c = np.arctan(q * np.tan(a)); rl = 6356.7523 / np.sqrt(1 - (1 - q) * np.cos(c) ** 2) + z / 1000
    r1, r2, r3 = 42164 - rl * np.cos(c) * np.cos(o), -rl * np.cos(c) * np.sin(o), rl * np.sin(c); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2); k = 20466275 / 2 ** 16
    return 2749.5 + np.degrees(np.arcsin(-r3 / rn)) * k, 2749.5 + np.degrees(np.arctan(-r2 / r1)) * k


def cosz(t, lat, lon):
    g = 2 * np.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour + t.minute / 60 - 12) / 24); de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g)); ha = np.radians((t.hour * 60 + t.minute + eq + 4 * lon) / 4 - 180); a = np.radians(lat)
    return np.sin(a) * np.sin(de) + np.cos(a) * np.cos(de) * np.cos(ha)


def one(t, R, C, lat, lon, z, tmp):
    """Codes 0-250 = reflectance / 0.005, 253 = snow surface, 255 = missing; and a flag for high cloud."""
    import fsspec, h5py
    from satpy import Scene
    from scipy.ndimage import map_coordinates as mc, uniform_filter
    ks = [k for k in sc.s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/") if re.search(r"_B0(3_FLDK_R05|5_FLDK_R20)_S0(2|3)10\.DAT", k)]
    if len(ks) != 4: raise IOError(f"L1b files {len(ks)}")
    def dl(k):
        r = sc.get(f"{sc.H9}/{k}")
        if r is None: raise IOError(k)
        p = tmp / Path(k).name; p.write_bytes(r.content); return str(p)
    with ThreadPoolExecutor(4) as ex: fs = list(ex.map(dl, ks))
    s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B03", "B05"]); r0, r1, c0, c1 = int(R.min()) - 3, int(R.max()) + 5, int(C.min()) - 3, int(C.max()) + 5; o = {}
    for b, f in (("B03", 4), ("B05", 1)): q = s[b]; y0 = 0 if q.shape[0] == 5500 * f else 550 * f; o[b] = np.asarray(q[r0 * f - y0:r1 * f - y0, c0 * f:c1 * f].values, np.float32)
    for p in fs: Path(p).unlink()
    if not np.isfinite(o["B03"]).any(): raise IOError("empty window")
    mu = cosz(t, lat, lon); a = np.nan_to_num(o["B03"], nan=-999); v = mc(a, [(R + .5) * 4 - .5 - r0 * 4, (C + .5) * 4 - .5 - c0 * 4], order=1); w3 = mc(uniform_filter(a, 4, origin=-2)[::4, ::4], [R - r0, C - c0], order=1); w5 = mc(np.nan_to_num(o["B05"], nan=-999), [R - r0, C - c0], order=1)
    ok = (v >= 0) & (mu > .15) & (w3 > 0) & (w5 >= 0); m = np.maximum(mu, .15); ref, b3, b5 = v / m * 2, w3 / m / 100, w5 / m / 100; nd = (b3 - b5) / np.maximum(b3 + b5, 1e-3); snow = (b3 > .15) & ((nd > .4) | ((nd > .2) & (b3 < .45)))
    k = [x for x in sc.s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/") if "AHI-CHGT_" in x or "CLOUD_HEIGHT" in x]
    if not k: raise IOError("no CHGT")
    with fsspec.filesystem("http", block_size=2 ** 20).open(f"{sc.H9}/{k[0]}") as fh, h5py.File(fh) as f: h = np.asarray(f["CldTopHght" if "CldTopHght" in f else next(v for v in f if "hght" in v.lower() or "height" in v.lower())][r0:r1, c0:c1], np.float32)[np.round(R).astype(int) - r0, np.round(C).astype(int) - c0]
    return np.where(ok, np.where(snow, 253, np.clip(ref, 0, 250)), 255).astype(np.uint8), np.where(h >= 0, h, 0) > np.maximum(4000, z + 2000)


def times(month): p = pd.Period(month, "M"); return [datetime(p.year, p.month, d, h, m, tzinfo=timezone.utc) for d in range(1, p.days_in_month + 1) for h, m in HM]


def zarr():
    import xarray as xr
    return xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"})


def wind(ds, t):
    for k in range(4):
        try: return np.stack([np.asarray(ds[v].sel(time=np.datetime64(t.replace(tzinfo=None, minute=0))).sel(level=850, latitude=slice(46.25, 23.75), longitude=slice(121.75, 147.25)).values, np.float32) for v in ("u_component_of_wind", "v_component_of_wind")])
        except Exception as e: err = e; time.sleep(4)  # noqa: BLE001
    print("OUT WINDFAIL", t, str(err)[:80]); return np.full((2, len(WLA), len(WLO)), np.nan, np.float32)


def probe():
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); ds = zarr(); q = np.load("p/px.npz"); zz = np.zeros((NR, NC), np.float32); zz[q["i"], q["j"]] = q["z"]
    print("OUT ERA5 valid until", {k: v for k, v in ds.attrs.items() if "valid" in k}, "wind 2026-07", np.nanmean(abs(wind(ds, datetime(2026, 7, 5, 3, tzinfo=timezone.utc)))))
    B = {"Kagoshima": (130, 132, 31, 33), "Kii": (135, 137, 33.4, 35), "Izu-Kanto": (138.5, 141, 34.6, 36.2), "Hokkaido": (140, 143, 41.4, 43.4)}
    for mo, step, tag in (("2024-10", 1, "coast"), ("2025-02", 3, "snow"), ("2026-07", 4, "late")):
        X = {}
        for b, (w, e, s, n) in B.items(): j, i = np.meshgrid(np.arange(int(round((w - W) / D)), int(round((e - W) / D))), np.arange(int(round((N - n) / D)), int(round((N - s) / D)))); X[b] = (i, j)
        i, j = (np.concatenate([v[k].ravel() for v in X.values()]) for k in (0, 1)); z = zz[i, j]; la, lo = latc(i), lonc(j); R, C = nav(la, lo, z); A = []; T = times(mo); T = [t for t in T if t.day % step == 0][:80 if tag == "coast" else 24]
        for t in T:
            t0 = time.time()
            try: a, h = one(t, R, C, la, lo, z, tmp)
            except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100]); continue  # noqa: BLE001
            A.append((a, h)); print("TIME", t, f"{time.time() - t0:.0f}s", flush=True)
        a, h = np.array([x[0] for x in A]), np.array([x[1] for x in A]); k = 0
        for b, (ii, _) in X.items():
            n = ii.size; s_ = slice(k, k + n); k += n; q = a[:, s_]; zq = z[s_]; l = zq > 200; v = q[:, l]; ok = (v < 255) & ~h[:, s_][:, l]; print("OUT", tag, b, "images", len(a), "high cloud %.2f" % h[:, s_][:, l].mean(), "snow %.2f" % (v[ok] == 253).mean(), "median refl of the rest %.2f" % (np.median(v[ok & (v < 253)]) / 200), "snow by 400 m band", [round(float((v[:, (zq[l] >= e) & (zq[l] < e + 400)] == 253)[ok[:, (zq[l] >= e) & (zq[l] < e + 400)]].mean()), 2) for e in (200, 600, 1000, 1400) if ((zq[l] >= e) & (zq[l] < e + 400)).sum() > 50], flush=True)
            if tag == "coast": hm.coast(np.where(q == 253, 255, q).reshape(-1, *ii.shape), zq.reshape(ii.shape))


def extract(month):
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); q = np.load("p/px.npz"); la, lo, z = latc(q["i"]), lonc(q["j"]), q["z"]; R, C = nav(la, lo, z); ds = zarr(); A, H, T, V = [], [], [], []; ts = times(month)
    for t in ts:
        t0 = time.time()
        try:
            with ThreadPoolExecutor(2) as ex: f = ex.submit(wind, ds, t); a, h = one(t, R, C, la, lo, z, tmp); v = f.result()
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        A.append(a); H.append(np.packbits(h)); T.append(t.isoformat()); V.append(v); print("TIME", t, f"{time.time() - t0:.0f}s", flush=True)
    A = np.array(A); H = np.unpackbits(np.array(H), axis=1)[:, :len(z)]; Path("o").mkdir(exist_ok=True)
    for c, k in enumerate(np.array_split(np.arange(len(z)), NCH)): np.savez_compressed(f"o/c{c}_{month}.npz", a=A[:, k], h=np.packbits(H[:, k], axis=1))
    np.savez_compressed(f"o/m_{month}.npz", t=np.array(T), v=np.array(V)); print("OUT", month, len(T), "of", len(ts), "missing %.2f snow %.2f high %.2f wind ok %.2f" % ((A == 255).mean(), (A == 253).mean(), H.mean(), np.isfinite(np.array(V)).mean()))


def classify(a, hi, hod, mon, sel):
    """0 no low cloud, 1 low cloud, 2 hidden by high cloud, 3 snow surface, 255 unknown; clear-sky reference from the selected times only."""
    y = np.full(a.shape, 255, np.uint8); ar = np.arange(a.shape[1])
    for h in np.unique(hod):
        for m in range(1, 13):
            w = sel & (hod == h) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = np.flatnonzero(sel & (hod == h) & (mon == m))
            if w.sum() < 25 or not len(u): continue
            b = a[w]; b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); clr = b[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), ar].astype(np.int16); bad = (n < 25) | (clr > 50)
            for i in u: x = a[i]; y[i] = np.where((x == 255) | bad, 255, np.where(hi[i], 2, np.where(x == 253, 3, (x > clr + 16) & (x > 30))))
    return y


def stats(k, n):
    from scipy.ndimage import map_coordinates
    q = np.load("p/px.npz"); ix = np.array_split(np.arange(len(q["z"])), NCH)[k]; la, lo = latc(q["i"][ix]), lonc(q["j"][ix]); F = sorted(glob.glob(f"o/**/c{k}_*.npz", recursive=True)); M = [np.load(re.sub(r"c\d+_", "m_", f)) for f in F]
    a = np.concatenate([np.load(f)["a"] for f in F]); hi = np.concatenate([np.unpackbits(np.load(f)["h"], axis=1)[:, :len(ix)] for f in F]).astype(bool); t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); V = np.concatenate([m["v"] for m in M]); hod = np.asarray(t.hour)
    j = t + pd.Timedelta(hours=9); mon = np.asarray(j.month); half = np.asarray((j.tz_convert(None) - pd.Timestamp("2023-08-01")).days // 10 % 2).astype(bool); assert len(t) == len(a); HO = [23, 1, 3, 6]; P = len(ix)          # 08:00 JST belongs to the next UTC-labelled day
    def tab(y, code): return np.stack([np.stack([((y[(mon == m) & (hod == h)] == code) if code < 9 else (y[(mon == m) & (hod == h)] < 255)).sum(0) for h in HO]) for m in range(1, 13)]).astype(np.float32)
    def mean(K, Q, ms, hs=(0, 1, 2, 3), need=30):
        k_, n_ = K[[m - 1 for m in ms]][:, list(hs)].sum(1), Q[[m - 1 for m in ms]][:, list(hs)].sum(1); return np.where((n_ >= need).all(0), (k_ / np.maximum(n_, 1)).mean(0), np.nan)
    y = classify(a, hi, hod, mon, np.ones(len(t), bool)); K, Q, Hh, Sn = tab(y, 1), tab(y, 9), tab(y, 2), tab(y, 3); warm = (5, 6, 7, 8, 9, 10); o = dict(annual=mean(K, Q, range(1, 13)), MAM=mean(K, Q, (3, 4, 5)), JJA=mean(K, Q, (6, 7, 8)), SON=mean(K, Q, (9, 10, 11)), DJF=mean(K, Q, (12, 1, 2)), warm=mean(K, Q, warm))
    for h, nme in enumerate(("0800", "1030", "1200", "1500")): o["warm_" + nme] = mean(K, Q, warm, (h,), 15)
    o["warm_high"] = mean(Hh, Q, warm); o["t1030_son"] = mean(K, Q, range(6, 12), (1,), 15); o["n_warm"] = Q[4:10].sum((0, 1)); o["snow_months"] = ((Sn.sum(1) / np.maximum(Q.sum(1), 1) > .1) | (Q.sum(1) < 30)).sum(0).astype(np.float32); o["snow_warm"] = Sn[4:10].sum((0, 1)) / np.maximum(Q[4:10].sum((0, 1)), 1)
    wk, wn = np.zeros((4, P), np.float32), np.zeros((4, P), np.float32); co = [(WLA[0] - la) / .25, (lo - WLO[0]) / .25]
    for i in np.flatnonzero(np.isin(mon, warm) & np.isfinite(V).all((1, 2, 3))):
        u, v = (map_coordinates(V[i, c], co, order=1) for c in (0, 1)); s = np.where(abs(v) >= abs(u), np.where(v < 0, 0, 2), np.where(u < 0, 1, 3)); s = np.where(np.hypot(u, v) >= 3, s, 9)       # wind FROM N, E, S, W
        for c in range(4): g = (s == c) & (y[i] < 255); wn[c] += g; wk[c] += g & (y[i] == 1)
    for c, nme in enumerate("NESW"): o["wind_" + nme] = np.where(wn[c] >= 40, wk[c] / np.maximum(wn[c], 1), np.nan); o["n_wind_" + nme] = wn[c]
    del y
    for g, s in (("A", half), ("B", ~half)): y = classify(a, hi, hod, mon, s); o["half" + g] = mean(tab(y, 1), tab(y, 9), warm, need=15); del y
    Path("st").mkdir(exist_ok=True); np.savez_compressed(f"st/s_{k}.npz", ix=ix, nt=len(t), **{a_: np.asarray(b, np.float32) for a_, b in o.items()}); print("OUT chunk", k, "times", len(t), "pixels", P, {a_: round(float(np.nanmean(b)), 3) for a_, b in o.items()})


def s2(k, n):
    import rasterio as rio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.transform import from_origin
    names = sorted(set(subprocess.run("gh api repos/$GH_REPO/actions/runs/50450289907/artifacts --paginate -q '.artifacts[]|select(.name|startswith(\"jp-cog-\"))|.name'", shell=True, capture_output=True, text=True).stdout.split())); print("OUT s2 tiles", len(names)); assert len(names) >= 149
    s_, c_ = np.zeros((NR, NC), np.float32), np.zeros((NR, NC), np.uint8)
    for nme in names[k::n]:
        for _ in range(3):
            shutil.rmtree("dl", ignore_errors=True); r = subprocess.run(["gh", "run", "download", "50450289907", "-n", nme, "-D", "dl"], capture_output=True, text=True)
            if r.returncode == 0: break
            time.sleep(20)
        f = glob.glob("dl/*_s2cloud_20m.tif")
        if not f: print("OUT MISSING", nme, r.stderr[:100]); continue
        with rio.open(f[0]) as s:
            w, b, e, t = transform_bounds(s.crs, "EPSG:4326", *s.bounds); i0, i1, j0, j1 = max(int((N - t) / D), 0), min(int((N - b) / D) + 1, NR), max(int((w - W) / D), 0), min(int((e - W) / D) + 1, NC); g = []; ds = [d or "" for d in s.descriptions]
            for bn in ("cloud_JJA", "cloud_SON"): a = s.read(ds.index(bn) + 1).astype(np.float32); a[a == 65535] = np.nan; d = np.full((i1 - i0, j1 - j0), np.nan, np.float32); reproject(a, d, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=from_origin(W + j0 * D, N - i0 * D, D, D), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average); g.append(d / 1e4)
        v = (g[0] + g[1]) / 2; q = np.isfinite(v); s_[i0:i1, j0:j1][q] += v[q]; c_[i0:i1, j0:j1][q] += 1; print("s2", nme, int(q.sum()), flush=True)
    Path("s2o").mkdir(exist_ok=True); np.savez_compressed(f"s2o/s2_{k}.npz", s=s_, c=c_)


def local_diff(f, z, m):
    """f minus the local mean at the same elevation: 0.5-degree nodes, +-0.75-degree tent-weighted 100 m bands, blended bilinearly."""
    out, wt = np.zeros(f.shape, np.float64), np.zeros(f.shape, np.float64); v = m & np.isfinite(f); S, Hh = int(round(.5 / D)), int(round(.75 / D)); b = np.floor(z / 100).astype(int)
    for ci in range(0, NR + 1, S):
        for cj in range(0, NC + 1, S):
            i0, i1, j0, j1 = max(ci - Hh, 0), min(ci + Hh, NR), max(cj - Hh, 0), min(cj + Hh, NC); vv = v[i0:i1, j0:j1]
            if vv.sum() < 150: continue
            I, J = np.nonzero(vv); di, dj = abs(I + i0 + .5 - ci), abs(J + j0 + .5 - cj); w = (1 - di / Hh) * (1 - dj / Hh); zz, ff, bb = z[i0:i1, j0:j1][vv], f[i0:i1, j0:j1][vv], b[i0:i1, j0:j1][vv]; c = np.bincount(bb); sw = np.maximum(np.bincount(bb, w), 1e-9); ks = np.flatnonzero(c >= 15)
            if len(ks) < 2: continue
            h = np.maximum(1 - di / S, 0) * np.maximum(1 - dj / S, 0); g = h > 0; p = np.interp(zz[g], (np.bincount(bb, w * zz) / sw)[ks], (np.bincount(bb, w * ff) / sw)[ks]); out[I[g] + i0, J[g] + j0] += h[g] * p; wt[I[g] + i0, J[g] + j0] += h[g]
    return np.where(v & (wt > 0), f - out / np.maximum(wt, 1e-9), np.nan).astype(np.float32)


def merge():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, rasterio as rio
    from matplotlib import font_manager as fm
    from rasterio.transform import from_origin
    from scipy.ndimage import uniform_filter
    from scipy.stats import binomtest
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); i, j = q["i"].astype(int), q["j"].astype(int); z = np.zeros((NR, NC), np.float32); z[i, j] = q["z"]; L = {}; nt = 0
    for f in sorted(glob.glob("st/**/s_*.npz", recursive=True)):
        s = np.load(f); ix = s["ix"]; nt = max(nt, int(s["nt"]))
        for k in s.files:
            if k not in ("ix", "nt") and not k.startswith("n_wind"): L.setdefault(k, np.full((NR, NC), np.nan, np.float32))[i[ix], j[ix]] = s[k]
    S = np.zeros((NR, NC), np.float32); C = np.zeros((NR, NC), np.float32)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; C += g["c"]
    S = np.where((C > 0) & (z > 0), S / np.maximum(C, 1), np.nan); hill = z >= 200; dwarm = local_diff(L["warm"], z, hill); rows = []; flag = np.full((NR, NC), 0, np.uint8); wz = np.gradient(uniform_filter(z, 11)); gy, gx = -wz[0] / (D * 111320), wz[1] / (D * 111320 * np.cos(np.radians(latc(np.arange(NR))))[:, None])
    for a in range(0, NR, 200):
        for o in range(0, NC, 200):
            s_ = (slice(a, a + 200), slice(o, o + 200)); m, zz = hill[s_], z[s_]
            if (m & np.isfinite(L["warm"][s_])).sum() < 400: flag[s_] = np.where(m, 2, 0); continue
            rs = {k: hm.resid(v[s_], zz, m)[0] if (m & np.isfinite(v[s_])).sum() > 300 else np.full(m.shape, np.nan) for k, v in dict(F=L["warm"], A=L["halfA"], B=L["halfB"], h=L["t1030_son"], s=S).items()}; v = np.isfinite(rs["F"]); t1 = hm.corr(rs["A"], rs["B"], rng); t2 = hm.corr(rs["h"], rs["s"], rng) if (np.isfinite(rs["h"]) & np.isfinite(rs["s"])).sum() > 300 else (np.nan,) * 3; ok = t1[0] >= .5 and t2[1] > 0; flag[s_] = np.where(m, 1 if ok else 3, 0); r = dict(lat=int(N - 1 - a / 200), lon=int(W + o / 200), n=int(v.sum()), f=float(L["warm"][s_][v].mean()), r2=1 - float(np.var(rs["F"][v]) / np.var(L["warm"][s_][v])), sd=float(np.std(rs["F"][v])), t1=t1[0], t2=t2[0], t2lo=t2[1], ok=ok)
            for nm, g_, o_, w1, w2 in (("ns", gy[s_], gx[s_], "wind_N", "wind_S"), ("ew", -gx[s_], gy[s_], "wind_W", "wind_E")):      # slope 1 faces north / west
                d = L[w1][s_] - L[w2][s_]; b = np.floor(zz / 100); g1, g2 = (m & np.isfinite(d) & (abs(g_) > abs(o_)) & c for c in (g_ < -.03, g_ > .03)); num = den = 0
                for k in np.unique(b[g1 | g2]):
                    x, y = d[g1 & (b == k)], d[g2 & (b == k)]
                    if len(x) >= 8 and len(y) >= 8: w = min(len(x), len(y)); num += w * (x.mean() - y.mean()); den += w
                r[nm] = 100 * num / den if den else np.nan
            rows.append(r)
    d = pd.DataFrame(rows); ns, ew = d.ns.dropna(), d.ew.dropna(); sh = d.ok.mean(); wok = d.n[d.ok].sum() / d.n.sum(); v = hill & np.isfinite(L["warm"]); reg = pd.cut(d.lat, [0, 30, 33.5, 36, 38, 41, 50], right=False, labels=["〜30°N 南西諸島など", "30〜33.5° 九州・四国南部", "33.5〜36° 四国・近畿・中国・中部南部", "36〜38° 中部・関東北部", "38〜41° 東北", "41°〜 北海道"]) if len(d) else None
    md = ["# 日本全国の斜面の低い雲の頻度 500 m：検証", "", "手順：docs/SLOPE_JAPAN_PLAN.md", "", f"使った時刻 {nt}、陸の画素 {len(i):,}（200 m以上 {int(hill.sum()):,}、うち暖候期の値あり {100 * v.sum() / hill.sum():.0f}%）", "", f"検証した1°区画 {len(d)}、合格 {int(d.ok.sum())}（{100 * sh:.0f}%、山の面積で{100 * wok:.0f}%）→ {'合格' if sh >= .7 else '不合格'}", "", f"T1 0.5以上：{int((d.t1 >= .5).sum())}区画、T2の下限が0より上：{int((d.t2lo > 0).sum())}区画、T2 0.3以上（記述）：{int((d.t2 >= .3).sum())}区画。中央値 T1 {d.t1.median():.2f}、T2 {d.t2.median():.2f}", "", "|緯度帯|区画|合格|雲の頻度（暖候期）|標高で説明できる割合（中央値）|同じ標高での差のSD（pp、中央値）|T1|T2|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, g in d.groupby(reg, observed=True): md.append(f"|{k}|{len(g)}|{int(g.ok.sum())}|{100 * np.average(g.f, weights=g.n):.0f}%|{g.r2.median():.2f}|{100 * g.sd.median():.1f}|{g.t1.median():.2f}|{g.t2.median():.2f}|")
    md += ["", "風向きで風上側の斜面の雲が増える区画（同じ標高帯、記述）：" + "、".join(f"{a} {int((x > 0).sum())}/{len(x)}（中央値 {x.median():+.1f} pp、符号検定 p={binomtest(int((x > 0).sum()), len(x)).pvalue:.1g}）" for a, x in (("南北", ns), ("東西", ew)))]
    md += ["", "|層|200 m以上の平均|値のある割合|", "|---|---:|---:|"] + [f"|{k}|{100 * np.nanmean(L[k][hill]):.1f}%|{100 * np.isfinite(L[k][hill]).mean():.0f}%|" for k in ("annual", "MAM", "JJA", "SON", "DJF", "warm", "warm_0800", "warm_1030", "warm_1200", "warm_1500", "wind_N", "wind_E", "wind_S", "wind_W", "warm_high")]
    md += ["", f"暖候期に雪が10%以上の画素（200 m以上）：{100 * (L['snow_warm'][v] > .1).mean():.1f}%。雪の影響がある月が1つ以上：{100 * (L['snow_months'][v] > 0).mean():.0f}%", "", "合格しなかった区画：" + ("、".join(f"{r.lat}°N {r.lon}°E（T1 {r.t1:.2f}、T2 {r.t2:.2f}、下限 {r.t2lo:.2f}）" for r in d[~d.ok].itertuples()) or "なし")]
    Path("res").mkdir(exist_ok=True); Path("rel").mkdir(exist_ok=True); d.round(3).to_csv("res/cells.csv", index=False)
    tr = from_origin(W, N, D, D); FR = ["warm", "annual", "MAM", "JJA", "SON", "DJF", "warm_0800", "warm_1030", "warm_1200", "warm_1500", "wind_N", "wind_E", "wind_S", "wind_W", "warm_high"]
    def cog(name, bands, dt, nod, desc, scale=None):
        with rio.open("t.tif", "w", driver="GTiff", width=NC, height=NR, count=len(bands), dtype=dt, crs="EPSG:4326", transform=tr, nodata=nod, compress="deflate") as f:
            for k, (b, t) in enumerate(zip(bands, desc)): f.write(b().astype(dt), k + 1); f.set_band_description(k + 1, t)
            if scale: f.scales = [scale] * len(bands)
        rio.shutil.copy("t.tif", f"rel/{name}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest")
    import rasterio.shutil  # noqa: F401
    cog("kiri_slope_cloud_v0_japan_500m", [lambda k=k: np.where(np.isfinite(L[k]), np.round(np.nan_to_num(L[k]) * 1e4), 65535) for k in FR], "uint16", 65535, FR, 1e-4); cog("kiri_slope_cloud_v0_equal_elevation_difference", [lambda: np.where(np.isfinite(dwarm), np.round(np.nan_to_num(dwarm) * 1e4), -32768)], "int16", -32768, ["warm_minus_local_mean_at_same_elevation"], 1e-4)
    cog("kiri_slope_cloud_v0_quality", [lambda: flag, lambda: np.nan_to_num(L["snow_months"]), lambda: np.minimum(np.nan_to_num(L["n_warm"]) // 10, 255), lambda: np.round(np.clip(z, 0, 5000) / 20)], "uint8", None, ["cell_check_1ok_2untested_3failed_0below200m", "months_with_snow_or_no_data", "n_warm_div10", "elevation_div20"])
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f); plt.rcParams["font.family"] = "Noto Sans CJK JP"
    zm = np.where(z > 0, z, np.nan); land = np.isfinite(zm)
    f, ax = plt.subplots(1, 2, figsize=(17, 9), dpi=120); w = 100 * np.where(hill, L["warm"], np.nan)
    for x, (g, cm, t, kw) in zip(ax, ((100 * L["warm"], "viridis", "昼に低い雲がかかる割合（5〜10月、%）", dict(zip(("vmin", "vmax"), np.nanpercentile(w, [2, 98])))), (100 * dwarm, "RdBu", "同じ標高のまわりとの差（ポイント）", dict(vmin=-8, vmax=8)))):
        x.imshow(np.where(land, .8, np.nan), extent=(W, W + NC * D, N - NR * D, N), cmap="gray", vmin=0, vmax=1, interpolation="nearest"); im = x.imshow(g, extent=(W, W + NC * D, N - NR * D, N), cmap=cm, interpolation="nearest", **kw); x.set_xlim(128.5, 146); x.set_ylim(30, 45.7); x.set_aspect(1.25); x.set_title(t); f.colorbar(im, ax=x, shrink=.7)
    f.tight_layout(); f.savefig("res/japan.png"); plt.close(f)
    Zs = {"大雪山": (142.4, 143.3, 43.2, 43.9), "北アルプス": (137.3, 138.0, 36.0, 36.8), "日光・尾瀬": (139.1, 139.8, 36.55, 37.1), "紀伊山地": (135.6, 136.3, 33.8, 34.4), "四国山地": (133.0, 134.2, 33.5, 34.0), "屋久島": (130.35, 130.72, 30.2, 30.48)}; f, ax = plt.subplots(3, 6, figsize=(24, 12), dpi=110)
    for k, (t, (w0, e0, s0, n0)) in enumerate(Zs.items()):
        a, b, c, e = int(round((N - n0) / D)), int(round((N - s0) / D)), int(round((w0 - W) / D)), int(round((e0 - W) / D)); s_ = (slice(a, b), slice(c, e)); wd = L["wind_W"][s_] + L["wind_N"][s_] - L["wind_E"][s_] - L["wind_S"][s_]
        for r_, (g, cm, l, kw) in enumerate(((100 * L["warm"][s_], "viridis", "低い雲（5〜10月、%）", {}), (100 * dwarm[s_], "RdBu", "同じ標高との差（ポイント）", dict(vmin=-8, vmax=8)), (100 * (L["warm_1500"] - L["warm_0800"])[s_], "PuOr", "15時−8時（ポイント）", dict(vmin=-25, vmax=25)))):
            x = ax[r_, k]; im = x.pcolormesh(lonc(np.arange(c, e)), latc(np.arange(a, b)), g, cmap=cm, shading="nearest", **kw); x.contour(lonc(np.arange(c, e)), latc(np.arange(a, b)), z[s_], levels=[500, 1000, 1500, 2000, 2500], colors="k", linewidths=.4); x.set_aspect(1 / np.cos(np.radians(s0))); x.set_title(f"{t}：{l}", fontsize=10); x.tick_params(labelsize=7); f.colorbar(im, ax=x, shrink=.7)
            if r_ == 0: im.set_clim(*np.nanpercentile(g, [2, 98]))
        del wd
    f.tight_layout(); f.savefig("res/zoom.png"); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print(json.dumps({p.name: p.stat().st_size for p in Path("rel").iterdir()}))


if __name__ == "__main__":
    c = sys.argv[1]; {"prep": prep, "probe": probe, "merge": merge}[c]() if c in ("prep", "probe", "merge") else extract(sys.argv[2]) if c == "extract" else dict(s2=s2, stats=stats)[c](int(sys.argv[2]), int(sys.argv[3]))
