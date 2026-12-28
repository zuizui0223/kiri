"""Winter (November-April) low cloud in the mountains from Landsat 8/9 and Sentinel-2 at 100 m, and the winter maps against them (docs/WINTERFINE_PLAN.md). area KEY | hours | score. Aggregates only."""
import glob, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, landsat57 as l57
NEW = {"sefuri": ("背振", 130.2, 33.35, 130.55, 33.55), "unzen": ("雲仙・多良", 130.05, 32.7, 130.35, 33.05), "osuzu": ("尾鈴", 131.25, 32.1, 131.55, 32.35), "osumi": ("大隅", 130.75, 31.1, 131.05, 31.6), "shibi": ("紫尾・出水", 130.25, 31.85, 130.55, 32.1), "ichifusa": ("市房・米良", 130.9, 32.05, 131.2, 32.35), "kunisaki": ("国東・由布", 131.35, 33.2, 131.7, 33.65), "amakusa": ("天草", 130.0, 32.2, 130.25, 32.5), "amagi": ("天城", 138.85, 34.75, 139.1, 34.95)}
OLD = {"yakushima": ("屋久島", 130.36, 30.21, 130.7, 30.47), "kyushu": ("九州山地", 131.0, 32.35, 131.4, 32.7), "sobo": ("大崩・祖母", 131.3, 32.7, 131.6, 32.95), "kirishima": ("霧島", 130.75, 31.8, 131.0, 32.05), "hikosan": ("英彦山", 130.8, 33.35, 131.1, 33.6), "kuju": ("九重・阿蘇", 131.0, 32.95, 131.3, 33.2), "amami": ("奄美大島", 129.25, 28.2, 129.55, 28.45), "odai": ("大台ヶ原", 135.9, 34.0, 136.25, 34.35), "koya": ("高野・護摩壇", 135.5, 33.95, 135.85, 34.25), "karst": ("四国カルスト", 132.75, 33.2, 133.1, 33.5), "ishizuchi": ("石鎚", 133.0, 33.62, 133.4, 33.92), "tsurugi": ("剣山", 133.9, 33.7, 134.25, 34.0), "tanzawa": ("丹沢", 139.0, 35.35, 139.35, 35.6), "abukuma": ("阿武隈", 140.6, 37.2, 140.95, 37.5)}
AR = {**OLD, **NEW}; KY = ("yakushima", "kyushu", "sobo", "kirishima", "hikosan", "kuju", "amami", "sefuri", "unzen", "osuzu", "osumi", "shibi", "ichifusa", "kunisaki", "amakusa"); HOLD = ("sefuri", "unzen", "osuzu", "osumi", "koya", "karst"); MS = (11, 12, 1, 2, 3, 4)
wrap = lambda m: (m - 1, m % 12 + 1)  # noqa: E731


def scenes(bb, src):
    """Scenes between October and May: {day: {id: ([(href, scale, offset) red, swir16], qa)}}"""
    R = {}
    for y in range(2017 if src == "s2" else 2013, 2027):
        dt = f"{y}-10-01T00:00:00Z/{y + 1}-05-31T23:59:59Z"
        F = f.stac("https://earth-search.aws.element84.com/v1/search", dict(collections=["sentinel-2-c1-l2a"], bbox=bb, datetime=dt, limit=200)) if src == "s2" else f.stac(l57.PC, dict(collections=["landsat-c2-l2"], bbox=bb, datetime=dt, limit=200, query={"platform": {"in": ["landsat-8", "landsat-9"]}}))
        for x in F:
            a, q = x["assets"], []
            if "red" not in a or "swir16" not in a or (src == "ls" and "qa_pixel" not in a): continue
            for b in ("red", "swir16"): rb = (a[b].get("raster:bands") or [{}])[0]; q.append((a[b]["href"], rb.get("scale", 1e-4 if src == "s2" else 2.75e-5), rb.get("offset", 0 if src == "s2" else -.2)))
            R.setdefault(x["properties"]["datetime"][:10], {})[x["id"]] = q + ([a["qa_pixel"]["href"]] if src == "ls" else [])
    return R


def freq(A, T, sel, need=4):
    """Frequency with equal weight for each month, the largest clear-sky reflectance, days, and share of days with snow."""
    K, N, C, S = [], [], [], []
    for m in MS:
        w = sel & np.isin(T.month, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = sel & (T.month == m); b = A[w].copy(); b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); clr = np.take_along_axis(b, np.floor(.12 * np.maximum(n - 1, 0)).astype(int)[None], 0)[0].astype(np.int16); ok = (n >= 15) & (clr < 51); x = A[u]; v = (x < 255) & ok
        K.append((v & (x != 253) & (x > clr + 16) & (x > 30)).sum(0)); N.append(v.sum(0)); C.append(np.where(ok, clr / 200, np.nan)); S.append((v & (x == 253)).sum(0))
    K, N, S = (np.array(v, float) for v in (K, N, S)); g = (N >= need).all(0); return np.where(g, (K / np.maximum(N, 1)).mean(0), np.nan).astype(np.float32), np.nanmax(np.array(C), 0).astype(np.float32), N.sum(0).astype(np.float32), (S.sum(0) / np.maximum(N.sum(0), 1)).astype(np.float32)


def qfreq(Q, T, sel, need=4):
    K, N = [], []
    for m in MS: x = Q[sel & (T.month == m)]; K.append((x == 1).sum(0)); N.append((x < 2).sum(0))
    K, N = np.array(K, float), np.array(N, float); return np.where((N >= need).all(0), (K / np.maximum(N, 1)).mean(0), np.nan).astype(np.float32), N.sum(0).astype(np.float32)


def area(key):
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE", GDAL_CACHEMAX="1024"); f.RG.update(AR); t0 = time.time(); H, W, tr = f.grid(key); bb = list(AR[key][1:]); z10, m = f.gsi(key); O = {"t_" + k: v for k, v in f.terrain(z10, m, AR[key][2]).items()}; O["tree"] = f.trees(key)
    A, Q, T = l57.stack((H, W), tr, scenes(bb, "ls"), True, f"{key} landsat"); win = np.asarray(T.year + (T.month >= 8)); al, odd = np.ones(len(T), bool), win % 2 == 1
    for t, w in (("", al), ("_a", odd), ("_b", ~odd)): x = freq(A, T, w, 4 if not t else 3); O["ls" + t] = x[0]; O["lq" + t], n = qfreq(Q, T, w, 4 if not t else 3); O.update({} if t else dict(ls_clr=x[1], ls_n=x[2], ls_snow=x[3], lq_n=n))
    print("OUT", key, "landsat days in Nov-Apr %.0f" % np.nanmedian(O["ls_n"]), "freq rule %.3f mask %.3f" % (np.nanmean(O["ls"]), np.nanmean(O["lq"])), "clear red %.3f" % np.nanmedian(O["ls_clr"]), "snow days %.3f" % O["ls_snow"].mean(), "finite %.2f" % np.isfinite(O["ls"]).mean(), "%.0f s" % (time.time() - t0), flush=True); del A, Q
    A, _, T = l57.stack((H, W), tr, {d: {i: q + [None] for i, q in x.items()} for d, x in scenes(bb, "s2").items()}, True, f"{key} sentinel-2", qa=False) if False else s2(key, bb, H, W, tr); win = np.asarray(T.year + (T.month >= 8)); al, odd = np.ones(len(T), bool), win % 2 == 1
    for t, w in (("", al), ("_a", odd), ("_b", ~odd)): x = freq(A, T, w, 4 if not t else 3); O["s2" + t] = x[0]; O.update({} if t else dict(s2_clr=x[1], s2_n=x[2], s2_snow=x[3]))
    print("OUT", key, "sentinel-2 days %.0f" % np.nanmedian(O["s2_n"]), "freq %.3f" % np.nanmean(O["s2"]), "clear red %.3f" % np.nanmedian(O["s2_clr"]), "%.0f s" % (time.time() - t0)); Path("w").mkdir(exist_ok=True); np.savez_compressed(f"w/w_{key}.npz", **O)


def s2(key, bb, H, W, tr):
    """Codes of the red band of Sentinel-2 by day (255 none, 253 snow)."""
    from concurrent.futures import ThreadPoolExecutor
    R = scenes(bb, "s2"); A, T, bad = [], [], []
    def day(d):
        o = np.full((2, H, W), np.nan, np.float32)
        try:
            for q in R[d].values(): b = np.stack([f.read(x, "s2", (H, W), tr) for x in q[:2]]); m = np.isfinite(b).all(0) & ~np.isfinite(o[0]); o[:, m] = b[:, m]
            return d, o
        except Exception as e: return d, str(e)  # noqa: BLE001
    with ThreadPoolExecutor(8) as ex:
        for d, o in ex.map(day, sorted(R)):
            if isinstance(o, str): bad.append((d, o)); continue
            if np.isfinite(o[0]).mean() < .2: continue
            r, s = o; nd = (r - s) / np.maximum(r + s, 1e-3); snow = (r > .15) & ((nd > .4) | ((nd > .2) & (r < .45))); A.append(np.where(~np.isfinite(r), 255, np.where(snow, 253, np.clip(np.maximum(r, 0) * 200, 0, 250))).astype(np.uint8)); T.append(d)
    print("OUT", key, "s2 days", len(R), "kept", len(T), "failed", len(bad), bad[:2], flush=True); return np.array(A), None, pd.to_datetime(T)


def hours():
    """Looks of the daily V1.3.1 classes in November-April by time of day (10:30, 12:00, 15:00) and by winter: low and usable."""
    import slope_japan as sj
    mo = [m for m in sorted(re.search(r"m_(\d{4}-\d\d)", x)[1] for x in glob.glob("y/**/m_*.npz", recursive=True)) if int(m[5:]) in MS]; Path("hr").mkdir(exist_ok=True); print("OUT months", len(mo), flush=True)
    for k in range(sj.NCH):
        C = E = None
        for m in mo:
            t = pd.to_datetime(np.load(glob.glob(f"y/**/m_{m}.npz", recursive=True)[0])["t"], format="ISO8601"); y = np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"]; hod = np.asarray(t.hour); i = MS.index(int(m[5:])); early = int(m[:4]) + (int(m[5:]) >= 11) <= 2023
            if C is None: C, E = np.zeros((3, 6, 2, y.shape[1]), np.uint16), np.zeros((2, 6, 2, y.shape[1]), np.uint16)
            for j, h in enumerate((1, 3, 6)): x = y[hod == h]; v = np.stack([(x == 1).sum(0), (x < 255).sum(0)]).astype(np.uint16); C[j, i] += v; E[int(not early), i] += v
        np.savez_compressed(f"hr/hr_{k}.npz", c=C, e=E); n = C[:, :, 1].astype(float); print("OUT chunk", k, "looks per month (median)", np.median(n, 2).astype(int).tolist(), "low % by time", np.round(100 * C[:, :, 0].sum((1, 2)) / n.sum((1, 2)), 1).tolist(), flush=True)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
