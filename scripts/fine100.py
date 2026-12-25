"""100 m low-cloud structure in mountains from Sentinel-2, Landsat and the GSI 10 m DEM (docs/FINE100_PLAN.md). extract REGION | score | extra REGION | variants"""
import sys, glob, time, io, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
warnings.filterwarnings("ignore")
RG = {"yakushima": ("屋久島", 130.36, 30.21, 130.70, 30.47), "kyushu": ("九州山地", 131.0, 32.35, 131.4, 32.70), "ishizuchi": ("石鎚", 133.0, 33.62, 133.4, 33.92), "tsurugi": ("剣山", 133.9, 33.7, 134.25, 34.0), "odai": ("大台ヶ原", 135.9, 34.0, 136.25, 34.35),
      "hakusan": ("白山", 136.6, 36.0, 136.95, 36.3), "kitaalps": ("北アルプス", 137.5, 36.2, 137.85, 36.65), "minamialps": ("南アルプス", 138.05, 35.45, 138.4, 35.85), "nikko": ("日光", 139.3, 36.6, 139.7, 36.95), "iide": ("飯豊・朝日", 139.65, 37.8, 140.0, 38.3),
      "hayachine": ("早池峰", 141.3, 39.4, 141.65, 39.7), "hidaka": ("日高", 142.5, 42.55, 142.9, 42.95), "daisetsu": ("大雪山", 142.65, 43.4, 143.05, 43.8)}
D = .001


def http(m, u, **k):
    for i in range(6):
        try:
            r = requests.request(m, u, timeout=(15, 120), **k)
            if r.status_code == 404: return None
            r.raise_for_status(); return r
        except Exception as e: err = e; time.sleep(3 * (i + 1))  # noqa: BLE001
    print("OUT HTTP", u[:90], str(err)[:100]); return None


def grid(key):
    from rasterio.transform import from_origin
    _, w, s, e, n = RG[key]; return int(round((n - s) / D)), int(round((e - w) / D)), from_origin(w, n, D, D)


def stac(url, body):
    out = []
    while url:
        r = http("POST", url, json=body)
        if r is None: break
        j = r.json(); out += j["features"]; nx = [q for q in j.get("links", []) if q["rel"] == "next"]
        if not nx or not j["features"]: break
        url = nx[0]["href"]; body = {**body, **nx[0]["body"]} if nx[0].get("body") else body
    return out


def scenes(key, src):
    _, w, s, e, n = RG[key]; bb = [w, s, e, n]; F = []
    for y in range(2018 if src == "s2" else 2013, 2027):
        dt = f"{y}-04-01T00:00:00Z/{y}-11-30T23:59:59Z"
        if src == "s2": F += stac("https://earth-search.aws.element84.com/v1/search", dict(collections=["sentinel-2-c1-l2a"], bbox=bb, datetime=dt, limit=200))
        else: F += stac("https://planetarycomputer.microsoft.com/api/stac/v1/search", dict(collections=["landsat-c2-l2"], bbox=bb, datetime=dt, limit=200, query={"platform": {"in": ["landsat-8", "landsat-9"]}}))
    R = {}
    for f in F:
        a, p = f["assets"], f["properties"]
        if "red" not in a or "swir16" not in a: continue
        q = []
        for b in ("red", "swir16"): rb = (a[b].get("raster:bands") or [{}])[0]; q.append((a[b]["href"], rb.get("scale", 1e-4 if src == "s2" else 2.75e-5), rb.get("offset", 0 if src == "s2" else -.2)))
        R.setdefault(p["datetime"][:10], {})[f["id"]] = q
    return R


class Token:
    t, v = 0, ""
    @classmethod
    def get(c):
        if time.time() - c.t > 1500: r = http("GET", "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"); c.v, c.t = r.json()["token"], time.time()
        return c.v


def read(q, src, shp, tr):
    import rasterio as rio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    h, sc, of = q
    for k in range(3):
        try:
            with rio.open(h + ("?" + Token.get() if src == "ls" else "")) as s, WarpedVRT(s, crs="EPSG:4326", transform=tr, width=shp[1], height=shp[0], resampling=Resampling.average, src_nodata=0, nodata=0) as v: a = v.read(1).astype(np.float32)
            return np.where(a > 0, a * sc + of, np.nan)
        except Exception as e: err = e; time.sleep(4 * (k + 1))  # noqa: BLE001
    raise IOError(str(err)[:120])


def stack(key, src):
    H, W, tr = grid(key); R = scenes(key, src); days = sorted(R); A, T, bad = [], [], []
    if src == "ls": Token.get()
    def day(d):
        o = np.full((2, H, W), np.nan, np.float32)
        for q in R[d].values():
            b = np.stack([read(x, src, (H, W), tr) for x in q]); m = np.isfinite(b).all(0) & ~np.isfinite(o[0]); o[:, m] = b[:, m]
        return o
    def safe(d):
        try: return d, day(d)
        except Exception as e: return d, str(e)  # noqa: BLE001
    with ThreadPoolExecutor(8) as ex:
        for d, o in ex.map(safe, days):
            if isinstance(o, str): bad.append((d, o)); continue
            if np.isfinite(o[0]).mean() < .2: continue
            r, s = o; nd = (r - s) / np.maximum(r + s, 1e-3); snow = (r > .15) & ((nd > .4) | ((nd > .2) & (r < .45))); A.append(np.where(~np.isfinite(r), 255, np.where(snow, 253, np.clip(np.maximum(r, 0) * 200, 0, 250))).astype(np.uint8)); T.append(d)
    print("OUT", key, src, "days", len(days), "kept", len(T), "failed", len(bad), bad[:2], flush=True); return np.array(A), pd.to_datetime(T)


def freq(A, T, sel):
    """Warm-season cloud frequency (equal month weights), the clear-sky red reflectance and the number of days."""
    K, N, C = [], [], []
    for m in range(5, 11):
        w = sel & np.isin(T.month, (m - 1, m, m + 1)); u = sel & (T.month == m); b = A[w].copy(); b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); clr = np.take_along_axis(b, np.floor(.12 * np.maximum(n - 1, 0)).astype(int)[None], 0)[0].astype(np.int16); ok = (n >= 15) & (clr < 51); x = A[u]; v = (x < 255) & ok
        K.append((v & (x != 253) & (x > clr + 16) & (x > 30)).sum(0)); N.append(v.sum(0)); C.append(np.where(ok, clr / 200, np.nan))
    K, N = np.array(K, float), np.array(N, float); g = (N >= 4).all(0); return np.where(g, (K / np.maximum(N, 1)).mean(0), np.nan).astype(np.float32), np.nanmax(np.array(C), 0).astype(np.float32), N.sum(0).astype(np.float32)


def gsi(key, pad=.05):
    """GSI 10 m DEM tiles (dem_png, zoom 14) on a 0.0001-degree grid with a margin."""
    from PIL import Image
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    _, w, s, e, n = RG[key]; w, s, e, n = w - pad, s - pad, e + pad, n + pad; z = 14; N = 2 ** z; X = lambda o: (o + 180) / 360 * N; Y = lambda a: (1 - np.arcsinh(np.tan(np.radians(a))) / np.pi) / 2 * N  # noqa: E731
    x0, x1, y0, y1 = int(X(w)), int(X(e)), int(Y(n)), int(Y(s)); M = np.full(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.nan, np.float32)
    def tile(q):
        x, y = q; r = http("GET", f"https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png")
        if r is None: return q, None
        a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(np.int64); v = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]; return q, np.where(v == 2 ** 23, np.nan, np.where(v > 2 ** 23, v - 2 ** 24, v) * .01)
    miss = 0
    with ThreadPoolExecutor(4) as ex:
        for (x, y), a in ex.map(tile, [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]):
            if a is None: miss += 1
            else: M[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = a
    L = 20037508.342789244; r = 2 * L / N / 256; h, wd = int(round((n - s) / 1e-4)), int(round((e - w) / 1e-4)); o = np.full((h, wd), np.nan, np.float32); reproject(M, o, src_transform=from_origin(-L + x0 * 256 * r, L - y0 * 256 * r, r, r), src_crs="EPSG:3857", src_nodata=np.nan, dst_transform=from_origin(w, n, 1e-4, 1e-4), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
    print("OUT", key, "GSI tiles missing", miss, "of", (x1 - x0 + 1) * (y1 - y0 + 1), "finite %.3f max %.0f m" % (np.isfinite(o).mean(), np.nanmax(o)), flush=True); assert np.isfinite(o).mean() > .15; return np.nan_to_num(o, nan=0.), int(round(pad / D))


def terrain(z10, m, lat):
    from scipy.ndimage import uniform_filter as uf, minimum_filter as mn, maximum_filter as mx
    c = np.cos(np.radians(lat)); gy, gx = np.gradient(z10); gy, gx = -gy / 11.13, gx / (11.13 * c); ag = lambda a: a.reshape(a.shape[0] // 10, 10, a.shape[1] // 10, 10).mean((1, 3)); z = ag(z10); sz = lambda k: (int(round(k / 111.3)) | 1, int(round(k / 111.3 / c)) | 1)  # noqa: E731
    F = dict(z=z, slope=ag(np.hypot(gx, gy)), north=-ag(gy), east=-ag(gx), rough=np.sqrt(np.maximum(ag(z10 ** 2) - z ** 2, 0)))
    for k in (300, 500, 1000, 2500, 5000): F[f"tpi{k}"] = z - uf(z, sz(k))
    for k in (1000, 2500): F[f"rise{k}"] = z - mn(z, sz(k)); F[f"drop{k}"] = mx(z, sz(k)) - z
    s = uf(z, sz(1000)); a, b = np.gradient(s); F["north1k"], F["east1k"] = a / 111.3, -b / (111.3 * c); s = uf(z, sz(3000)); a, b = np.gradient(s); F["north3k"], F["east3k"] = a / 111.3, -b / (111.3 * c)
    return {k: v[m:-m, m:-m].astype(np.float32) for k, v in F.items()}


def trees(key):
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, W, tr = grid(key); _, w, s, e, n = RG[key]; o = np.zeros((H, W), np.float32)
    for a in range(int(s // 3) * 3, int(np.ceil(n)), 3):
        for b in range(int(w // 3) * 3, int(np.ceil(e)), 3):
            if a + 3 <= s or b + 3 <= w or a >= n or b >= e: continue
            with rio.open(f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{a:02d}E{b:03d}_Map.tif") as f:
                wi = f.window(max(w, b), max(s, a), min(e, b + 3), min(n, a + 3)).round_offsets().round_lengths(); q = (f.read(1, window=wi) == 10).astype(np.float32); t = np.zeros((H, W), np.float32); reproject(q, t, src_transform=f.window_transform(wi), src_crs=f.crs, dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average); o = np.maximum(o, t)
    return o


def extract(key):
    import os
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE", GDAL_CACHEMAX="1024")
    H, W, _ = grid(key); z10, m = gsi(key); O = {"t_" + k: v for k, v in terrain(z10, m, RG[key][2]).items()}; O["tree"] = trees(key); assert O["t_z"].shape == (H, W), (O["t_z"].shape, H, W)
    for src in ("ls", "s2"):
        A, T = stack(key, src); al = np.ones(len(T), bool); odd = np.asarray(T.year % 2 == 1); O[src], O[src + "_clr"], O[src + "_n"] = freq(A, T, al); O[src + "_a"] = freq(A, T, odd)[0]; O[src + "_b"] = freq(A, T, ~odd)[0]
        f = O[src]; print("OUT", key, src, "days in May-Oct %.0f" % np.median(O[src + "_n"]), "freq %.3f" % np.nanmean(f), "sd %.3f" % np.nanstd(f), "clear red median %.3f" % np.nanmedian(O[src + "_clr"]), "finite %.2f" % np.isfinite(f).mean(), flush=True)
    Path("f").mkdir(exist_ok=True); np.savez_compressed(f"f/f_{key}.npz", **O)


def box(a, m, k=(25, 25)):
    from scipy.ndimage import uniform_filter as uf
    w = uf(m.astype(float), k); return np.where(w > .3, uf(np.where(m, a, 0), k) / np.maximum(w, 1e-6), np.nan)


def cell(a, m):
    h, w = a.shape; q = lambda x: x.reshape(h // 5, 5, w // 5, 5).sum((1, 3)); n = q(m.astype(float)); return np.repeat(np.repeat(np.where(n >= 15, q(np.where(m, a, 0)) / np.maximum(n, 1), np.nan), 5, 0), 5, 1)


def score():
    import rasterio as rio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from rasterio.warp import reproject, Resampling
    from sklearn.ensemble import HistGradientBoostingRegressor as G
    rng = np.random.default_rng(0); hm = rio.open(glob.glob("rel/**/kiri_slope_cloud_v0_japan_500m.tif", recursive=True)[0]); bi = list(hm.descriptions).index("warm_1030") + 1; X, REG = [], {}
    for key in RG:
        fs = glob.glob(f"f/**/f_{key}.npz", recursive=True)
        if not fs: print("OUT no", key); continue
        q = np.load(fs[0]); H, W, tr = grid(key); p = np.full((H, W), np.nan, np.float32); reproject(rio.band(hm, bi), p, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.bilinear); p = p * 1e-4; m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + q["s2"] + q["ls_a"] + q["ls_b"] + q["s2_a"] + q["s2_b"] + p) & (q["t_z"] > 100)
        d = {}
        for n, a in dict(ls=q["ls"], la=q["ls_a"], lb=q["ls_b"], s2=q["s2"], sa=q["s2_a"], sb=q["s2_b"], hm=p, z=q["t_z"]).items(): d[n] = a - box(a, m); d[n + "5"] = a - cell(a, m)
        for k in q.files:
            if k.startswith("t_"): d[k] = q[k]
        i, j = np.nonzero(m & np.isfinite(d["ls"] + d["ls5"] + d["hm"])); f = pd.DataFrame({k: v[i, j] for k, v in d.items()}); f["key"] = key; f["blk"] = i // 25 * 1000 + j // 25; f["i"], f["j"] = i, j; X.append(f); REG[key] = (H, W, q["ls"], q["s2"], q["t_z"], m); print("OUT", key, len(f), "share of land %.2f" % (m.sum() / (q["t_z"] > 100).sum()))
    d = pd.concat(X, ignore_index=True); TT = [c for c in d if c.startswith("t_")] + ["z", "z5"]; keys = list(d.key.unique()); new = lambda: G(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0)  # noqa: E731
    d["zz"] = d.t_z / 1000
    for b, tg in (("", "全体"), ("5", "500 m内")):
        for k in keys:
            tr, te = (d.key != k).to_numpy(), (d.key == k).to_numpy(); w = 1 / d.key[tr].map(d.key[tr].value_counts()).to_numpy(); w = w / w.mean(); d.loc[te, "P0" + b] = d["z" + b][te]; d.loc[te, "P1" + b] = d["hm" + b][te]; d.loc[te, "P3" + b] = d["s2" + b][te]
            sub = np.flatnonzero(tr); d.loc[te, "P2" + b] = new().fit(d[TT].to_numpy()[sub], d["s2" + b].to_numpy()[sub], w).predict(d[TT][te].to_numpy())
            c = TT + ["s2", "s25", "hm"]; d.loc[te, "P4" + b] = new().fit(d[c].to_numpy()[sub], d["ls" + b].to_numpy()[sub], w).predict(d[c][te].to_numpy())
    rc = lambda x, y: float(np.corrcoef(x, y)[0, 1]); P = ["P0", "P1", "P2", "P3", "P4"]; md = ["# 100 mの細かさの検証（13の山域、正解は抜いた範囲のLandsat）", "", "手順：docs/FINE100_PLAN.md", ""]; res = {}  # noqa: E731
    for b, tg in (("", "周囲2.5 kmとの差（100 m）"), ("5", "500 m画素の中の差（100 m）")):
        md += [f"## {tg}", "", "|山域|画素|標高だけ|ひまわり500 m|地形モデル|Sentinel-2|組み合わせ|Landsat信頼性|S2信頼性|組み合わせ（雑音補正）|差のSD（pp）|", "|---|" + "---:|" * 10]; Q = []
        for k in keys:
            g = d[d.key == k]; r = [rc(g[p + b], g["ls" + b]) if g[p + b].std() > 0 else np.nan for p in P]; rel, rs = (2 * a / (1 + a) for a in (max(rc(g["la" + b], g["lb" + b]), 1e-3), max(rc(g["sa" + b], g["sb" + b]), 1e-3))); Q.append(r + [rel, rs, r[4] / np.sqrt(rel), 100 * g["ls" + b].std()]); md.append(f"|{RG[k][0]}|{len(g):,}|" + "|".join(f"{v:.2f}" for v in Q[-1][:8]) + f"|{Q[-1][8]:.1f}|")
        Q = np.array(Q); res[b] = Q; md.append("|**平均**||" + "|".join(f"{v:.2f}" for v in np.nanmean(Q, 0)[:8]) + f"|{np.nanmean(Q[:, 8]):.1f}|"); bs = rng.integers(0, len(Q), (5000, len(Q))); ci = lambda v: "%+.3f（%+.3f〜%+.3f）" % (np.nanmean(v), *np.quantile(np.nanmean(v[bs], 1), [.025, .975]))  # noqa: E731
        best = np.nanmax(Q[:, :2], 1); md += ["", f"- 組み合わせ − 標高とひまわりの良いほう：{ci(Q[:, 4] - best)}", f"- 組み合わせ − 地形モデル：{ci(Q[:, 4] - Q[:, 2])}", f"- 地形モデル − 標高だけ：{ci(Q[:, 2] - Q[:, 0])}", f"- 組み合わせの相関：{ci(Q[:, 4])}、雑音補正の中央値 {np.median(Q[:, 7]):.2f}", ""]
        lo = lambda v: np.quantile(np.nanmean(v[bs], 1), .025)  # noqa: E731
        if b == "": ok1 = lo(Q[:, 4] - best) > 0
        else: ok2 = lo(Q[:, 4]) > 0 and np.median(Q[:, 7]) >= .5
    md += ["## 判定", "", f"(i) 全体の細かい差：{'満たす' if ok1 else '満たさない'}　(ii) 500 m内の差：{'満たす' if ok2 else '満たさない'} → " + ("全国の100 m版へ進む" if ok1 and ok2 else "500 m版の改善にとどめる" if ok1 else "やめる")]
    from matplotlib import font_manager as fm
    for q in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in q: fm.fontManager.addfont(q); plt.rcParams["font.family"] = "Noto Sans CJK JP"
    Path("res").mkdir(exist_ok=True); show = [k for k in ("yakushima", "ishizuchi", "kitaalps", "nikko") if k in REG]; f, ax = plt.subplots(4, len(show), figsize=(5.2 * len(show), 18), dpi=100, squeeze=False)
    for c, k in enumerate(show):
        H, W, ls, s2, z, m = REG[k]; g = d[d.key == k]; ext = (RG[k][1], RG[k][3], RG[k][2], RG[k][4])
        for r_, (n, t) in enumerate((("hm", "ひまわり500 m"), ("P4", "組み合わせ100 m（この山は学習に不使用）"), ("ls", "Landsatの観測（正解）"), ("s2", "Sentinel-2の観測"))):
            a = np.full((H, W), np.nan); v = g[n].to_numpy(); a[g.i, g.j] = v / np.nanstd(v); x = ax[r_, c]; x.imshow(a, extent=ext, cmap="RdBu", vmin=-2.5, vmax=2.5, interpolation="nearest"); x.contour(np.linspace(ext[0], ext[1], W), np.linspace(ext[3], ext[2], H), z, levels=range(400, 3200, 400), colors="k", linewidths=.3); x.set_title(f"{RG[k][0]}：{t}", fontsize=10); x.tick_params(labelsize=7); x.set_aspect(1 / np.cos(np.radians(ext[2])))
    f.tight_layout(); f.savefig("res/fine100.png"); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def glo30(key, pad=.05):
    """Copernicus GLO-30 on the same 0.0001-degree grid as gsi()."""
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    _, w, s, e, n = RG[key]; w, s, e, n = w - pad, s - pad, e + pad, n + pad; h, wd = int(round((n - s) / 1e-4)), int(round((e - w) / 1e-4)); o = np.zeros((h, wd), np.float32)
    for a in range(int(np.floor(s)), int(np.ceil(n))):
        for b in range(int(np.floor(w)), int(np.ceil(e))):
            t = f"Copernicus_DSM_COG_10_N{a:02d}_00_E{b:03d}_00_DEM"
            try: f = rio.open(f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{t}/{t}.tif")
            except rio.errors.RasterioIOError: continue
            with f: q = np.full((h, wd), np.nan, np.float32); reproject(rio.band(f, 1), q, dst_transform=from_origin(w, n, 1e-4, 1e-4), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); o = np.where(np.isfinite(q), q, o)
    return o, int(round(pad / D))


def extra(key):
    import subprocess, shutil, mgrs, rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, W, tr = grid(key); _, w, s, e, n = RG[key]; z, m = glo30(key); O = {"g_" + k: v for k, v in terrain(z, m, s).items()}; M = mgrs.MGRS(); tl = sorted({M.toMGRS(a, b, MGRSPrecision=0) for a in np.linspace(s, n, 9) for b in np.linspace(w, e, 9)}); S, C = np.zeros((H, W)), np.zeros((H, W))
    for t in tl:
        shutil.rmtree("dl", ignore_errors=True); subprocess.run(["gh", "run", "download", "50450289907", "-n", f"jp-cog-{t}", "-D", "dl"], capture_output=True); f = glob.glob("dl/*_s2cloud_20m.tif")
        if not f: print("OUT no COG", t); continue
        with rio.open(f[0]) as r:
            ds = [x or "" for x in r.descriptions]; g = []
            for b in ("cloud_JJA", "cloud_SON"): a = r.read(ds.index(b) + 1).astype(np.float32); a[a == 65535] = np.nan; q = np.full((H, W), np.nan, np.float32); reproject(a, q, src_transform=r.transform, src_crs=r.crs, src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average); g.append(q * 1e-4)
        v = (g[0] + g[1]) / 2; k = np.isfinite(v); S[k] += v[k]; C[k] += 1
    O["s2c"] = np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float32); Path("g").mkdir(exist_ok=True); np.savez_compressed(f"g/g_{key}.npz", **O); print("OUT", key, tl, "COG finite %.2f" % np.isfinite(O["s2c"]).mean(), "dem max", O["g_z"].max())


def variants():
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    from sklearn.ensemble import HistGradientBoostingRegressor as G
    rng = np.random.default_rng(0); hm = rio.open(glob.glob("rel/**/kiri_slope_cloud_v0_japan_500m.tif", recursive=True)[0]); bi = list(hm.descriptions).index("warm_1030") + 1; X = []
    for key in RG:
        q, g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]), np.load(glob.glob(f"g/**/g_{key}.npz", recursive=True)[0]); H, W, tr = grid(key); p = np.full((H, W), np.nan, np.float32); reproject(rio.band(hm, bi), p, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.bilinear); p = p * 1e-4
        m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + q["s2"] + q["ls_a"] + q["ls_b"] + p + g["s2c"]) & (q["t_z"] > 100); d = {}
        for n, a in dict(ls=q["ls"], la=q["ls_a"], lb=q["ls_b"], s2=q["s2"], sc=g["s2c"], hm=p, z=q["t_z"], gz=g["g_z"], lc=q["ls_clr"], cc=q["s2_clr"]).items():
            b = box(a, m); d[n] = a - b
            if n in ("s2", "sc", "la"): d[n + "3"], d[n + "7"] = box(a, m, (3, 3)) - b, box(a, m, (7, 7)) - b
        d["lcr"], d["ccr"] = q["ls_clr"], q["s2_clr"]
        for k in q.files: d.update({k: q[k]} if k.startswith("t_") else {})
        for k in g.files: d.update({k: g[k]} if k.startswith("g_") else {})
        i, j = np.nonzero(m & np.isfinite(d["ls"] + d["hm"])); f = pd.DataFrame({k: v[i, j] for k, v in d.items()}); f["key"] = key; X.append(f)
    d = pd.concat(X, ignore_index=True); keys = list(RG); T10, T30 = [c for c in d if c.startswith("t_")] + ["z"], [c for c in d if c.startswith("g_")] + ["gz"]; S2, SC, LA = (["%s%s" % (a, b) for b in ("", "3", "7")] for a in ("s2", "sc", "la"))
    V = dict(V0=(T10 + S2 + ["hm"], "ls"), V1=(T30 + S2 + ["hm"], "ls"), V2=(T10 + SC + ["hm"], "ls"), V3=(T10 + S2 + ["hm"], "lb"), V4=(T10 + S2 + LA + ["hm"], "lb"), V5=(T10 + S2 + ["hm", "lc", "cc", "lcr", "ccr"], "ls"), V6=(T10, "ls")); R = {}; cap = 60_000; ix = {k: np.flatnonzero(d.key == k) for k in keys}
    for v, (c, y) in V.items():
        A, Y = d[c].to_numpy(np.float32), d[y].to_numpy(np.float32); r = []
        for k in keys: tr = np.concatenate([rng.choice(ix[o], min(cap, len(ix[o])), replace=False) for o in keys if o != k]); r.append(float(np.corrcoef(G(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0).fit(A[tr], Y[tr]).predict(A[ix[k]]), Y[ix[k]])[0, 1]))
        R[v] = np.array(r); print("OUT", v, "%.3f" % np.mean(r), flush=True)
    bs = rng.integers(0, len(keys), (5000, len(keys))); D_ = lambda a, b: "%+.3f（%+.3f〜%+.3f）" % ((R[a] - R[b]).mean(), *np.quantile((R[a] - R[b])[bs].mean(1), [.025, .975])); NM = dict(V0="10 m標高＋S2＋ひまわり", V1="30 m標高に替える", V2="S2を既存の全国版に替える", V3="V0でLandsat偶数年を予測", V4="V3＋Landsat奇数年", V5="V0＋地面の明るさ", V6="10 m標高だけ")  # noqa: E731
    md = ["# 全国100 m版の入力を選ぶ比較", "", "手順：docs/FINE100_PLAN.md（後半）。相関（抜いた範囲のLandsat、周囲2.5 kmとの差）", "", "|版|" + "|".join(RG[k][0] for k in keys) + "|平均|", "|---|" + "---:|" * (len(keys) + 1)] + [f"|{v} {NM[v]}|" + "|".join(f"{x:.2f}" for x in R[v]) + f"|{R[v].mean():.3f}|" for v in V]
    md += ["", f"- 30 m − 10 m：{D_('V1', 'V0')}", f"- 既存のS2 − 新しいS2：{D_('V2', 'V0')}", f"- Landsatの観測を足す：{D_('V4', 'V3')}", f"- 地面の明るさを足す：{D_('V5', 'V0')}", f"- 観測あり − 標高だけ：{D_('V0', 'V6')}"]; Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": dict(score=score, variants=variants)[sys.argv[1]]() if len(sys.argv) == 2 else dict(extract=extract, extra=extra)[sys.argv[1]](sys.argv[2])
