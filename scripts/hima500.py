"""Himawari B03 500 m low-cloud frequency over Kyushu mountains (docs/HIMA500_PLAN.md). extract MONTH [LIMIT] | stats"""
import sys, glob, re, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sat_contact as sc, stewartia_species as ss
W, E, S, N, D = 130.0, 131.5, 30.1, 33.3, .005
LON, LAT = np.meshgrid(np.arange(W + D / 2, E, D), np.arange(N - D / 2, S, -D))
REG = {"屋久島": (130.35, 130.72, 30.2, 30.48), "霧島": (130.7, 131.0, 31.8, 32.05), "雲仙": (130.1, 130.4, 32.65, 32.85), "阿蘇・くじゅう": (130.9, 131.35, 32.75, 33.15), "九州山地": (130.7, 131.35, 32.1, 32.7)}
HM = [(23, 0), (1, 30), (3, 0), (6, 0)]                                    # UTC


def dem():
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    z, n = np.zeros(LON.shape, np.float32), from_origin(W, N, D, D)
    for la in range(30, 34):
        for lo in range(130, 132):
            try: f = rio.open(ss.glo90(lo, la))
            except rio.errors.RasterioIOError: continue
            with f:
                t = np.full(LON.shape, np.nan, np.float32); reproject(rio.band(f, 1), t, dst_transform=n, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
            z = np.where(np.isfinite(t) & (t != 0), t, z)
    return z


def nav(z):
    """0-based fractional 2 km row / col of a point at height z (m) above the ellipsoid."""
    a, o = np.radians(LAT), np.radians(LON - 140.7); q = (6356.7523 / 6378.137) ** 2; c = np.arctan(q * np.tan(a)); rl = 6356.7523 / np.sqrt(1 - (1 - q) * np.cos(c) ** 2) + z / 1000
    r1, r2, r3 = 42164 - rl * np.cos(c) * np.cos(o), -rl * np.cos(c) * np.sin(o), rl * np.sin(c); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2); k = 20466275 / 2 ** 16
    return 2749.5 + np.degrees(np.arcsin(-r3 / rn)) * k, 2749.5 + np.degrees(np.arctan(-r2 / r1)) * k


def one(t, R, C, tmp):
    import fsspec, h5py
    from satpy import Scene
    from scipy.ndimage import map_coordinates
    ks = [k for k in sc.s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/") if re.search(r"_B03_FLDK_R05_S0(2|3)10\.DAT", k)]
    if len(ks) != 2: raise IOError(f"B03 files {len(ks)}")
    def dl(k): p = tmp / Path(k).name; p.write_bytes(sc.get(f"{sc.H9}/{k}").content); return str(p)
    with ThreadPoolExecutor(2) as ex: fs = list(ex.map(dl, ks))
    s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B03"])
    r, c = (R + .5) * 4 - .5, (C + .5) * 4 - .5; r0, r1, c0, c1 = int(r.min()) - 4, int(r.max()) + 5, int(c.min()) - 4, int(c.max()) + 5
    shp = s["B03"].shape; o0 = 0 if shp[0] == 22000 else 2200; a = np.asarray(s["B03"][r0 - o0:r1 - o0, c0:c1].values, np.float32)   # satpy pads to the full disk
    if not np.isfinite(a).any(): raise IOError("empty B03 window")
    for p in fs: Path(p).unlink()
    v = map_coordinates(np.nan_to_num(a, nan=-999), [r - r0, c - c0], order=1); g = 2 * np.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour + t.minute / 60 - 12) / 24)
    de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g); eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    ha = np.radians((t.hour * 60 + t.minute + eq + 4 * LON) / 4 - 180); mu = np.sin(np.radians(LAT)) * np.sin(de) + np.cos(np.radians(LAT)) * np.cos(de) * np.cos(ha)
    ref = np.where((v >= 0) & (mu > .15), v / np.maximum(mu, .15) * 2, np.nan)                       # 0.5 % steps
    k = [x for x in sc.s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/") if "AHI-CHGT_" in x]
    if not k: raise IOError("no CHGT")
    with fsspec.filesystem("http", block_size=2 ** 20).open(f"{sc.H9}/{k[0]}") as fh, h5py.File(fh) as f:
        i, j = np.round(R).astype(int), np.round(C).astype(int); h = np.asarray(f["CldTopHght"][i.min():i.max() + 1, j.min():j.max() + 1], np.float32)[i - i.min(), j - j.min()]
    return np.where(np.isfinite(ref), np.clip(ref, 0, 254), 255).astype(np.uint8), (np.where(h >= 0, h, 0) > 4000), shp


def coast(A, z):
    """Stop unless the dark composite matches the coastline within 1 pixel (500 m)."""
    q = np.nanpercentile(np.where(A == 255, np.nan, A.astype(np.float32)), 8, axis=0) / 200; l = (z > 0).astype(float); n = 8; c = np.full((2 * n + 1,) * 2, np.nan); f = np.clip(np.nan_to_num(q, nan=.3), 0, .2)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1): c[i + n, j + n] = np.corrcoef(np.roll(l, (i, j), (0, 1))[n:-n, n:-n].ravel(), f[n:-n, n:-n].ravel())[0, 1]
    b = np.unravel_index(np.nanargmax(c), c.shape); d = (int(b[0]) - n, int(b[1]) - n); print("OUT coast: land %.3f sea %.3f, r %.2f at no shift, best %.2f at shift %s (rows down, cols right)" % (np.median(q[z > 20]), np.median(q[z == 0]), c[n, n], np.nanmax(c), d), flush=True)
    if max(map(abs, d)) > 1 or c[n, n] < .4: raise SystemExit("geolocation check failed")


def extract(month, limit=None):
    z = dem(); R, C = nav(z); p = pd.Period(month, "M"); d0 = datetime(2023, 8, 1, tzinfo=timezone.utc); tmp = Path("tmp"); tmp.mkdir(exist_ok=True); A, H, TT = [], [], []
    T = [datetime(p.year, p.month, d, h, m, tzinfo=timezone.utc) for d in range(1, p.days_in_month + 1) for h, m in HM]; T = [t for t in T if (t - d0).days % 2 == 0]
    if limit: print("OUT dem max", z.max(), "rows", R.min(), R.max(), "parallax max px(500 m)", float(np.abs(nav(0 * z)[0] - R).max() * 4))
    for t in T[:limit]:
        t0 = time.time()
        try: a, h, shp = one(t, R, C, tmp)
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        A.append(a); H.append(np.packbits(h)); TT.append(t.isoformat()); print("TIME", t, shp, f"{time.time() - t0:.0f}s median refl {np.median(a[a < 255]) / 200 if (a < 255).any() else np.nan:.2f}", flush=True)
    if limit:                                      # geolocation: sea is darker than land in the darkest composite
        coast(np.array(A), z); return
    Path("h").mkdir(exist_ok=True); np.savez_compressed(f"h/h_{month}.npz", a=np.array(A), h=np.array(H), t=np.array(TT), z=z); print("OUT", month, len(A), "of", len(T))


def freq(a, hi, hod, mon, sel):
    """Low-cloud frequency over the selected times, with a clear-sky reference made from those times only."""
    n = np.zeros(a.shape[1:], np.float32); k = np.zeros_like(n)
    for h in np.unique(hod):
        for m in range(1, 13):
            w = sel & (hod == h) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = np.flatnonzero(sel & (hod == h) & (mon == m))
            if w.sum() < 25 or not len(u): continue
            b = a[w].astype(np.float32); b[b == 255] = np.nan; clr = np.nanpercentile(b, 12, axis=0) / 200
            for i in u: x = a[i] / 200.; ok = a[i] < 255; n += ok; k += ok & (x > clr + .08) & (x > .15) & ~hi[i]
    return np.where(n > 20, k / np.maximum(n, 1), np.nan)


def resid(f, z, m):
    """Difference from the mean at the same elevation inside the region mask, and the part finer than ~2.5 km."""
    from scipy.ndimage import uniform_filter
    v = m & np.isfinite(f); b = np.floor(z / 100).astype(int); ks = [k for k in np.unique(b[v]) if (v & (b == k)).sum() >= 15]; x = [z[v & (b == k)].mean() for k in ks]; y = [f[v & (b == k)].mean() for k in ks]
    r = np.where(v, f - np.interp(z, x, y), np.nan); w = v.astype(np.float64); s = uniform_filter(w, 5); sm = uniform_filter(np.where(v, r, 0), 5) / np.maximum(s, 1e-6); return r, np.where(v & (s > .5), r - sm, np.nan)


def corr(a, b, rng):
    k = np.isfinite(a) & np.isfinite(b); bl = (np.indices(a.shape)[0] // 10 * 1000 + np.indices(a.shape)[1] // 10)[k]; x, y = a[k], b[k]; ub, bi = np.unique(bl, return_inverse=True); ix = [np.flatnonzero(bi == i) for i in range(len(ub))]
    o = [np.corrcoef(x[j], y[j])[0, 1] for j in (np.concatenate([ix[i] for i in rng.integers(0, len(ub), len(ub))]) for _ in range(500))]; return float(np.corrcoef(x, y)[0, 1]), *np.quantile(o, [.025, .975])


def s2grid():
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    o, k = np.zeros(LON.shape), np.zeros(LON.shape)
    for f in glob.glob("s2/**/*_s2cloud_20m.tif", recursive=True):
        with rio.open(f) as s:
            a = s.read(1).astype(np.float32); a[a == 65535] = np.nan; t = np.full(LON.shape, np.nan, np.float32); reproject(a, t, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=from_origin(W, N, D, D), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
        g = np.isfinite(t); o[g] += t[g] / 1e4; k[g] += 1; print("s2", f, int(g.sum()), flush=True)
    return np.where(k > 0, o / np.maximum(k, 1), np.nan)


def stats():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); Z = [np.load(f) for f in sorted(glob.glob("h/**/h_*.npz", recursive=True))]; z = Z[0]["z"]; a = np.concatenate([q["a"] for q in Z]); sh = z.shape
    hi = np.unpackbits(np.concatenate([q["h"] for q in Z]), axis=1)[:, :z.size].reshape(-1, *sh).astype(bool); t = pd.to_datetime(np.concatenate([q["t"] for q in Z]), format="ISO8601"); coast(a[::12], z); hod, mon = np.asarray(t.hour), np.asarray(t.month)
    half = np.asarray((t - pd.Timestamp("2023-08-01", tz="UTC")).days // 10 % 2).astype(bool); al = np.ones(len(t), bool); F, FA, FB, F1 = (freq(a, hi, hod, mon, s) for s in (al, half, ~half, hod == 1)); s2 = s2grid()
    dy, dx = np.gradient(z, D * 111320, D * 111320 * np.cos(np.radians(32))); slope, asp = np.hypot(dx, dy), np.degrees(np.arctan2(-dx, dy)) % 360     # row axis points south; aspect = downslope direction, 0 = north
    md = ["# ひまわり500 m：同じ標高での低い雲の違い", "", "手順：docs/HIMA500_PLAN.md", "", f"使った時刻 {len(t)}（2組 {half.sum()}・{(~half).sum()}）", "", "|範囲|画素|雲の頻度|標高で説明できる割合|同じ標高での差のSD（pp）|T1 再現性|T2 Sentinel-2と|細かい差：SD（pp）|細かい差 T1|細かい差 T2|", "|---|---:|---:|---:|---:|---|---|---:|---|---|"]; ok = [0, 0]; q = lambda c: "%.2f（%.2f〜%.2f）" % c  # noqa: E731
    AS = ["", "|範囲|北向き|東向き|南向き|西向き|（同じ標高での差、pp）|", "|---|---:|---:|---:|---:|---|"]; M = {}
    for n, (w, e, s, no) in REG.items():
        m = (LON > w) & (LON < e) & (LAT > s) & (LAT < no) & (z >= 200); r, f = resid(F, z, m); ra, fa = resid(FA, z, m); rb, fb = resid(FB, z, m); r1, f1 = resid(F1, z, m); rs, fs = resid(s2, z, m); M[n] = r
        c = [corr(ra, rb, rng), corr(r1, rs, rng), corr(fa, fb, rng), corr(f1, fs, rng)]; ok[0] += c[0][0] >= .5 and c[1][1] > 0; ok[1] += c[2][0] >= .5 and c[3][1] > 0; v = np.isfinite(r)
        md.append(f"|{n}|{v.sum()}|{100 * F[v].mean():.0f}%|{1 - np.var(r[v]) / np.var(F[v]):.2f}|{100 * np.nanstd(r):.1f}|{q(c[0])}|{q(c[1])}|{100 * np.nanstd(f):.1f}|{q(c[2])}|{q(c[3])}|")
        AS.append(f"|{n}|" + "|".join(f"{100 * np.nanmean(r[v & (slope > .1) & (np.abs((asp - k + 180) % 360 - 180) <= 45)]):+.1f}" for k in (0, 90, 180, 270)) + "||")
    md += AS + ["", "## 判定", "", f"同じ標高での差：{ok[0]}/5範囲で基準を満たす → {'続ける' if ok[0] >= 3 else '満たさない'}。細かい差（2.5 km未満）：{ok[1]}/5 → {'続ける' if ok[1] >= 3 else '満たさない'}。", ""]
    try:
        tr = pd.read_csv(glob.glob("tr/**/truth_isd.csv.gz", recursive=True)[0], dtype={"sid": str}); tr = tr[(tr.sid == "47818099999") & tr.fog.notna()]; tr["t"] = pd.to_datetime(tr.t, utc=True).dt.floor("h"); y = tr.drop_duplicates("t").set_index("t").fog.reindex(t.round("h")).to_numpy(float)
        i, j = int((N - 32.737) / D), int((130.262 - W) / D); p = np.full(len(t), np.nan)
        for h in np.unique(hod):
            for mo in range(1, 13):
                g = (hod == h) & np.isin(mon, [(mo - 2) % 12 + 1, mo, mo % 12 + 1]) & (a[:, i, j] < 255); u = (hod == h) & (mon == mo) & (a[:, i, j] < 255)
                if g.sum() >= 25: c0 = np.percentile(a[g, i, j], 12) / 200; x = a[u, i, j] / 200; p[u] = (x > c0 + .08) & (x > .15) & ~hi[u, i, j]
        k = np.isfinite(p) & np.isfinite(y); p, y = p[k] > 0, y[k] > 0; A_, B_, C_, D_ = (p & y).sum(), (~p & y).sum(), (p & ~y).sum(), (~p & ~y).sum(); nn = len(y); pe = ((A_ + C_) * (A_ + B_) + (B_ + D_) * (C_ + D_)) / nn ** 2; md.append(f"雲仙岳の霧（{nn}時刻、霧{y.sum()}）：当たり {A_ / max(A_ + B_, 1):.2f}、空振り {C_ / max(A_ + C_, 1):.2f}、κ {((A_ + D_) / nn - pe) / (1 - pe):.2f}")
    except Exception as e: md.append(f"雲仙岳の照合は失敗：{type(e).__name__} {e}")  # noqa: BLE001
    f, ax = plt.subplots(2, 5, figsize=(20, 8), dpi=110); EN = ["Yakushima", "Kirishima", "Unzen", "Aso-Kuju", "Kyushu Mts"]
    for k, (n, (w, e, s, no)) in enumerate(REG.items()):
        for r_, (g, cm, l, kw) in enumerate(((np.where(z > 0, 100 * F, np.nan), "viridis", "daytime low-cloud frequency (%)", {}), (100 * M[n], "RdBu", "difference at equal elevation (pp)", dict(vmin=-8, vmax=8)))):
            x = ax[r_, k]; im = x.pcolormesh(LON[0], LAT[:, 0], g, cmap=cm, shading="nearest", **kw); x.contour(LON[0], LAT[:, 0], z, levels=[400, 800, 1200, 1600], colors="k", linewidths=.4); x.set_xlim(w, e); x.set_ylim(s, no); x.set_aspect(1 / np.cos(np.radians(s))); x.set_title(f"{EN[k]}: {l}", fontsize=8)
            if r_ == 0: b = (LON > w) & (LON < e) & (LAT > s) & (LAT < no) & (z > 0); im.set_clim(*np.nanpercentile(100 * F[b], [2, 98]))
            f.colorbar(im, ax=x, shrink=.7)
    f.tight_layout(); Path("res").mkdir(exist_ok=True); f.savefig("res/hima500.png"); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": stats() if sys.argv[1] == "stats" else extract(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
