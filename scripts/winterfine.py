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


def pub(f_, n, key, k=5):
    """A band of a published 500 m file on the 100 m grid of an area."""
    import rasterio as rio
    _, w, s, e, n_ = AR[key]
    with rio.open(glob.glob(f"z20/**/{f_}.tif", recursive=True)[0]) as r: wi = rio.windows.from_bounds(w, s, e, n_, r.transform).round_offsets().round_lengths(); a = r.read(r.descriptions.index(n) + 1, window=wi).astype(np.float32); a = np.where(a == r.nodata, np.nan, a * (r.scales[0] or 1))
    return np.repeat(np.repeat(a, k, 0), k, 1)


def only1030(key):
    """Winter frequency at 10:30 alone, on the 100 m grid of an area."""
    import slope_japan as sj
    if not hasattr(only1030, "m"):
        F = [np.load(glob.glob(f"hr/**/hr_{k}.npz", recursive=True)[0])["c"][0].astype(np.float32) for k in range(sj.NCH)]; C = np.concatenate(F, -1); n = C[:, 1]; v = np.where((n >= 30).all(0), (C[:, 0] / np.maximum(n, 1)).mean(0), np.nan); q = np.load("p/px.npz"); only1030.m = np.full((sj.NR, sj.NC), np.nan, np.float32); only1030.m[q["i"], q["j"]] = v
    _, w, s, e, n_ = AR[key]; i, j = int(round((46 - n_) / .005)), int(round((w - 122) / .005)); return np.repeat(np.repeat(only1030.m[i:i + int(round((n_ - s) / .005)), j:j + int(round((e - w) / .005))], 5, 0), 5, 1)


BD = (("10 km以内", lambda x, m: x - f.box(x, m, (101, 101))), ("500 m〜2.5 km", lambda x, m: f.box(x, m, (5, 5)) - f.box(x, m)), ("2.5〜10 km", lambda x, m: f.box(x, m) - f.box(x, m, (101, 101))))


def ee_winter():
    from affine import Affine
    X = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in MS}; return np.mean([X[m]["a"] for m in MS], 0), Affine(*X[11]["t"])


def score():
    import holdout12 as h, earthenv_direct as ed
    f.RG.update(AR); rng = np.random.default_rng(0); E, t = ee_winter(); R, info = [], []
    for key in AR:
        F = glob.glob(f"w/**/w_{key}.npz", recursive=True)
        if not F: print("OUT no", key); continue
        g = dict(np.load(F[0])); H, W, tr = f.grid(key); lo, la = np.meshgrid(tr.c + (np.arange(W) + .5) * tr.a, tr.f + (np.arange(H) + .5) * tr.e); z = g["t_z"].astype(np.float32); M = {"EarthEnvの冬": ed.at(E, t, lo, la).astype(np.float32), "kiriの夏": pub("kiri_slope_cloud_500m", "warm", key), "kiriの冬": pub("kiri_slope_cloud_500m_nov_apr_day", "day_low_nov_apr", key), "kiriの冬 10:30だけ": only1030(key)}; wood = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (z > 100); info.append(dict(key=key, wood=int((wood & np.isfinite(M["kiriの冬"])).sum()), ls=float(np.nanmean(g["ls"][wood])), lq=float(np.nanmean(g["lq"][wood])), s2=float(np.nanmean(g["s2"][wood])), kiri=float(np.nanmean(M["kiriの冬 10:30だけ"][wood])), n=float(np.nanmedian(g["ls_n"][wood])), ns2=float(np.nanmedian(g["s2_n"][wood])), snow=float(g["ls_snow"][wood].mean())))
        for ref, k_ in (("Landsat（kiriの規則）", "ls"), ("Landsat（CFMask）", "lq"), ("Sentinel-2（kiriの規則、参考）", "s2")):
            L, a, b = (g[k_ + x] for x in ("", "_a", "_b")); m = wood & np.isfinite(L + a + b + sum(M.values()))
            if m.sum() < 5000: continue
            for band, dv in BD:
                D = {k: dv(np.where(m, v, 0), m) for k, v in {**M, "標高": z, "L": L, "a": a, "b": b}.items()}; k = m & np.isfinite(sum(D.values())); D = {n: v[k] - v[k].mean() for n, v in D.items()}; c = lambda u, v: float((u * v).mean() / np.sqrt((u * u).mean() * (v * v).mean())); r = c(D["a"], D["b"]); rs = lambda u: u - D["標高"] * (u * D["標高"]).mean() / (D["標高"] ** 2).mean(); R.append(dict(region=key, kyushu=key in KY, ref=ref, band=band, n=int(k.sum()), rel=max(2 * r / (1 + r), 1e-3), sdL=float(D["L"].std()), **{n: c(D[n], D["L"]) for n in ("標高", *M)}, **{"p " + n: c(rs(D[n]), rs(D["L"])) for n in M}, **{"b " + n: float((D[n] * D["L"]).mean() / (D[n] ** 2).mean()) for n in M}))  # noqa: E731
        print("OUT", key, len(R), flush=True)
    R = pd.DataFrame(R); I = pd.DataFrame(info); NM = lambda k: AR[k][0]; F_ = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、{x[3]}/{x[4]}"; pool = lambda d, n: np.average(d[n] / np.sqrt(d.rel), weights=d.rel); C = ("標高", "EarthEnvの冬", "kiriの夏", "kiriの冬", "kiriの冬 10:30だけ"); o = ["# 冬の細かい模様：LandsatとSentinel-2での確かめ", "", "手順：docs/WINTERFINE_PLAN.md のA（計算前に固定）。森林、標高100 m以上、冬の地図に値のある画素。", ""]  # noqa: E731
    for t, w in (("九州", R.kyushu), ("九州以外（雪の少ない所）", ~R.kyushu)):
        o += [f"## {t}（{R[w].region.nunique()}山域）", "", "|正解|細かさ|標高だけ|EarthEnvの冬|kiriの夏|**kiriの冬**|冬の10:30だけ|冬−夏（95%区間、上の山域）|冬−EarthEnv|標高を引いた相関：夏|冬|", "|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|"]
        for (ref, band), d in R[w].groupby(["ref", "band"], sort=False): o.append(f"|{ref}|{band}|" + "|".join(f"{pool(d, n):.2f}" for n in C) + f"|{F_(h.boot((d['kiriの冬'] - d['kiriの夏']).to_numpy(), rng))}|{F_(h.boot((d['kiriの冬'] - d['EarthEnvの冬']).to_numpy(), rng))}|{pool(d, 'p kiriの夏'):.2f}|{pool(d, 'p kiriの冬'):.2f}|")
        o.append("")
    o += ["相関は、正解の奇数年と偶数年の冬の一致から雑音を補正した値。差は補正前の相関の、山域ごとの差の平均。", "", "## 山域ごと（Landsat、kiriの規則。補正前の相関、500 m〜2.5 km／2.5〜10 km）", "", "|山域|画素（100 m）|正解の信頼度|kiriの夏|kiriの冬|冬の傾き（正解÷地図）|頻度：Landsat（規則／CFMask）|Sentinel-2|kiri 10:30|日数 Landsat／S2|", "|---|---:|---|---|---|---|---|---:|---:|---|"]; X = R[R.ref == "Landsat（kiriの規則）"].set_index(["region", "band"])
    for k in AR:
        if (k, "500 m〜2.5 km") not in X.index: o.append(f"|{NM(k)}|—|値のある森林が足りない|||||||"); continue
        a, b, i = X.loc[(k, "500 m〜2.5 km")], X.loc[(k, "2.5〜10 km")], I.set_index("key").loc[k]; o.append(f"|{NM(k)}{'（取り置き）' if k in HOLD else ''}|{int(a.n):,}|{a.rel:.2f}／{b.rel:.2f}|{a['kiriの夏']:.2f}／{b['kiriの夏']:.2f}|**{a['kiriの冬']:.2f}／{b['kiriの冬']:.2f}**|{a['b kiriの冬']:.2f}／{b['b kiriの冬']:.2f}|{100 * i.ls:.0f}%／{100 * i.lq:.0f}%|{100 * i.s2:.0f}%|{100 * i.kiri:.0f}%|{i.n:.0f}／{i.ns2:.0f}|")
    Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/pattern.csv", index=False); I.round(4).to_csv("res/areas.csv", index=False); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def shift():
    """Are the winter clouds in the right place? Correlation with the references when a 500 m map is moved by whole pixels (positive = the map is moved north / east)."""
    f.RG.update(AR); P = range(-3, 4); T = {}; U = {}
    def moved(key, get, dy, dx): return get(key, dy, dx)
    import rasterio as rio
    def pubs(fn, n):
        with rio.open(glob.glob(f"z20/**/{fn}.tif", recursive=True)[0]) as r: a = r.read(r.descriptions.index(n) + 1).astype(np.float32); return np.where(a == r.nodata, np.nan, a * (r.scales[0] or 1))
    only1030("yakushima"); F = {"冬": pubs("kiri_slope_cloud_500m_nov_apr_day", "day_low_nov_apr"), "冬 10:30だけ": only1030.m, "夏": pubs("kiri_slope_cloud_500m", "warm")}
    for key in AR:
        G = glob.glob(f"w/**/w_{key}.npz", recursive=True)
        if not G: continue
        g = dict(np.load(G[0])); _, w, s, e, n_ = AR[key]; i, j, h_, w_ = int(round((46 - n_) / .005)), int(round((w - 122) / .005)), int(round((n_ - s) / .005)), int(round((e - w) / .005)); wood = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["t_z"] > 100)
        for name, A in F.items():
            cut = {(dy, dx): np.repeat(np.repeat(A[i + dy:i + dy + h_, j - dx:j - dx + w_], 5, 0), 5, 1) for dy in P for dx in P}; al = np.logical_and.reduce([np.isfinite(v) for v in cut.values()])
            for ref, k_ in (("規則", "ls"), ("CFMask", "lq"), ("S2", "s2")):
                L = g[k_]; m = wood & np.isfinite(L) & al
                if m.sum() < 5000: continue
                for band, dv in BD[1:]:
                    l = dv(np.where(m, L, 0), m); q = np.full((7, 7), np.nan)
                    for a, dy in enumerate(P):
                        for b, dx in enumerate(P): x = dv(np.where(m, cut[dy, dx], 0), m); k = m & np.isfinite(x + l); q[a, b] = np.corrcoef(x[k], l[k])[0, 1]
                    T.setdefault((name, ref, band), {})[key] = q
        print("OUT", key, flush=True)
    for (name, ref, band), v in T.items():
        for t, ks in (("Kyushu", [k for k in v if k in KY]), ("other", [k for k in v if k not in KY])):
            M = np.mean([v[k] for k in ks], 0); a, b = np.unravel_index(M.argmax(), M.shape); best = [np.unravel_index(v[k].argmax(), (7, 7)) for k in ks]; print("OUT %s | %s | %s | %s (%d areas): best at north %+d east %+d pixels r %.3f, unmoved %.3f; median best of the areas north %+.1f east %+.1f" % (name, ref, band, t, len(ks), P[a], P[b], M[a, b], M[3, 3], np.median([P[x[0]] for x in best]), np.median([P[x[1]] for x in best])), "| north -3..3 at east 0:", np.round(M[:, 3], 3).tolist(), "| east -3..3 at north 0:", np.round(M[3], 3).tolist())


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
