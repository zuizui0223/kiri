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


def full1030():
    """Winter low-cloud share at 10:30 on the full 500 m grid (V1.3.1 classes, mean of the six months)."""
    wf.only1030("yakushima"); return wf.only1030.m


def bil(a, key):
    """A full 500 m grid (NaN = none) on the 100 m grid of an area, bilinear."""
    import slope_japan as sj
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    H, W, tr = f.grid(key); o = np.full((H, W), np.nan, np.float32); reproject(np.asarray(a, np.float32), o, src_transform=from_origin(sj.W, sj.N, sj.D, sj.D), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); return o


def summer100(key):
    """The published 100 m map (May-October, 10:30) on the grid of an area."""
    import rasterio as rio
    _, w, s, e, n = f.RG[key]
    with rio.open(glob.glob("z20/**/kiri_slope_cloud_100m.tif", recursive=True)[0]) as r: a = r.read(1, window=rio.windows.from_bounds(w, s, e, n, r.transform).round_offsets().round_lengths(), boundless=True, fill_value=r.nodata).astype(np.float32); return np.where(a == r.nodata, np.nan, a * (r.scales[0] or 1))


def mfreq(key):
    """Winter cloud frequency of Terra MODIS on the 100 m grid (equal month weights) and the number of days."""
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    md.AR = wf.AR; A, T = [], []
    for x in sorted(glob.glob("m/**/w_*.npz", recursive=True)):
        q = np.load(x)
        if f"a_{key}" in q.files: A.append(q[f"a_{key}"]); T += q[f"d_{key}"].astype(str).tolist()
    A = np.concatenate(A); T = pd.to_datetime(T); k, _, n, _ = wf.freq(A, T, np.ones(len(T), bool)); c, r, _, _ = md.win(key); H, W, tr = f.grid(key); z = np.full((H, W), np.nan, np.float32); reproject(k, z, src_transform=from_origin(-180 + c * md.G, 90 - r * md.G, md.G, md.G), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); return z, float(np.nanmedian(n))


V = {"W0": ("地形だけ", ""), "W1": ("＋冬500 m（10:30）", "h"), "W2": ("＋冬500 m（3時刻の平均）", "h3"), "W3": ("＋Sentinel-2の冬", "h3s"), "W4": ("＋夏の100 m版", "h3su"), "W5": ("＋MODISの冬", "h3sum"), "W6": ("W3＋MODIS（夏の版なし）", "h3sm")}; GRP = {"h": ["hm"], "3": ["hm3"], "s": ["sc", "sc3", "sc7"], "u": ["sm"], "m": ["mc", "mc3", "mc7"]}


def load(key, modis_=True):
    """Everything about one area on its 100 m grid: references, inputs, and the mask of checked forest."""
    q, g = np.load(glob.glob(f"w/**/w_{key}.npz", recursive=True)[0]), np.load(glob.glob(f"g/**/g_{key}.npz", recursive=True)[0]); X = {k: g[k] for k in g.files if k.startswith("g_")}; v3 = wf.pub; M, nd = mfreq(key) if modis_ else (np.zeros(q["ls"].shape, np.float32), 0)
    if not hasattr(load, "p"): import winter_dry as wd; load.p = (full1030(), wd.v20("kiri_slope_cloud_500m_nov_apr_day", "day_low_nov_apr"), wd.v20("kiri_slope_cloud_500m", "warm"))
    Y = dict(p10=bil(load.p[0], key), p3=bil(load.p[1], key), warm=bil(load.p[2], key), s2=g["s2w"], s100=summer100(key), modis=M); m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (g["g_z"] > 100) & np.isfinite(sum(Y.values())); return q, X, Y, m, nd


def feats(X, Y, m):
    d = dict(X); b = lambda x: f.box(x, m); d["gz"] = X["g_z"] - b(X["g_z"]); d["hm"], d["hm3"], d["sm"] = (Y[k] - b(Y[k]) for k in ("p10", "p3", "s100"))  # noqa: E731
    for n, k in (("sc", "s2"), ("mc", "modis")): B = b(Y[k]); d[n], d[n + "3"], d[n + "7"] = Y[k] - B, f.box(Y[k], m, (3, 3)) - B, f.box(Y[k], m, (7, 7)) - B
    return d


def cols(v, d): return [c for c in d if c.startswith("g_")] + ["gz"] + [c for k in V[v][1] for c in GRP[k]]


def model():
    from sklearn.ensemble import HistGradientBoostingRegressor as GB
    return GB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0)


def rows(keys, cap, rng):
    """Training rows of the areas: inputs, and the Landsat (kiri's rule) difference from the ~2.5 km mean."""
    R = []
    for key in keys:
        q, X, Y, m, nd = load(key); m = m & np.isfinite(q["ls"]); d = feats(X, Y, m); y = q["ls"] - f.box(q["ls"], m); i, j = np.nonzero(m & np.isfinite(y + d["hm"] + d["mc7"])); k = rng.permutation(len(i))[:cap]; t = pd.DataFrame({a: np.asarray(b)[i[k], j[k]] for a, b in d.items()}); t["y"], t["key"] = y[i[k], j[k]], key; R.append(t); print("OUT rows", key, len(t), "of", len(i), "MODIS days %.0f" % nd, flush=True)
    return pd.concat(R, ignore_index=True)


def predict(mod, c, X, Y, m):
    """The 100 m map: ~2.5 km mean of the winter 10:30 map plus the estimated fine difference."""
    d = feats(X, Y, m); ok = m & np.isfinite(d["hm"] + d["mc7"]); y = np.full(m.shape, np.nan, np.float32); y[ok] = f.box(Y["p10"], m)[ok] + mod.predict(np.stack([d[x][ok] for x in c], 1).astype(np.float32)); return y


def judge(key, P, q, X, Y, m):
    """Correlation of maps with the two Landsat references: differences from the ~2.5 km mean (a) and inside the 500 m pixels (b)."""
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]); R = []; P = {**P, "標高": X["g_z"].astype(np.float32), "冬500 m": Y["p3"], "夏500 m": Y["warm"], "夏100 m": Y["s100"]}  # noqa: E731
    for ref, k in (("規則", "ls"), ("CFMask", "lq")):
        L, A, B = (q[k + x] for x in ("", "_a", "_b")); o = m & np.isfinite(L + A + B + sum(P.values())); r = dict(region=key, ref=ref, n=int(o.sum()))
        for t, dv in (("a", lambda x: x - f.box(x, o)), ("b", lambda x: x - f.cell(x, o))):
            l, a, b = dv(L), dv(A), dv(B); Z = {n: dv(x) for n, x in P.items()}; w = o & np.isfinite(l + a + b + sum(Z.values())); c = max(cc(a[w], b[w]), 1e-3); r.update({f"{t}_rel": 2 * c / (1 + c), f"{t}_sd": float(l[w].std()), **{f"{t}_{n}": cc(z[w], l[w]) for n, z in Z.items()}})
        R.append(r)
    return R


def dev(v):
    """Leave one of the 17 development areas out with the inputs of variant v."""
    rng = np.random.default_rng(0); T = rows(DEV, 60_000, rng); c = cols(v, T); R = []; print("OUT", v, len(c), "inputs", flush=True)
    for k in DEV: w = (T.key != k).to_numpy(); n = T.key[w].map(T.key[w].value_counts()).to_numpy(); mod = model().fit(T[c].to_numpy(np.float32)[w], T.y.to_numpy()[w], (1 / n) / (1 / n).mean()); q, X, Y, m, _ = load(k); R += judge(k, {v: predict(mod, c, X, Y, m)}, q, X, Y, m); print("OUT", v, {a: round(b, 3) if isinstance(b, float) else b for a, b in R[-2].items()}, flush=True)
    Path("dev").mkdir(exist_ok=True); pd.DataFrame(R).to_csv(f"dev/dev_{v}.csv", index=False)


def pick():
    """Choose the inputs: within 0.005 of the best mean correlation (kiri's rule, ~2.5 km), fewest kinds of input."""
    D = {v: pd.read_csv(glob.glob(f"dev/**/dev_{v}.csv", recursive=True)[0]) for v in V}; B = ["標高", "冬500 m", "夏500 m", "夏100 m"]; o = ["# 冬の100 m版：入力の選択（17山域、1つずつ抜いて学習）", "", "手順：docs/WINTER100_PLAN.md（計算前に固定）。", ""]; s = {}
    for ref in ("規則", "CFMask"):
        DR = {v: d[d.ref == ref].set_index("region") for v, d in D.items()}; x0 = DR["W0"]; X = {n: {t: x0[f"{t}_{n}"] for t in "ab"} for n in B}; X.update({v: {t: DR[v][f"{t}_{v}"] for t in "ab"} for v in V}); rel = {t: x0[f"{t}_rel"] for t in "ab"}; ky = x0.index.isin(wf.KY); pool = lambda u, t, w: float(np.average((u / np.sqrt(rel[t]))[w], weights=rel[t][w]))  # noqa: E731
        o += [f"## 正解：Landsat（{'kiriの規則' if ref == '規則' else 'CFMask'}）", "", "|版|相関の平均（周囲約2.5 kmとの差）|九州11|ほか6|雑音を補正（九州11／ほか6）|500 mの画素の中の差|同 雑音を補正|", "|---|---:|---:|---:|---|---:|---:|"]
        for n, u in X.items(): o.append(f"|{n + ' ' + V[n][0] if n in V else n}|{u['a'].mean():.4f}|{u['a'][ky].mean():.3f}|{u['a'][~ky].mean():.3f}|{pool(u['a'], 'a', ky):.2f}／{pool(u['a'], 'a', ~ky):.2f}|{u['b'].mean():.3f}|{pool(u['b'], 'b', ky | ~ky):.2f}|")
        o.append(""); s.update({v: X[v]["a"].mean() for v in V} if ref == "規則" else {})
    top = max(s.values()); v = min((x for x in V if s[x] >= top - .005), key=lambda x: (len(V[x][1]), -s[x])); o += [f"→ **{v}（{V[v][0]}）を使う**（最も高い {top:.4f}、選んだ版 {s[v]:.4f}）"]; Path("res").mkdir(exist_ok=True); json.dump(dict(v=v), open("res/pick.json", "w")); pd.concat([d.assign(v=v_) for v_, d in D.items()]).round(4).to_csv("res/dev.csv", index=False); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def final():
    """One test on the six areas kept aside."""
    import holdout12 as h, joblib
    v = json.load(open(glob.glob("pick/**/pick.json", recursive=True)[0]))["v"]; rng = np.random.default_rng(0); T = rows(DEV, 90_000, rng); c = cols(v, T); n = T.key.map(T.key.value_counts()).to_numpy(); mod = model().fit(T[c].to_numpy(np.float32), T.y.to_numpy(), (1 / n) / (1 / n).mean()); Path("model").mkdir(exist_ok=True); c2 = cols("W2", T); joblib.dump(dict(v=v, c=c, m=mod, c2=c2, m2=model().fit(T[c2].to_numpy(np.float32), T.y.to_numpy(), (1 / n) / (1 / n).mean())), "model/w100.joblib"); R = []
    for k in wf.HOLD: q, X, Y, m, _ = load(k); R += judge(k, {"新": predict(mod, c, X, Y, m)}, q, X, Y, m); print("OUT", {a: round(b, 3) if isinstance(b, float) else b for a, b in R[-2].items()}, flush=True)
    R = pd.DataFrame(R); B = ["標高", "冬500 m", "夏500 m", "夏100 m"]; F = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、{x[3]}/{x[4]}"; o = ["# 冬の100 m版：取り置きの6山域での最終試験", "", f"手順：docs/WINTER100_PLAN.md（計算前に固定）。入力 {v}（{V[v][0]}）、学習は17山域。", ""]; ok = {}  # noqa: E731
    for ref in ("規則", "CFMask"):
        d = R[R.ref == ref].reset_index(drop=True)
        for t, nm in (("a", "周囲約2.5 kmとの差"), ("b", "500 mの画素の中の差")):
            pool = lambda n: float(np.average(d[f"{t}_{n}"] / np.sqrt(d[f"{t}_rel"]), weights=d[f"{t}_rel"])); o += [f"## {'kiriの規則' if ref == '規則' else 'CFMask'}：{nm}", "", "|山域|画素|" + "|".join(B) + "|**新しい100 m版**|正解の信頼度|実際の差のSD（ポイント）|", "|---|" + "---:|" * 8] + [f"|{wf.AR[r.region][0]}|{r.n:,}|" + "|".join(f"{r[f'{t}_{b}']:.3f}" for b in (*B, "新")) + f"|{r[t + '_rel']:.2f}|{100 * r[t + '_sd'] * np.sqrt(r[t + '_rel']):.1f}|" for _, r in d.iterrows()] + ["|**平均**||" + "|".join(f"{d[f'{t}_{b}'].mean():.3f}" for b in (*B, "新")) + "|||", "|雑音を補正||" + "|".join(f"{pool(b):.2f}" for b in (*B, "新")) + "|||", ""]  # noqa: E731
            for b in B: x = h.boot((d[f"{t}_新"] - d[f"{t}_{b}"]).to_numpy(), rng); ok[ref, t, b] = x; o.append(f"- 新 − {b}：{F(x)}")
            o.append("")
    g = [all(ok["規則", "a", b][1] > 0 for b in B), all(ok["CFMask", "a", b][0] > 0 for b in B), all(ok[r_, "b", "標高"][0] > 0 for r_ in ("規則", "CFMask"))]; o += ["## 判定", "", *(f"{i + 1}. {t}：{'満たす' if x else '満たさない'}" for i, (t, x) in enumerate(zip(("規則のLandsatで、4つの相手すべてを上回る（区間の下限が0より上）", "CFMaskでも4つすべてより平均が高い", "500 mの画素の中で標高だけより高い（両方の正解）"), g))), "", f"→ **{'九州の100 m版を作る' if g[0] and g[1] else '作らない'}**"]; Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/final.csv", index=False); json.dump(dict(ok=bool(g[0] and g[1]), fine=bool(g[2])), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def hourly():
    """Do the fine patterns (500 m to 2.5 km) of the three times of day agree once sampling noise is taken out? Halves = months 11, 1, 3 and 12, 2, 4."""
    import slope_japan as sj
    C = np.concatenate([np.load(glob.glob(f"hr/**/hr_{k}.npz", recursive=True)[0])["c"].astype(np.float32) for k in range(sj.NCH)], -1); q = np.load("p/px.npz"); H = {}; la, lo = sj.N - (np.arange(sj.NR) + .5) * sj.D, sj.W + (np.arange(sj.NC) + .5) * sj.D
    for t in range(3):
        for a, ms in (("A", (0, 2, 4)), ("B", (1, 3, 5))): n = C[t][list(ms), 1]; v = np.where((n >= 30).all(0), (C[t][list(ms), 0] / np.maximum(n, 1)).mean(0), np.nan); x = np.full((sj.NR, sj.NC), np.nan, np.float32); x[q["i"], q["j"]] = np.where(q["z"] >= 200, v, np.nan); H[t, a] = x
    m = np.isfinite(sum(H.values())); D = {b: {k: (f.box(x, m, (5, 5)) - 0 if b == "500 m〜2.5 km" else f.box(x, m, (5, 5))) for k, x in H.items()} for b in ("500 m〜2.5 km", "2.5〜10 km")}; D["500 m〜2.5 km"] = {k: H[k] - D["500 m〜2.5 km"][k] for k in H}; D["2.5〜10 km"] = {k: D["2.5〜10 km"][k] - f.box(H[k], m, (21, 21)) for k in H}; cc = lambda a, b, w: float(np.corrcoef(a[w], b[w])[0, 1]); T = ("10:30", "12:00", "15:00")  # noqa: E731
    for b, d in D.items():
        for nm, (s, n, w_, e) in (("Kyushu", (30, 34, 129, 132.2)), ("all", (24, 46, 122, 147))):
            z = np.zeros(m.shape, bool); z[np.ix_((la > s) & (la < n), (lo > w_) & (lo < e))] = True; w = z & m & np.isfinite(sum(d.values())); rel = [cc(d[t, "A"], d[t, "B"], w) for t in range(3)]; print("OUT", b, nm, "pixels", int(w.sum()), "| agreement of the two halves of months", {T[t]: round(rel[t], 3) for t in range(3)}, "| between times after taking out the noise", {f"{T[a]}-{T[c]}": round((cc(d[a, "A"], d[c, "B"], w) + cc(d[a, "B"], d[c, "A"], w)) / 2 / np.sqrt(rel[a] * rel[c]), 3) for a, c in ((0, 1), (0, 2), (1, 2))}, "| sd in points", {T[t]: round(100 * float(np.std((d[t, "A"][w] + d[t, "B"][w]) / 2)), 2) for t in range(3)})


RW, RS, RE, RN = 128.5, 27., 132.5, 35.                                                                 # production region: Kyushu and the islands around it, 0.5-degree tiles
KH, KW = 8000, 4000; DAY = .91                                                                        # size of the daytime-mean pattern relative to 10:30 (hourly())


def ktiles(): return [(float(a), float(o)) for a, o in md.subtiles() if RS <= a < RN and RW <= o < RE]


def lowtiles():
    """The other tiles of the region with land (five or more 500 m pixels) but almost nothing above 200 m; no MODIS there, so their forest is estimated from terrain and the 500 m map."""
    import slope_japan as sj
    q = np.load("p/px.npz"); T = pd.DataFrame(dict(a=np.floor(sj.latc(q["i"]) * 2) / 2, o=np.floor(sj.lonc(q["j"]) * 2) / 2)).value_counts(); return [(float(a), float(o)) for (a, o), n in T.sort_index().items() if n >= 5 and RS <= a < RN and RW <= o < RE and (a, o) not in ktiles()]


def kterr(k, n, low=False):
    """Terrain, trees, water and winter Sentinel-2 of the production tiles (inside of each tile only)."""
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); L = lowtiles() if low else ktiles(); print("OUT tiles", len(L), L, flush=True); cache = {}; Path("kt").mkdir(exist_ok=True)
    for a, o in L[int(k)::int(n)]:
        f.RG["x"] = ("x", o, a, round(o + .5, 3), round(a + .5, 3)); z, m = f.glo30("x"); X = {"g_" + c: v for c, v in f.terrain(z, m, a).items()}; del z; fj.water.tree = None; w = fj.water("x"); t = fj.water.tree if fj.water.tree is not None else np.zeros_like(w); X["s2w"], X["s2snow"] = s2cog("x", cache); np.savez_compressed(f"kt/t_{a:.1f}_{o:.1f}.npz", water=w, tree=t, **X); print("OUT", a, o, "land %.2f" % ((X["g_z"] > 0) & (w < .5)).mean(), "tree %.2f" % (t >= .8).mean(), "S2 %.2f" % np.isfinite(X["s2w"]).mean(), flush=True)


def kmodis(year):
    """Terra 250 m images of the production tiles, November-April days of one calendar year, chosen by the distance of the tile centre as in the trial; sea set to unknown."""
    import slope_japan as sj
    from scipy.ndimage import binary_dilation
    md.CUR[0] = "terra"; S = md.session(); L = ktiles(); G = md.G; q = np.load("p/px.npz"); land = np.zeros((sj.NR, sj.NC), bool); land[q["i"], q["j"]] = True; land = binary_dilation(land, iterations=2); O, T, SEA, nreq, fail, gap = [[] for _ in L], [[] for _ in L], [], 0, 0, 0
    for a, o in L: c, r, w, k = md.twin(a, o); la, lo = 90 - (r + np.arange(k) + .5) * G, -180 + (c + np.arange(w) + .5) * G; SEA.append(~land[np.clip(((sj.N - la) / sj.D).astype(int), 0, sj.NR - 1)][:, np.clip(((lo - sj.W) / sj.D).astype(int), 0, sj.NC - 1)])
    for d in [d for d in pd.date_range(f"{year}-01-01", f"{year}-12-31") if d.month in MS]:
        t, _ = md.track(S, d); C = {}
        if not t: continue
        for n, (a, o) in enumerate(L):
            if md.near(t, a + .25, o + .25) > md.MAXD: continue
            c, r, w, k = md.twin(a, o); z = np.full((k, w), 255, np.uint8)
            for ty in range(r // 512, (r + k - 1) // 512 + 1):
                for tx in range(c // 512, (c + w - 1) // 512 + 1):
                    if (tx, ty) not in C: v = md.tile(S, d, tx, ty); nreq += 1; fail += v is None; gap += isinstance(v, str); C[tx, ty] = None if isinstance(v, str) else v
                    if C[tx, ty] is None: continue
                    y0, y1, x0, x1 = max(r, ty * 512), min(r + k, ty * 512 + 512), max(c, tx * 512), min(c + w, tx * 512 + 512); z[y0 - r:y1 - r, x0 - c:x1 - c] = C[tx, ty][y0 - ty * 512:y1 - ty * 512, x0 - tx * 512:x1 - tx * 512]
            if (z == 255).mean() > .5: continue
            z[SEA[n]] = 255; O[n].append(z); T[n].append(f"{d:%Y%m%d}")
        if d.day == 1: print("OUT", f"{d:%Y-%m-%d}", "tiles read", nreq, flush=True)
    Path("mk").mkdir(exist_ok=True); np.savez_compressed(f"mk/k_{year}.npz", **{f"a_{a:.1f}_{o:.1f}": np.array(O[n], np.uint8) for n, (a, o) in enumerate(L) if O[n]}, **{f"d_{a:.1f}_{o:.1f}": np.array(T[n]) for n, (a, o) in enumerate(L) if O[n]}); print("OUT done", year, "read", nreq, "failed", fail, "no image", gap, "days per tile", np.quantile([len(x) for x in T], [0, .25, .5, .75, 1]).tolist()); assert fail < .01 * nreq and gap < .15 * nreq


def kfreq():
    """Winter MODIS cloud frequency on the 100 m grid of the region; neighbouring tiles are blended over their margins."""
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    F = [np.load(x) for x in sorted(glob.glob("mk/**/k_*.npz", recursive=True))]; print("OUT years", len(F)); assert len(F) == 19; S, K = np.zeros((KH, KW), np.float32), np.zeros((KH, KW), np.float32); P = 30; w1 = np.minimum(np.minimum(np.arange(560) + .5, 560 - np.arange(560) - .5) / 60, 1); w = np.outer(w1, w1).astype(np.float32)
    for a, o in ktiles():
        k = f"{a:.1f}_{o:.1f}"; A = np.concatenate([x["a_" + k] for x in F if "a_" + k in x.files]); T = pd.to_datetime(np.concatenate([x["d_" + k] for x in F if "d_" + k in x.files]).astype(str)); v = (A < 255).any(0); y = np.full(v.shape, np.nan, np.float32); y[v] = wf.freq(A[:, v], T, np.ones(len(T), bool))[0]; c, r, _, _ = md.twin(a, o); z = np.full((560, 560), np.nan, np.float32)
        reproject(y, z, src_transform=from_origin(-180 + c * md.G, 90 - r * md.G, md.G, md.G), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=from_origin(o - P * .001, a + .5 + P * .001, .001, .001), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); i, j = int(round((RN - a - .5) / .001)) - P, int(round((o - RW) / .001)) - P; i0, i1, j0, j1 = max(i, 0), min(i + 560, KH), max(j, 0), min(j + 560, KW); q = z[i0 - i:i1 - i, j0 - j:j1 - j]; g = np.isfinite(q); u = w[i0 - i:i1 - i, j0 - j:j1 - j]; S[i0:i1, j0:j1] += np.where(g, q, 0) * u; K[i0:i1, j0:j1] += g * u; print("OUT", k, "days", len(T), "frequency %.3f" % np.nanmean(z) if g.any() else "", flush=True)
    Path("kf").mkdir(exist_ok=True); np.savez_compressed("kf/modis.npz", k=np.where(K > 0, S / np.maximum(K, 1e-6), np.nan).astype(np.float32))


def hourly_summer():
    """The same check for May-October (08:00, 10:30, 12:00, 15:00); halves = odd and even years."""
    import slope_japan as sj, re
    q = np.load("p/px.npz"); H, la, lo = {}, sj.N - (np.arange(sj.NR) + .5) * sj.D, sj.W + (np.arange(sj.NC) + .5) * sj.D; FS = sorted(glob.glob("cnt/**/c_*.npz", recursive=True))
    for a, r in (("A", 1), ("B", 0)):
        C = sum(np.load(x)["c"].astype(np.float32) for x in FS if int(re.search(r"c_(\d+)", x)[1]) % 2 == r)
        for t in range(4): n = C[2, :, t]; v = np.where((n >= 20).all(0), (C[0, :, t] / np.maximum(n, 1)).mean(0), np.nan); x = np.full((sj.NR, sj.NC), np.nan, np.float32); x[q["i"], q["j"]] = np.where(q["z"] >= 200, v, np.nan); H[t, a] = x
    m = np.isfinite(sum(H.values())); B5 = {k: f.box(x, m, (5, 5)) for k, x in H.items()}; D = {"500 m-2.5 km": {k: H[k] - B5[k] for k in H}, "2.5-10 km": {k: B5[k] - f.box(H[k], m, (21, 21)) for k in H}}; cc = lambda a, b, w: float(np.corrcoef(a[w], b[w])[0, 1]); T = ("08:00", "10:30", "12:00", "15:00")  # noqa: E731
    for b, d in D.items():
        for nm, (s, n, w_, e) in (("Kyushu", (30, 34, 129, 132.2)), ("all", (24, 46, 122, 147))):
            z = np.zeros(m.shape, bool); z[np.ix_((la > s) & (la < n), (lo > w_) & (lo < e))] = True; w = z & m & np.isfinite(sum(d.values())); rel = [cc(d[t, "A"], d[t, "B"], w) for t in range(4)]; print("OUT", b, nm, "pixels", int(w.sum()), "| agreement of odd and even years", {T[t]: round(rel[t], 3) for t in range(4)}, "| between times after taking out the noise", {f"{T[a]}-{T[c]}": round(float((cc(d[a, "A"], d[c, "B"], w) + cc(d[a, "B"], d[c, "A"], w)) / 2 / np.sqrt(rel[a] * rel[c])), 3) for a in range(4) for c in range(a + 1, 4)}, "| sd in points", {T[t]: round(100 * float(np.std((d[t, "A"][w] + d[t, "B"][w]) / 2)), 2) for t in range(4)})


def mosaic():
    """Inputs of the whole region on one 100 m grid; terrain only on land pixels."""
    f.RG["x"] = ("x", RW, RS, RE, RN); FS = sorted(glob.glob("kt/**/t_*.npz", recursive=True)); print("OUT terrain tiles", len(FS)); A = {k: np.full((KH, KW), np.nan, np.float32) for k in ("g_z", "water", "tree", "s2w")}; at = lambda x: (lambda a, o: np.s_[int(round((RN - a - .5) / .001)):int(round((RN - a) / .001)), int(round((o - RW) / .001)):int(round((o + .5 - RW) / .001))])(*map(float, Path(x).stem[2:].split("_")))  # noqa: E731
    for x in FS:
        with np.load(x) as g: [A[k].__setitem__(at(x), g[k]) for k in A]
    land = (A["g_z"] > 0) & (A["water"] < .5); pos = np.full((KH, KW), -1, np.int32); pos[land] = np.arange(land.sum())
    with np.load(FS[0]) as g: G = [k for k in g.files if k.startswith("g_")]
    X = {k: np.full(int(land.sum()), np.nan, np.float32) for k in G}
    for x in FS:
        with np.load(x) as g: p = pos[at(x)]; w = p >= 0; [X[k].__setitem__(p[w], g[k][w]) for k in G]
    return A, X, land


def kmap():
    """The winter 100 m maps of Kyushu: 10:30, daytime mean and daytime total, with the kind of estimate."""
    import joblib, winter_dry as wd
    M = joblib.load(glob.glob("model/**/w100.joblib", recursive=True)[0]); A, X, land = mosaic(); F1 = "kiri_slope_cloud_500m_nov_apr_day"; B = dict(p10=bil(full1030(), "x"), p3=bil(wd.v20(F1, "day_low_nov_apr"), "x"), tot=bil(wd.v20(F1, "day_total_nov_apr"), "x")); Y = dict(p10=B["p10"], p3=B["p3"], s2=A["s2w"], s100=summer100("x"), modis=np.load(glob.glob("kf/**/modis.npz", recursive=True)[0])["k"] if "m" in V[M["v"]][1] else np.zeros((KH, KW), np.float32))
    base = land & np.isfinite(sum(B.values())); forest = base & (A["tree"] >= .8); full = forest & (A["g_z"] > 100) & np.isfinite(Y["s2"] + Y["s100"] + Y["modis"]); O = {k: np.full((KH, KW), np.nan, np.float32) for k in B}; kind = np.zeros((KH, KW), np.uint8); print("OUT land with a winter value", int(base.sum()), "forest %.3f" % (forest.sum() / base.sum()), "of the forest with every input %.3f" % (full.sum() / forest.sum()), "variant", M["v"], flush=True)
    for mk, use, q, c, mod in ((base, base, 2, M["c2"], M["m2"]), (forest, forest, 3, M["c2"], M["m2"]), (full, full, 1, M["c"], M["m"])):
        z = {**Y, **({} if q == 1 else dict(s2=Y["p3"], s100=Y["p3"], modis=Y["p3"]))}; d = feats({"g_z": A["g_z"]}, z, mk); ok = use & np.isfinite(d["hm"] + d["hm3"] + (d["mc7"] + d["sc7"] + d["sm"] if q == 1 else 0)); w = ok[land]; T = np.stack([X[k][w] if k.startswith("g_") else d[k][ok] for k in c], 1).astype(np.float32); v = np.concatenate([mod.predict(T[a:a + 1_000_000]) for a in range(0, len(T), 1_000_000)]).astype(np.float32); kind[ok] = q; print("OUT kind", q, "pixels", int(ok.sum()), "sd of the fine difference %.2f points" % (100 * v.std()), flush=True)
        for k in O: O[k][ok] = np.clip(f.box(B[k], mk)[ok] + v * (1 if k == "p10" else DAY), 0, 1)
    few = forest & (kind == 2); kind[few] = 3; print("OUT forest patches with little forest around them, estimated with all land as the surroundings:", int(few.sum()), "| land without a value:", int((base & (kind == 0)).sum()))
    Path("ko").mkdir(exist_ok=True); np.savez_compressed("ko/k100.npz", kind=kind, dry=land, z=np.clip(np.nan_to_num(A["g_z"]), 0, 9999).astype(np.uint16), **{k: np.where(np.isfinite(v), np.round(np.nan_to_num(v) * 1e4), 65535).astype(np.uint16) for k, v in O.items()}); m5 = lambda a, w: np.where(w.reshape(KH // 5, 5, KW // 5, 5).sum((1, 3)) >= 20, np.where(w, np.nan_to_num(a), 0).reshape(KH // 5, 5, KW // 5, 5).sum((1, 3)) / np.maximum(w.reshape(KH // 5, 5, KW // 5, 5).sum((1, 3)), 1), np.nan)  # noqa: E731
    for k in O: a, b = m5(O[k], kind > 0), m5(B[k], kind > 0); g = np.isfinite(a + b); print("OUT", k, "500 m means of the new map against the 500 m map: mean difference %+.3f points, sd %.2f, largest %.1f; r %.4f" % (100 * (a - b)[g].mean(), 100 * (a - b)[g].std(), 100 * abs(a - b)[g].max(), np.corrcoef(a[g], b[g])[0, 1]))


def kcheck():
    """The finished map against Landsat in the 15 Kyushu areas; the four kept aside are marked."""
    q0 = np.load(glob.glob("ko/**/k100.npz", recursive=True)[0]); N1 = np.where(q0["p10"] < 65535, q0["p10"] * 1e-4, np.nan).astype(np.float32); R = []
    for k in wf.KY: q, X, Y, m, _ = load(k, False); _, w, s, e, n = wf.AR[k]; i, j = int(round((RN - n) / .001)), int(round((w - RW) / .001)); H, W = m.shape; c = np.s_[i:i + H, j:j + W]; R += judge(k, {"新": N1[c]}, q, X, Y, m & (q0["kind"][c] == 1)); r = R[-2]; print("OUT", wf.AR[k][0], "(kept aside)" if k in wf.HOLD else "", {a: round(b, 3) if isinstance(b, float) else b for a, b in r.items() if a[:2] in ("a_", "n")}, flush=True)
    R = pd.DataFrame(R); Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/kyushu100_areas.csv", index=False)
    for ref, d in R.groupby("ref"): print("OUT", ref, {t: {b: round(float(np.average(d[f"{t}_{b}"] / np.sqrt(d[f"{t}_rel"]), weights=d[f"{t}_rel"])), 3) for b in ("標高", "冬500 m", "夏500 m", "夏100 m", "新")} for t in "ab"})


def diff100(v, z, f5, z5):
    """v minus the local mean at the same elevation; the mean comes from the 500 m map with the nodes and weights of slope_japan.local_diff, read at the elevation of each 100 m pixel."""
    import slope_japan as sj
    o, w = np.zeros(v.shape, np.float32), np.zeros(v.shape, np.float32); g5 = np.isfinite(f5) & (z5 >= 200); S, Hh = 100, 150; b5 = np.floor(z5 / 100).astype(int); top, left = int(round((sj.N - RN) / sj.D)), int(round((RW - sj.W) / sj.D)); ok = np.isfinite(v) & (z >= 200)
    for ci in range(0, sj.NR + 1, S):
        for cj in range(0, sj.NC + 1, S):
            a0, a1, c0, c1 = max((ci - S - top) * 5, 0), min((ci + S - top) * 5, KH), max((cj - S - left) * 5, 0), min((cj + S - left) * 5, KW)
            if a1 <= a0 or c1 <= c0: continue
            i0, i1, j0, j1 = max(ci - Hh, 0), min(ci + Hh, sj.NR), max(cj - Hh, 0), min(cj + Hh, sj.NC); vv = g5[i0:i1, j0:j1]
            if vv.sum() < 150: continue
            I, J = np.nonzero(vv); wg = (1 - abs(I + i0 + .5 - ci) / Hh) * (1 - abs(J + j0 + .5 - cj) / Hh); zz, ff, bb = z5[i0:i1, j0:j1][vv], f5[i0:i1, j0:j1][vv], b5[i0:i1, j0:j1][vv]; c = np.bincount(bb); sw = np.maximum(np.bincount(bb, wg), 1e-9); ks = np.flatnonzero(c >= 15)
            if len(ks) < 2: continue
            I, J = np.nonzero(ok[a0:a1, c0:c1]); h = np.maximum(1 - abs((I + a0 + .5) / 5 + top - ci) / S, 0) * np.maximum(1 - abs((J + c0 + .5) / 5 + left - cj) / S, 0); y = np.interp(z[a0:a1, c0:c1][I, J], (np.bincount(bb, wg * zz) / sw)[ks], (np.bincount(bb, wg * ff) / sw)[ks]); o[I + a0, J + c0] += h * y; w[I + a0, J + c0] += h
    return np.where(ok & (w > 0), v - o / np.maximum(w, 1e-9), np.nan).astype(np.float32)


def kbuild(out):
    """GeoTIFF files of the winter 100 m map of Kyushu."""
    import kyushu_month as km, winter_dry as wd, rasterio as rio, rasterio.shutil  # noqa: F401
    from rasterio.transform import from_origin
    q = dict(np.load(glob.glob("ko/**/k100.npz", recursive=True)[0])); px = np.load("p/px.npz"); f.RG["x"] = ("x", RW, RS, RE, RN); F1 = "kiri_slope_cloud_500m_nov_apr_day"; B = dict(p10=bil(full1030(), "x"), p3=bil(wd.v20(F1, "day_low_nov_apr"), "x"), tot=bil(wd.v20(F1, "day_total_nov_apr"), "x")); rest = q["dry"] & (q["kind"] == 0) & np.isfinite(sum(B.values())); q["kind"][rest] = 4
    for k in B: q[k][rest] = np.round(B[k][rest] * 1e4)
    print("OUT coast and islets filled with the 500 m map (kind 4):", int(rest.sum())); z5 = np.nan_to_num(km.full(px["z"], px)); o = Path(out); o.mkdir(exist_ok=True); z = q["z"].astype(np.float32); f5 = wd.v20("kiri_slope_cloud_500m_nov_apr_day", "day_low_nov_apr"); d = diff100(np.where(q["p3"] < 65535, q["p3"] * 1e-4, np.nan).astype(np.float32), z, f5, z5); e5 = wd.v20("kiri_slope_cloud_500m_nov_apr_equal_elevation_difference", "day_low_nov_apr_minus_local_mean_at_same_elevation"); i, j = int(round((46 - RN) / .005)), int(round((RW - 122) / .005)); e = e5[i:i + KH // 5, j:j + KW // 5]; n = np.isfinite(d).reshape(KH // 5, 5, KW // 5, 5).sum((1, 3)); m = np.where(n >= 20, np.nan_to_num(d).reshape(KH // 5, 5, KW // 5, 5).sum((1, 3)) / np.maximum(n, 1), np.nan); g = np.isfinite(m + e); print("OUT equal-elevation difference: 500 m means against V2.0 r %.4f, mean gap %+.3f, sd of the gap %.2f points; pixels %d" % (np.corrcoef(m[g], e[g])[0, 1], 100 * (m - e)[g].mean(), 100 * (m - e)[g].std(), np.isfinite(d).sum()))
    def cog(name, B, dt, nod, desc, scale=None):
        with rio.open("t.tif", "w", driver="GTiff", width=KW, height=KH, count=len(B), dtype=dt, crs="EPSG:4326", transform=from_origin(RW, RN, .001, .001), nodata=nod, compress="deflate", tiled=True) as s:
            for k, (b, t) in enumerate(zip(B, desc)): s.write(b.astype(dt), k + 1); s.set_band_description(k + 1, t)
            if scale: s.scales = [scale] * len(B)
        rio.shutil.copy("t.tif", o / f"{name}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest"); print("OUT wrote", name, list(desc))
    cog("kiri_slope_cloud_100m_kyushu_nov_apr", [q["p10"], q["p3"], q["tot"]], "uint16", 65535, ["day_low_1030_nov_apr", "day_low_nov_apr", "day_total_nov_apr"], 1e-4); cog("kiri_slope_cloud_100m_kyushu_nov_apr_equal_elevation_difference", [np.where(np.isfinite(d), np.round(np.nan_to_num(d) * 1e4), -32768)], "int16", -32768, ["day_low_nov_apr_minus_local_mean_at_same_elevation"], 1e-4); cog("kiri_slope_cloud_100m_kyushu_nov_apr_quality", [q["kind"]], "uint8", 0, ["1_forest_checked_method_2_other_land_unchecked_3_forest_from_terrain_and_500m_only_4_value_of_the_500m_map"])
    u = np.load(glob.glob("ks/**/s100.npz", recursive=True)[0]); ds = diff100(np.where(u["low"] < 65535, u["low"] * 1e-4, np.nan).astype(np.float32), z, wd.v20("kiri_slope_cloud_500m", "warm"), z5); cog("kiri_slope_cloud_100m_kyushu_may_oct", [u["low"], u["tot"]], "uint16", 65535, ["day_low_may_oct", "day_total_may_oct"], 1e-4); cog("kiri_slope_cloud_100m_kyushu_may_oct_equal_elevation_difference", [np.where(np.isfinite(ds), np.round(np.nan_to_num(ds) * 1e4), -32768)], "int16", -32768, ["day_low_may_oct_minus_local_mean_at_same_elevation"], 1e-4); cog("kiri_slope_cloud_100m_kyushu_may_oct_quality", [u["kind"]], "uint8", 0, ["1_forest_checked_method_2_other_land_3_forest_without_modis_4_value_of_the_500m_map"])
    v = (u["low"] < 65535) & (q["p3"] < 65535); g_ = np.isfinite(ds + d); print("OUT both half-years at 100 m: pixels %d, summer only %d, winter only %d; total winter minus summer mean %.1f sd %.1f points; equal-elevation patterns of the two half-years r %.2f" % (v.sum(), ((u["low"] < 65535) & ~v).sum(), ((q["p3"] < 65535) & ~v).sum(), (q["tot"][v].astype(float) - u["tot"][v]).mean() / 100, (q["tot"][v].astype(float) - u["tot"][v]).std() / 100, np.corrcoef(ds[g_], d[g_])[0, 1]))
    V_ = pd.read_csv(glob.glob("w100-viirs/**/viirs.csv", recursive=True)[0]).assign(half_year="Nov-Apr", ref="VIIRS 13:30").rename(columns={"冬500 m": "winter_500m", "夏500 m": "summer_500m", "夏100 m": "summer_100m_1030", "夏250 m昼すぎ": "summer_250m_1300", "標高": "elevation_only", "新": "new_100m_daytime_mean"}); S_ = pd.read_csv(glob.glob("ks-check/**/summer100.csv", recursive=True)[0]).assign(half_year="May-Oct").rename(columns={"500 m `warm`": "summer_500m", "10:30の100 m": "summer_100m_1030", "昼すぎの250 m": "summer_250m_1300", "標高": "elevation_only", "新": "new_100m_daytime_mean"}); S_["ref"] = S_.ref.replace({"2つの平均": "mean of Landsat 10:30 and VIIRS 13:30"}); C_ = pd.concat([V_, S_]).rename(columns={"ref": "reference", "rel": "reference_reliability", "n": "pixels"}); C_["kept_aside_from_training"] = np.where(C_.half_year == "Nov-Apr", C_.region.isin(wf.HOLD), C_.region.isin(["kuju", "amami", "sobo", "kirishima", "hikosan"])); C_[["half_year", "region", "reference", "pixels", "reference_reliability", "elevation_only", "winter_500m", "summer_500m", "summer_100m_1030", "summer_250m_1300", "new_100m_daytime_mean", "kept_aside_from_training"]].round(3).to_csv(o / "validation_100m_kyushu.csv", index=False)
    from scipy.ndimage import label
    t5 = wd.v20("kiri_slope_cloud_500m_nov_apr_day", "day_total_nov_apr")[i:i + KH // 5, j:j + KW // 5]; x = np.where(q["tot"] < 65535, q["tot"] * 1e-4, np.nan).reshape(KH // 5, 5, KW // 5, 5); nn = np.isfinite(x).sum((1, 3)); g5 = np.where(nn >= 13, np.nansum(x, (1, 3)) / np.maximum(nn, 1), np.nan) - t5; bad = np.nan_to_num(abs(g5)) > .02; lb, c = label(bad, np.ones((3, 3))); print("OUT 500 m pixels where the mean of the 100 m map is more than 2 points from the 500 m map:", int(bad.sum()), "of", int(np.isfinite(g5).sum()), "in", c, "groups; largest groups (size, lat, lon, elevation, gap in points):", [(int((lb == k).sum()), round(RN - (np.nonzero(lb == k)[0].mean() + .5) * .005, 2), round(RW + (np.nonzero(lb == k)[1].mean() + .5) * .005, 2), int(z5[i:i + KH // 5, j:j + KW // 5][lb == k].mean()), round(float(100 * g5[lb == k].mean()), 1)) for k in np.argsort(-np.bincount(lb.ravel())[1:])[:8] + 1] if c else [])
    R = pd.read_csv(glob.glob("w100-final/**/final.csv", recursive=True)[0]); N = {"標高": "elevation_only", "冬500 m": "winter_500m", "夏500 m": "summer_500m", "夏100 m": "summer_100m", "新": "winter_100m"}; EN = {"sefuri": "Sefuri", "unzen": "Unzen-Tara", "osuzu": "Osuzu", "osumi": "Osumi", "koya": "Koya-Gomadan", "karst": "Shikoku Karst"}; T = R[["region", "ref", "n"]].copy(); T["region"] = T.region.map(EN); T["ref"] = T.ref.map({"規則": "Landsat_kiri_rule", "CFMask": "Landsat_CFMask"}); T = T.rename(columns={"ref": "reference", "n": "pixels"})
    for t, u in (("a", "within_2.5km"), ("b", "within_500m_pixel")):
        T[f"{u}_reference_reliability"] = R[f"{t}_rel"].round(3)
        for k, x in N.items(): T[f"{u}_{x}"] = R[f"{t}_{k}"].round(3)
    T.to_csv(o / "validation_100m_nov_apr_new_mountains.csv", index=False); print(T.to_string())


def viirs(year, sat):
    """True-colour images of one VIIRS satellite (about 13:30) over the 15 Kyushu areas, November-April days of one calendar year, when it passes within 250 km."""
    md.AR = {k: wf.AR[k] for k in wf.KY}; md.CUR[0] = sat; S = md.session(); O, T, N = {k: [] for k in md.AR}, {k: [] for k in md.AR}, 0
    for d in [d for d in pd.date_range(f"{year}-01-01", f"{year}-12-31") if d.month in MS and d < pd.Timestamp("2026-12-27")]:
        L, _ = md.track(S, d)
        for k, (_, w, s, e, n) in md.AR.items():
            if not L or md.near(L, (s + n) / 2, (w + e) / 2) > md.MAXD: continue
            p = md.image(S, k, d); N += 1
            if p is None: continue
            c = md.code(p)
            if (c == 255).mean() > .5: continue
            O[k].append(c); T[k].append(f"{d:%Y%m%d}")
        if d.day == 1: print("OUT", f"{d:%Y-%m-%d}", "requests", N, flush=True)
    Path("v").mkdir(exist_ok=True); np.savez_compressed(f"v/{sat}_{year}.npz", **{f"a_{k}": np.array(v, np.uint8) for k, v in O.items() if v}, **{f"d_{k}": np.array(v) for k, v in T.items() if v}); print("OUT done", sat, year, "requests", N, "scenes per area", {k: len(v) for k, v in T.items()})


def vcheck():
    """The Kyushu 100 m map against VIIRS at about 13:30 (never used for it): differences from the ~2.5 km mean."""
    import holdout12 as h, rasterio as rio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    md.AR = wf.AR; rng = np.random.default_rng(0); q0 = np.load(glob.glob("ko/**/k100.npz", recursive=True)[0]); N1 = np.where(q0["p3"] < 65535, q0["p3"] * 1e-4, np.nan).astype(np.float32); R = []; cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    def ref(key):
        F, D = [], []; c, r, _, _ = md.win(key); H, W, tr = f.grid(key)
        for sat in ("npp", "j01", "j02"):
            A, T = [], []
            for x in sorted(glob.glob(f"v/**/{sat}_*.npz", recursive=True)):
                q = np.load(x)
                if f"a_{key}" in q.files: A.append(q[f"a_{key}"]); T += q[f"d_{key}"].astype(str).tolist()
            A = np.concatenate(A); T = pd.to_datetime(T); odd = np.asarray(T.year + (T.month >= 8)) % 2 == 1; o = []
            for sel, need in ((np.ones(len(T), bool), 4), (odd, 2), (~odd, 2)):
                k, _, n, _ = wf.freq(A, T, sel, need); k = md.dephase(k, r, c); z = np.full((H, W), np.nan, np.float32); reproject(k, z, src_transform=from_origin(-180 + c * md.G, 90 - r * md.G, md.G, md.G), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); o.append(z); D.append(float(np.nanmedian(n))) if len(o) == 1 else None
            F.append(o)
        w = np.array(D); out = []
        for t in range(3): a = np.stack([x[t] for x in F]); k = np.isfinite(a) * w[:, None, None]; out.append(np.where(k.sum(0) > 0, np.nansum(np.nan_to_num(a) * k, 0) / np.maximum(k.sum(0), 1e-9), np.nan).astype(np.float32))
        return out, D
    for key in wf.KY:
        q, X, Y, m, _ = load(key, False); (L, A, B), days = ref(key); _, w, s, e, n = wf.AR[key]; i, j = int(round((RN - n) / .001)), int(round((w - RW) / .001)); c = np.s_[i:i + m.shape[0], j:j + m.shape[1]]; P = {"標高": X["g_z"].astype(np.float32), "冬500 m": Y["p3"], "夏500 m": Y["warm"], "夏100 m": Y["s100"], "夏250 m昼すぎ": noon(key), "新": N1[c]}; o = m & (q0["kind"][c] == 1) & np.isfinite(L + A + B + sum(P.values())); dv = lambda x: x - f.box(x, o); l, a, b = dv(L), dv(A), dv(B); Z = {k: dv(x) for k, x in P.items()}; w_ = o & np.isfinite(l + a + b + sum(Z.values())); g = max(cc(a[w_], b[w_]), 1e-3); R.append(dict(region=key, n=int(w_.sum()), days=sum(days), freq=float(np.nanmean(L[w_])), rel=2 * g / (1 + g), **{k: cc(x[w_], l[w_]) for k, x in Z.items()})); print("OUT", key, {k: round(v, 3) if isinstance(v, float) else v for k, v in R[-1].items()}, flush=True)
    R = pd.DataFrame(R); K = ("標高", "冬500 m", "夏500 m", "夏100 m", "夏250 m昼すぎ", "新"); F_ = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、{x[3]}/{x[4]}"; pool = lambda d, k: float(np.average(d[k] / np.sqrt(d.rel), weights=d.rel)); hold = R.region.isin(wf.HOLD); o = ["# 九州の冬の100 m版：昼すぎのVIIRSでの確かめ", "", "手順：docs/WINTER100_PLAN.md の「追加の確かめ」（計算前に固定）。周囲約2.5 kmとの差の相関。", "", "|山域|画素|日数|" + "|".join(K) + "|VIIRSの信頼度|", "|---|---:|---:|" + "---:|" * 7] + [f"|{wf.AR[r.region][0]}{'（取り置き）' if r.region in wf.HOLD else ''}|{r.n:,}|{r.days:.0f}|" + "|".join(f"{r[k]:.3f}" for k in K) + f"|{r.rel:.2f}|" for _, r in R.iterrows()] + ["|**平均**|||" + "|".join(f"{R[k].mean():.3f}" for k in K) + f"|{R.rel.mean():.2f}|", "|雑音を補正|||" + "|".join(f"{pool(R, k):.2f}" for k in K) + "||", "|取り置きの4山域の平均|||" + "|".join(f"{R[hold][k].mean():.3f}" for k in K) + f"|{R[hold].rel.mean():.2f}|", ""]  # noqa: E731
    B_ = {k: h.boot((R["新"] - R[k]).to_numpy(), rng) for k in K[:-1]}; o += [f"- 新 − {k}：{F_(x)}" for k, x in B_.items()] + ["", f"→ **{'満たす：朝に学習した細かい模様は、昼すぎにも当てはまる' if B_['冬500 m'][1] > 0 else '満たさない：10:30以外では確かめられない'}**"]; Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/viirs.csv", index=False); Path("res/README_viirs.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def noon(key):
    """The published 250 m early-afternoon map (May-October) on the 100 m grid of an area."""
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, W, tr = f.grid(key); o = np.full((H, W), np.nan, np.float32)
    with rio.open(glob.glob("z20/**/kiri_slope_cloud_250m_early_afternoon.tif", recursive=True)[0]) as s: reproject(rio.band(s, 1), o, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=s.nodata, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return o * 1e-4


def summer(key, land=None):
    """May-October daytime mean and total at 100 m: ~2.5 km mean of the 500 m map plus 0.40 and 0.44 times the fine differences of the 10:30 and early-afternoon maps."""
    import winter_dry as wd
    if not hasattr(summer, "p"): summer.p = (wd.v20("kiri_slope_cloud_500m", "warm"), wd.v20("kiri_slope_cloud_500m_total_estimate", "total_low_cloud_estimate"))
    B, a, b = [bil(x, key) for x in summer.p], summer100(key), noon(key); m = np.isfinite(a + b + B[0] + B[1]) & (True if land is None else land); d = .40 * (a - f.box(a, m)) + .44 * (b - f.box(b, m)); out = [np.where(m & np.isfinite(d), np.clip(f.box(x, m) + d, 0, 1), np.nan).astype(np.float32) for x in B]; return out, B, a, b


def ksummer():
    """The same region for May-October; where a fine map has no value the 500 m value is kept (kind 4)."""
    import rasterio as rio
    f.RG["x"] = ("x", RW, RS, RE, RN); q = np.load(glob.glob("ko/**/k100.npz", recursive=True)[0]); land = q["dry"]; (low, tot), B, a, b = summer("x", land)
    with rio.open(glob.glob("z20/**/kiri_slope_cloud_100m_quality.tif", recursive=True)[0]) as s: k = s.read(1, window=rio.windows.from_bounds(RW, RS, RE, RN, s.transform).round_offsets().round_lengths())
    fine = np.isfinite(low); rest = land & ~fine & np.isfinite(B[0] + B[1]); kind = np.where(fine, k, np.where(rest, 4, 0)).astype(np.uint8); low, tot = np.where(rest, B[0], low), np.where(rest, B[1], tot); Path("ks").mkdir(exist_ok=True); np.savez_compressed("ks/s100.npz", kind=kind, z=q["z"], **{n: np.where(np.isfinite(v), np.round(np.nan_to_num(v) * 1e4), 65535).astype(np.uint16) for n, v in (("low", low), ("tot", tot))}); print("OUT summer kinds", np.bincount(kind.ravel(), minlength=5).tolist(), "sd of the fine difference %.2f points" % (100 * np.nanstd((.40 * (a - f.box(a, fine)) + .44 * (b - f.box(b, fine)))[fine])), "mean low %.1f total %.1f" % (100 * np.nanmean(low), 100 * np.nanmean(tot)))


def vsummer():
    """The May-October daytime 100 m map against Landsat (10:30), VIIRS (13:30) and their mean in seven Kyushu areas."""
    import holdout12 as h, modis250_pm as pm
    f.RG.update(md.AR); rng = np.random.default_rng(0); q0 = np.load(glob.glob("ks/**/s100.npz", recursive=True)[0]); N1 = np.where(q0["low"] < 65535, q0["low"] * 1e-4, np.nan).astype(np.float32); R = []; cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    for key in ("yakushima", "kyushu", "sobo", "kirishima", "hikosan", "kuju", "amami"):
        q = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); (V, Va, Vb), nv = pm.viirs(key); (_, _), B, a, b = summer(key); _, w, s, e, n = f.RG[key]; i, j = int(round((RN - n) / .001)), int(round((w - RW) / .001)); H, W, _ = f.grid(key); c = np.s_[i:i + H, j:j + W]; P = {"標高": q["t_z"].astype(np.float32), "500 m `warm`": B[0], "10:30の100 m": a, "昼すぎの250 m": b, "新": N1[c]}; o = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & (q["t_z"] > 100) & (q0["kind"][c] == 1) & np.isfinite(q["ls"] + q["ls_a"] + q["ls_b"] + V + Va + Vb + sum(P.values())); dv = lambda x: x - f.box(x, o); T = {"Landsat 10:30": (q["ls"], q["ls_a"], q["ls_b"]), "VIIRS 13:30": (V, Va, Vb)}; T["2つの平均"] = tuple((x + y) / 2 for x, y in zip(*T.values())); Z = {k: dv(x) for k, x in P.items()}  # noqa: E731
        for t, L in T.items(): l, a_, b_ = (dv(x) for x in L); w_ = o & np.isfinite(l + a_ + b_ + sum(Z.values())); g = max(cc(a_[w_], b_[w_]), 1e-3); R.append(dict(region=key, ref=t, n=int(w_.sum()), rel=2 * g / (1 + g), **{k: cc(x[w_], l[w_]) for k, x in Z.items()}))
        print("OUT", key, {k: round(v, 3) if isinstance(v, float) else v for k, v in R[-1].items()}, flush=True)
    R = pd.DataFrame(R); K = list(P); F_ = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、{x[3]}/{x[4]}"; o = ["# 九州の5〜10月の昼の100 m版：確かめ", "", "手順：docs/WINTER100_PLAN.md の「夏の昼も同じ100 mで」（計算前に固定）。周囲約2.5 kmとの差の相関。", ""]  # noqa: E731
    for t, d in R.groupby("ref", sort=False): d = d.reset_index(drop=True); o += [f"## 正解：{t}", "", "|山域|画素|" + "|".join(K) + "|信頼度|", "|---|---:|" + "---:|" * 6] + [f"|{f.RG[r.region][0]}|{r.n:,}|" + "|".join(f"{r[k]:.3f}" for k in K) + f"|{r.rel:.2f}|" for _, r in d.iterrows()] + ["|**平均**||" + "|".join(f"{d[k].mean():.3f}" for k in K) + f"|{d.rel.mean():.2f}|", "|雑音を補正||" + "|".join(f"{np.average(d[k] / np.sqrt(d.rel), weights=d.rel):.2f}" for k in K) + "||", ""]; B_ = {k: h.boot((d["新"] - d[k]).to_numpy(), rng) for k in K[:-1]}; o += [f"- 新 − {k}：{F_(x)}" for k, x in B_.items()] + [""]
    o += [f"→ **{'条件を満たす。V2.1に入れる' if B_[K[1]][1] > 0 else '条件を満たさない。入れない'}**"]; Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/summer100.csv", index=False); Path("res/README_summer.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
