"""Japan-wide 100 m daytime low-cloud map (docs/FINE_JAPAN_PLAN.md). train | tiles K N | newregion KEY | merge"""
import sys, glob, os, json, shutil, subprocess
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, slope_japan as sj
NEW = {"tanzawa": ("丹沢", 139.0, 35.35, 139.35, 35.6), "yatsugatake": ("八ヶ岳", 138.2, 35.85, 138.5, 36.15), "hikosan": ("英彦山", 130.8, 33.35, 131.1, 33.6), "hachimantai": ("八幡平・岩手山", 140.7, 39.75, 141.05, 40.05)}
DEV = list(f.RG); f.RG.update(NEW); D = .001; NR, NC = 22000, 25000; W, N = 122.0, 46.0
HMF = lambda: glob.glob("rel/**/kiri_slope_cloud_v0_japan_500m.tif", recursive=True)[0]  # noqa: E731


def hima(key, band):
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, Wd, tr = f.grid(key); p = np.full((H, Wd), np.nan, np.float32)
    with rio.open(HMF()) as s: reproject(rio.band(s, list(s.descriptions).index(band) + 1), p, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return p * 1e-4


def feats(g, s2c, p, m):
    """Feature dict (terrain from GLO-30, S2 and Himawari deviations from the ~2.5 km mean inside mask m)."""
    d = {k: v for k, v in g.items() if k.startswith("g_")}; d["gz"] = g["g_z"] - f.box(g["g_z"], m); d["hm"] = p - f.box(p, m)
    if s2c is not None:
        b = f.box(s2c, m); d["sc"], d["sc3"], d["sc7"] = s2c - b, f.box(s2c, m, (3, 3)) - b, f.box(s2c, m, (7, 7)) - b
    return d


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor as G
    rng = np.random.default_rng(0); X = []
    for key in DEV:
        q, g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]), dict(np.load(glob.glob(f"g/**/g_{key}.npz", recursive=True)[0])); p = hima(key, "warm_1030"); m = (q["tree"] >= .8) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(q["ls"] + p + g["s2c"]) & (g["g_z"] > 100)
        d = feats(g, g["s2c"], p, m); d["ls"] = q["ls"] - f.box(q["ls"], m); i, j = np.nonzero(m & np.isfinite(d["ls"] + d["hm"])); k = rng.permutation(len(i))[:90_000]; X.append(pd.DataFrame({a: b[i[k], j[k]] for a, b in d.items()}))
    X = pd.concat(X, ignore_index=True); T = [c for c in X if c.startswith("g_")] + ["gz", "hm"]; S = T + ["sc", "sc3", "sc7"]; new = lambda: G(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0)  # noqa: E731
    Path("model").mkdir(exist_ok=True); joblib.dump(dict(T=T, S=S, mT=new().fit(X[T].to_numpy(np.float32), X.ls), mS=new().fit(X[S].to_numpy(np.float32), X.ls)), "model/m.joblib"); print("OUT trained on", len(X), "rows, features", S)


def s2cog(key, cache):
    import mgrs, rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, Wd, tr = f.grid(key); _, w, s, e, n = f.RG[key]; M = mgrs.MGRS(); S, C = np.zeros((H, Wd), np.float32), np.zeros((H, Wd), np.float32)
    for t in sorted({M.toMGRS(a, b, MGRSPrecision=0) for a in np.linspace(s, n, 13) for b in np.linspace(w, e, 13)}):
        if t not in cache:
            if len(cache) > 6: k = next(iter(cache)); shutil.rmtree(f"dl/{k}", ignore_errors=True); cache.pop(k)
            for _ in range(3):
                if subprocess.run(["gh", "run", "download", "50450289907", "-n", f"jp-cog-{t}", "-D", f"dl/{t}"], capture_output=True).returncode == 0: break
            cache[t] = (glob.glob(f"dl/{t}/*_s2cloud_20m.tif") or [None])[0]
        if cache[t] is None: continue
        with rio.open(cache[t]) as r:
            ds = [x or "" for x in r.descriptions]; g = []
            for b in ("cloud_JJA", "cloud_SON"): q = np.full((H, Wd), np.nan, np.float32); reproject(rio.band(r, ds.index(b) + 1), q, src_nodata=65535, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average); g.append(q * 1e-4)
        v = (g[0] + g[1]) / 2; k = np.isfinite(v); S[k] += v[k]; C[k] += 1
    return np.where(C > 0, S / np.maximum(C, 1), np.nan)


def water(key):
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, Wd, tr = f.grid(key); _, w, s, e, n = f.RG[key]; o = np.zeros((H, Wd), np.float32)
    for a in range(int(s // 3) * 3, int(np.ceil(n)), 3):
        for b in range(int(w // 3) * 3, int(np.ceil(e)), 3):
            if a + 3 <= s or b + 3 <= w or a >= n or b >= e: continue
            try: r = rio.open(f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{a:02d}E{b:03d}_Map.tif")
            except rio.errors.RasterioIOError: continue
            with r: wi = r.window(max(w, b), max(s, a), min(e, b + 3), min(n, a + 3)).round_offsets().round_lengths(); q = r.read(1, window=wi); t = np.zeros((2, H, Wd), np.float32); [reproject((q == c).astype(np.float32), t[i], src_transform=r.window_transform(wi), src_crs=r.crs, dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average) for i, c in enumerate((80, 10))]; o = np.maximum(o, t[0]); water.tree = t[1] if not hasattr(water, "tree") or water.tree is None else np.maximum(water.tree, t[1])
    return o


def tiles(k, n):
    import joblib
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); M = joblib.load("model/m.joblib"); q = np.load("p/px.npz"); la, lo = np.floor(sj.latc(q["i"]) * 2) / 2, np.floor(sj.lonc(q["j"]) * 2) / 2; h = q["z"] >= 200
    T = pd.DataFrame(dict(a=la[h], o=lo[h])).value_counts().reset_index(name="n"); T = T[T.n >= 5].sort_values(["a", "o"]); L = np.array_split(T[["a", "o"]].to_numpy(), n)[k]; print("OUT sub-tiles in Japan", len(T), "here", len(L)); cache, P = {}, 30; Path("t").mkdir(exist_ok=True)
    for a, o in L:
        f.RG["x"] = ("x", round(o - P * D, 3), round(a - P * D, 3), round(o + .5 + P * D, 3), round(a + .5 + P * D, 3)); z, mg = f.glo30("x"); g = {"g_" + a_: b for a_, b in f.terrain(z, mg, a).items()}; del z; water.tree = None; wt = water("x"); tree = water.tree if water.tree is not None else np.zeros_like(wt)
        p, pw = hima("x", "warm_1030"), hima("x", "warm"); land = (g["g_z"] > 0) & np.isfinite(p + pw) & (wt < .5); s2c = s2cog("x", cache); m = land & (tree >= .8) & np.isfinite(s2c); out = np.full((4, *land.shape), np.nan, np.float32)
        for mk, use, c, mod in ((land, land & ~m, M["T"], M["mT"]), (m, m, M["S"], M["mS"])):
            if not use.any(): continue
            d = feats(g, s2c if mod is M["mS"] else None, p, mk); v = mod.predict(np.stack([d[x][use] for x in c], 1).astype(np.float32)); ok = np.isfinite(d["hm"][use]); v = np.where(ok, v, np.nan)
            out[0][use] = np.clip(f.box(p, mk)[use] + v, 0, 1); out[1][use] = np.clip(f.box(pw, mk)[use] + v, 0, 1); out[2][use] = v
        out[3] = np.where(m, 1, np.where(land, 2, 0)); c = slice(P, -P); np.savez_compressed(f"t/t_{a:.1f}_{o:.1f}.npz", o=out[:, c, c], z=g["g_z"][c, c], a=a, lo=o); print("OUT", a, o, "land", int(land[c, c].sum()), "tree %.2f" % (m[c, c].sum() / max(land[c, c].sum(), 1)), "fine sd %.4f" % np.nanstd(out[2][c, c]), flush=True)


def merge():
    import rasterio as rio, rasterio.shutil, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: F401
    from matplotlib import font_manager as fm
    from rasterio.transform import from_origin
    def big(name, dt, fill): a = np.memmap(f"{name}.dat", dt, "w+", shape=(NR, NC)); a[:] = fill; return a          # on disk: 0.5-1 GB each
    A = {k: big(k, np.uint16, 65535) for k in ("c10", "cw")}; Z = big("z", np.uint16, 0); Q = big("q", np.uint8, 0); fs = []
    for x in glob.glob("t/**/t_*.npz", recursive=True):
        q = np.load(x); i, j = int(round((N - float(q["a"]) - .5) / D)), int(round((float(q["lo"]) - W) / D)); s = (slice(i, i + 500), slice(j, j + 500)); o = q["o"]
        for k, b in (("c10", 0), ("cw", 1)): A[k][s] = np.where(np.isfinite(o[b]), np.round(np.nan_to_num(o[b]) * 1e4), 65535)
        fs.append(o[2][np.isfinite(o[2]) & (q["z"] >= 200)]); Q[s] = np.where(np.isfinite(o[0]), o[3], 0); Z[s] = np.clip(np.round(q["z"]), 0, 9999)
    print("OUT pixels", int((Q > 0).sum()), "tree %.2f" % ((Q == 1).sum() / (Q > 0).sum())); tr = from_origin(W, N, D, D); DF = {}
    for k in A:                                                              # equal-elevation difference: profiles from 500 m means, applied to 100 m pixels
        f5, z5 = np.full((NR // 5, NC // 5), np.nan, np.float32), np.zeros((NR // 5, NC // 5), np.float32)
        for r in range(0, NR, 500):
            a = A[k][r:r + 500]; v = (a < 65535) & (Z[r:r + 500] >= 200); q = lambda x: x.reshape(100, 5, NC // 5, 5).sum((1, 3)); n = q(v.astype(np.float32)); s = slice(r // 5, r // 5 + 100); f5[s] = np.where(n >= 13, q(np.where(v, a, 0).astype(np.float32)) / np.maximum(n, 1), np.nan); z5[s] = q(np.where(v, Z[r:r + 500], 0).astype(np.float32)) / np.maximum(n, 1)
        o, w = np.zeros((NR, NC), np.float32), np.zeros((NR, NC), np.float32); Hh = 150; b5 = np.floor(z5 / 100).astype(int)
        for ci in range(0, NR // 5 + 1, 100):
            for cj in range(0, NC // 5 + 1, 100):
                i0, i1, j0, j1 = max(ci - Hh, 0), min(ci + Hh, NR // 5), max(cj - Hh, 0), min(cj + Hh, NC // 5); vv = np.isfinite(f5[i0:i1, j0:j1])
                if vv.sum() < 150: continue
                I, J = np.nonzero(vv); wg = (1 - abs(I + i0 + .5 - ci) / Hh) * (1 - abs(J + j0 + .5 - cj) / Hh); zz, ff, bb = z5[i0:i1, j0:j1][vv], f5[i0:i1, j0:j1][vv], b5[i0:i1, j0:j1][vv]; c = np.bincount(bb); sw = np.maximum(np.bincount(bb, wg), 1e-9); ks = np.flatnonzero(c >= 15)
                if len(ks) < 2: continue
                s = (slice(max(ci * 5 - 500, 0), min(ci * 5 + 500, NR)), slice(max(cj * 5 - 500, 0), min(cj * 5 + 500, NC))); v = (A[k][s] < 65535) & (Z[s] >= 200); I, J = np.nonzero(v); h = (1 - abs(I + s[0].start + .5 - ci * 5) / 500) * (1 - abs(J + s[1].start + .5 - cj * 5) / 500); o[s][v] += h * np.interp(Z[s][v], (np.bincount(bb, wg * zz) / sw)[ks], (np.bincount(bb, wg * ff) / sw)[ks]); w[s][v] += h
        g = (w > 0) & (A[k] < 65535); d = big("d" + k, np.int16, -32768); d[g] = np.clip(np.round(A[k][g] - o[g] / w[g]), -32000, 32000); DF[k] = d; del o, w, g
    Path("out").mkdir(exist_ok=True)
    def cog(name, B, nod, desc, scale):
        with rio.open("t.tif", "w", driver="GTiff", width=NC, height=NR, count=len(B), dtype=B[0].dtype.name, crs="EPSG:4326", transform=tr, nodata=nod, compress="deflate", tiled=True, BIGTIFF="YES") as s:
            for k, (b, t) in enumerate(zip(B, desc)): s.write(b, k + 1); s.set_band_description(k + 1, t)
            if scale: s.scales = [scale] * len(B)
        rio.shutil.copy("t.tif", f"out/{name}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest", BIGTIFF="IF_SAFER"); os.remove("t.tif")
    cog("kiri_slope_cloud_v1_japan_100m", [A["c10"], A["cw"]], 65535, ["warm_1030", "warm_daytime_assuming_1030_fine_pattern"], 1e-4); cog("kiri_slope_cloud_v1_equal_elevation_difference_100m", [DF["c10"], DF["cw"]], -32768, ["warm_1030", "warm_daytime"], 1e-4); cog("kiri_slope_cloud_v1_quality_100m", [Q], 0, ["1_forest_checked_method_2_other_land_unchecked"], None)
    # ---- lock-box check on four mountains never used in development
    rc = lambda x, y: float(np.corrcoef(x, y)[0, 1]); md = ["# 全国100 m版：最終確認", "", "手順：docs/FINE_JAPAN_PLAN.md", "", f"画素 {int((Q > 0).sum()):,}（森林 {100 * (Q == 1).sum() / (Q > 0).sum():.0f}%）", "", "## 開発で使っていない山のLandsatとの一致（周囲2.5 kmとの差、森林）", "", "|山域|画素|標高だけ|ひまわり500 m|**100 m版**|Landsat信頼性|雑音補正|500 m内の差：相関|同 雑音補正|500 m内の実際の差のSD（pp）|", "|---|" + "---:|" * 9]; Rr = []; keep = {}  # noqa: E731
    for key, (nm, w, s, e, n) in NEW.items():
        q = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); H, Wd, _ = f.grid(key); i, j = int(round((N - n) / D)), int(round((w - W) / D)); s_ = (slice(i, i + H), slice(j, j + Wd)); a = np.where(A["c10"][s_] < 65535, A["c10"][s_] * 1e-4, np.nan); p = hima(key, "warm_1030"); m = (Q[s_] == 1) & (q["ls_clr"] < .08) & (q["s2_clr"] < .08) & np.isfinite(a + p + q["ls_a"] + q["ls_b"] + q["ls"]) & (Z[s_] > 100); dv = {k: x - f.box(x, m) for k, x in dict(a=a, p=p, z=Z[s_].astype(float), l=q["ls"], la=q["ls_a"], lb=q["ls_b"]).items()}; d5 = {k: x - f.cell(x, m) for k, x in dict(a=a, l=q["ls"], la=q["ls_a"], lb=q["ls_b"]).items()}; g = m & np.isfinite(dv["l"] + d5["l"]); r = [rc(dv[k][g], dv["l"][g]) for k in "zpa"]; c = max(rc(dv["la"][g], dv["lb"][g]), 1e-3); rel = 2 * c / (1 + c); c5 = max(rc(d5["la"][g], d5["lb"][g]), 1e-3); r5 = 2 * c5 / (1 + c5); r += [rel, r[2] / rel ** .5, rc(d5["a"][g], d5["l"][g])]; r += [r[5] / r5 ** .5, 100 * d5["l"][g].std() * r5 ** .5]; Rr.append(r); md.append(f"|{nm}|{int(g.sum()):,}|" + "|".join(f"{v:.2f}" for v in r) + "|"); keep[key] = (dv, g, q["t_z"])
    R = np.array(Rr); win = int((R[:, 2] > R[:, :2].max(1)).sum()); md += ["|**平均**||" + "|".join(f"{v:.2f}" for v in R.mean(0)) + "|", "", f"標高・ひまわりの両方を上回った山 {win}/4、雑音補正の平均 {R[:, 4].mean():.2f} → {'合格' if win >= 3 and R[:, 4].mean() >= .7 else '不合格'}", "", "## 時刻が違っても細かい差は似るか（ひまわり500 m、2.5 km平均との差、標高200 m以上）", ""]
    with rio.open(HMF()) as s: L = {}; ds = list(s.descriptions); [L.update({h: np.where((x := s.read(ds.index("warm_" + h) + 1)) < 65535, x * 1e-4, np.nan)}) for h in ("0800", "1030", "1200", "1500")]
    q = np.load("p/px.npz"); hl = np.zeros((4400, 5000), bool); hl[q["i"], q["j"]] = q["z"] >= 200; m = hl & np.isfinite(sum(L.values())); dv = {h: x - f.box(x, m, (5, 5)) for h, x in L.items()}; m &= np.isfinite(sum(dv.values())); md.append("10:30との相関：" + "、".join(f"{h[:2]}:{h[2:]} {rc(dv['1030'][m], dv[h][m]):.2f}" for h in ("0800", "1200", "1500")))
    v = (A["c10"] < 65535) & (Z >= 200); a = A["c10"][v] * 1e-4; md += ["", f"200 m以上の平均 {100 * a.mean():.1f}%、SD {100 * a.std():.1f} pp。細かい差のSD {100 * np.concatenate(fs).std():.1f} pp。同じ標高での差のSD {100 * (DF['c10'][DF['c10'] > -32768] * 1e-4).std():.1f} pp"]
    for x in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in x: fm.fontManager.addfont(x); plt.rcParams["font.family"] = "Noto Sans CJK JP"
    Path("res").mkdir(exist_ok=True); (Path("res") / "README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print(json.dumps({x.name: x.stat().st_size for x in Path("out").iterdir()}))
    Zs = {"屋久島": (130.36, 130.68, 30.22, 30.47), "石鎚": (133.0, 133.3, 33.65, 33.9), "北アルプス（槍・穂高）": (137.5, 137.8, 36.2, 36.45), "丹沢": (139.0, 139.35, 35.35, 35.6)}; fg, ax = plt.subplots(3, 4, figsize=(22, 15), dpi=100); p5 = {}
    with rio.open(HMF()) as s: p5 = s.read(ds.index("warm_1030") + 1)
    for c, (t, (w0, e0, s0, n0)) in enumerate(Zs.items()):
        i0, i1, j0, j1 = (int(round(x)) for x in ((N - n0) / D, (N - s0) / D, (w0 - W) / D, (e0 - W) / D)); s_ = (slice(i0, i1), slice(j0, j1)); a = np.where(A["c10"][s_] < 65535, A["c10"][s_] * .01, np.nan); h = p5[i0 // 5:i1 // 5, j0 // 5:j1 // 5]; h = np.where(h < 65535, h * .01, np.nan); dd = np.where(DF["c10"][s_] > -32768, DF["c10"][s_] * .01, np.nan); lim = np.nanpercentile(a, [2, 98])
        for r, (x, cm, l, kw) in enumerate(((h, "viridis", "前回 500 m（%）", dict(vmin=lim[0], vmax=lim[1])), (a, "viridis", "今回 100 m（%）", dict(vmin=lim[0], vmax=lim[1])), (dd, "RdBu", "同じ標高との差 100 m（ポイント）", dict(vmin=-6, vmax=6)))):
            y = ax[r, c]; im = y.imshow(x, extent=(w0, e0, s0, n0), cmap=cm, interpolation="nearest", **kw); y.contour(np.linspace(w0, e0, j1 - j0), np.linspace(n0, s0, i1 - i0), Z[s_], levels=range(400, 3200, 400), colors="k", linewidths=.35); y.set_aspect(1 / np.cos(np.radians(s0))); y.set_title(f"{t}：{l}", fontsize=12); y.tick_params(labelsize=7); fg.colorbar(im, ax=y, shrink=.7)
    fg.tight_layout(); fg.savefig("res/japan100.png")


if __name__ == "__main__":
    c = sys.argv[1]; train() if c == "train" else merge() if c == "merge" else f.extract(sys.argv[2]) if c == "newregion" else tiles(int(sys.argv[2]), int(sys.argv[3]))
