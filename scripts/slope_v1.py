"""Slope cloud 1.0: Himawari-8 and -9, 2020-08 to 2026-11 (docs/SLOPE_V1_PLAN.md). probe | extract MONTH | stats K | merge"""
import sys, glob, re, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sat_contact as sc, slope_japan as sj, hima500 as hm
from concurrent.futures import ThreadPoolExecutor
B = {8: "https://noaa-himawari8.s3.amazonaws.com", 9: "https://noaa-himawari9.s3.amazonaws.com"}
NCH = sj.NCH


def one(t, *a):
    """Primary satellite first, the other one as a backup. Returns codes, high-cloud flag and the satellite number."""
    order = (8, 9) if t < datetime(2022, 12, 13, tzinfo=timezone.utc) else (9, 8); err = None
    for s in order:
        sc.H9 = B[s]
        try: return (*sj.one(t, *a), s)
        except IOError as e: err = err or e
    raise err


def probe():
    import h5py, fsspec
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); q = np.load("p/px.npz"); zz = np.zeros((sj.NR, sj.NC), np.float32); zz[q["i"], q["j"]] = q["z"]; sc.H9 = B[8]
    for d in ("2020/08/15", "2021/02/15", "2021/08/15"):
        k = [x for x in sc.s3_keys(f"AHI-L2-FLDK-Clouds/{d}/0300/") if "CHGT" in x or "CLOUD_HEIGHT" in x]
        with fsspec.filesystem("http").open(f"{B[8]}/{k[0]}") as fh, h5py.File(fh) as f: v = [x for x in f if "hght" in x.lower() or "height" in x.lower()]; h = np.asarray(f[v[0]][1000:1400, 2400:2900], float); print("OUT", d, k[0].split("/")[-1][:40], {x: f[x].shape for x in v}, dict(f[v[0]].attrs).get("units"), "valid share %.2f median %.0f max %.0f" % ((h >= 0).mean(), np.median(h[h >= 0]), h.max()))
    X = {}
    for b, (w, e, s, n) in {"Kagoshima": (130, 132, 31, 33), "Hokkaido": (140, 143, 41.4, 43.4)}.items(): j, i = np.meshgrid(np.arange(int(round((w - sj.W) / sj.D)), int(round((e - sj.W) / sj.D))), np.arange(int(round((sj.N - n) / sj.D)), int(round((sj.N - s) / sj.D)))); X[b] = (i, j)
    i, j = (np.concatenate([v[k].ravel() for v in X.values()]) for k in (0, 1)); z = zz[i, j]; la, lo = sj.latc(i), sj.lonc(j); R, C = sj.nav(la, lo, z); A = []
    for t in sj.times("2020-10")[:72]:
        try: a, h, s = one(t, R, C, la, lo, z, tmp)
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100]); continue  # noqa: BLE001
        A.append((a, h, s))
    a, h = np.array([x[0] for x in A]), np.array([x[1] for x in A]); k = 0; print("OUT satellites", {x[2] for x in A}, "images", len(A), "high cloud %.2f" % h.mean())
    for b, (ii, _) in X.items(): n = ii.size; q_ = a[:, k:k + n]; zq = z[k:k + n]; k += n; print("OUT", b); hm.coast(np.where(q_ == 253, 255, q_).reshape(-1, *ii.shape), zq.reshape(ii.shape))
    t = datetime(2025, 10, 20, 3, tzinfo=timezone.utc); print("OUT backup test", one(t, R, C, la, lo, z, tmp)[2])


def extract(month):
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"]; R, C = sj.nav(la, lo, z); ds = sj.zarr(); A, H, T, V, S = [], [], [], [], []; ts = sj.times(month)
    for t in ts:
        try:
            with ThreadPoolExecutor(2) as ex: f = ex.submit(sj.wind, ds, t); a, h, s = one(t, R, C, la, lo, z, tmp); v = f.result()
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        A.append(a); H.append(np.packbits(h)); T.append(t.isoformat()); V.append(v); S.append(s)
    A = np.array(A); H = np.unpackbits(np.array(H), axis=1)[:, :len(z)]; Path("o").mkdir(exist_ok=True)
    for c, k in enumerate(np.array_split(np.arange(len(z)), NCH)): np.savez_compressed(f"o/c{c}_{month}.npz", a=A[:, k], h=np.packbits(H[:, k], axis=1))
    np.savez_compressed(f"o/m_{month}.npz", t=np.array(T), v=np.array(V), s=np.array(S)); print("OUT", month, len(T), "of", len(ts), "satellites", np.unique(S, return_counts=True), "missing %.2f snow %.2f high %.2f wind ok %.2f" % ((A == 255).mean(), (A == 253).mean(), H.mean(), np.isfinite(np.array(V)).mean()))


def stats(k):
    from scipy.ndimage import map_coordinates
    q = np.load("p/px.npz"); ix = np.array_split(np.arange(len(q["z"])), NCH)[k]; la, lo = sj.latc(q["i"][ix]), sj.lonc(q["j"][ix]); P = len(ix); F = {}
    for f in sorted(glob.glob(f"o/**/c{k}_*.npz", recursive=True), key=lambda x: "/old/" in x, reverse=True): F[re.search(r"(\d{4}-\d\d)\.npz", f)[1]] = f            # new months replace old ones
    F = [F[m] for m in sorted(F)]; M = [np.load(re.sub(r"c\d+_", "m_", f)) for f in F]; a = np.concatenate([np.load(f)["a"] for f in F]); hi = np.concatenate([np.unpackbits(np.load(f)["h"], axis=1)[:, :P] for f in F]).astype(bool)
    t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); V = np.concatenate([m["v"] for m in M]); sat = np.concatenate([m["s"] if "s" in m.files else np.full(len(m["t"]), 9) for m in M]); hod = np.asarray(t.hour); j = t + pd.Timedelta(hours=9); mon = np.asarray(j.month); half = np.asarray((j.tz_convert(None) - pd.Timestamp("2020-08-01")).days // 10 % 2).astype(bool); assert len(t) == len(a) == len(sat); HO = [23, 1, 3, 6]; warm = (5, 6, 7, 8, 9, 10)
    def cls(sel): y = np.full(a.shape, 255, np.uint8); [np.copyto(y, sj.classify(a, hi, hod, mon, sel & (sat == s)), where=(sel & (sat == s))[:, None]) for s in (8, 9)]; return y
    def tab(y, f): return np.stack([np.stack([f(y[(mon == m) & (hod == h)]).sum(0) for h in HO]) for m in range(1, 13)]).astype(np.float32)
    low, val, hid, sno = (lambda x: x == 1), (lambda x: x < 255), (lambda x: x == 2), (lambda x: x == 3)
    def mean(K, Q, ms, hs=(0, 1, 2, 3), need=30): k_, n_ = K[[m - 1 for m in ms]][:, list(hs)].sum(1), Q[[m - 1 for m in ms]][:, list(hs)].sum(1); return np.where((n_ >= need).all(0), (k_ / np.maximum(n_, 1)).mean(0), np.nan)
    y = cls(np.ones(len(t), bool)); K, Q, Hh, Sn = (tab(y, f) for f in (low, val, hid, sno)); U = Q - Hh; o = dict(annual=mean(K, Q, range(1, 13)), MAM=mean(K, Q, (3, 4, 5)), JJA=mean(K, Q, (6, 7, 8)), SON=mean(K, Q, (9, 10, 11)), DJF=mean(K, Q, (12, 1, 2)), warm=mean(K, Q, warm), warm_corrected=mean(K, U, warm))
    for h, n in enumerate(("0800", "1030", "1200", "1500")): o["warm_" + n] = mean(K, Q, warm, (h,), 15)
    o["warm_high"] = mean(Hh, Q, warm); o["t1030_son"] = mean(K, Q, range(6, 12), (1,), 15); o["n_warm"] = Q[4:10].sum((0, 1)); o["snow_months"] = ((Sn.sum(1) / np.maximum(Q.sum(1), 1) > .1) | (Q.sum(1) < 30)).sum(0).astype(np.float32)
    wk, wn = np.zeros((4, P), np.float32), np.zeros((4, P), np.float32); co = [(sj.WLA[0] - la) / .25, (lo - sj.WLO[0]) / .25]
    for i in np.flatnonzero(np.isin(mon, warm) & np.isfinite(V).all((1, 2, 3))):
        u, v = (map_coordinates(V[i, c], co, order=1) for c in (0, 1)); s = np.where(abs(v) >= abs(u), np.where(v < 0, 0, 2), np.where(u < 0, 1, 3)); s = np.where(np.hypot(u, v) >= 3, s, 9)
        for c in range(4): g = (s == c) & (y[i] < 255); wn[c] += g; wk[c] += g & (y[i] == 1)
    for c, n in enumerate("NESW"): o["wind_" + n] = np.where(wn[c] >= 40, wk[c] / np.maximum(wn[c], 1), np.nan)
    for s, n in ((8, "h8"), (9, "h9")): m = sat == s; w = y.copy(); w[~m] = 255; o[n] = mean(tab(w, low), tab(w, val), warm, need=20); del w
    del y
    for g, s in (("A", half), ("B", ~half)): y = cls(s); o["half" + g] = mean(tab(y, low), tab(y, val), warm, need=15); del y
    Path("st").mkdir(exist_ok=True); np.savez_compressed(f"st/s_{k}.npz", ix=ix, nt=len(t), **{a_: np.asarray(b, np.float32) for a_, b in o.items()}); print("OUT chunk", k, "times", len(t), "sat8", int((sat == 8).sum()), {a_: round(float(np.nanmean(b)), 3) for a_, b in o.items()})


def load(pat, q):
    L, nt = {}, 0
    for f in sorted(glob.glob(pat, recursive=True)):
        s = np.load(f); ix = s["ix"]; nt = max(nt, int(s["nt"]))
        for k in s.files:
            if k not in ("ix", "nt") and not k.startswith("n_wind"): L.setdefault(k, np.full((sj.NR, sj.NC), np.nan, np.float32))[q["i"][ix], q["j"][ix]] = s[k]
    return L, nt


def merge():
    import rasterio as rio, rasterio.shutil  # noqa: F401
    from rasterio.transform import from_origin
    import fine100 as f1, fine_japan as fj
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; L, nt = load("st/**/s_*.npz", q); O, n0 = load("st0/**/s_*.npz", q); S = np.zeros((sj.NR, sj.NC), np.float32); C = np.zeros_like(S)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; C += g["c"]
    S = np.where((C > 0) & (z > 0), S / np.maximum(C, 1), np.nan); hill = z >= 200; rows = []; flag = np.zeros((sj.NR, sj.NC), np.uint8); d = sj.local_diff(L["warm"], z, hill)
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s_ = (slice(a, a + 200), slice(o, o + 200)); m, zz = hill[s_], z[s_]
            if (m & np.isfinite(L["warm"][s_])).sum() < 400: flag[s_] = np.where(m, 2, 0); continue
            R = {k: hm.resid(v[s_], zz, m)[0] if (m & np.isfinite(v[s_])).sum() > 300 else np.full(m.shape, np.nan) for k, v in dict(F=L["warm"], A=L["halfA"], B=L["halfB"], h=L["t1030_son"], h0=O["t1030_son"], s=S, F0=O["warm"], A0=O["halfA"], B0=O["halfB"], e=L["h8"], n=L["h9"], c=L["warm_corrected"]).items()}
            def cc(x, y): k = np.isfinite(R[x]) & np.isfinite(R[y]); return float(np.corrcoef(R[x][k], R[y][k])[0, 1]) if k.sum() > 300 else np.nan
            t2 = hm.corr(R["h"], R["s"], rng) if (np.isfinite(R["h"]) & np.isfinite(R["s"])).sum() > 300 else (np.nan,) * 3; t1 = cc("A", "B"); ok = t1 >= .5 and t2[1] > 0; flag[s_] = np.where(m, 1 if ok else 3, 0); v = np.isfinite(R["F"])
            rows.append(dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(v.sum()), t1=t1, t1_v0=cc("A0", "B0"), s2=t2[0], s2lo=t2[1], s2_v0=cc("h0", "s"), h8h9=cc("e", "n"), corr_vs_plain=cc("c", "F"), r2=1 - float(np.var(R["F"][v]) / np.var(L["warm"][s_][v])), ok=ok))
    D = pd.DataFrame(rows); x = D.dropna(subset=["s2", "s2_v0"]); dd = (x.s2 - x.s2_v0).to_numpy(); bs = dd[rng.integers(0, len(dd), (5000, len(dd)))].mean(1); lo, hi = np.quantile(bs, [.025, .975]); adopt = dd.mean() > 0 and lo >= -.005; dt = (D.t1 - D.t1_v0).to_numpy(); bt = np.nanmean(dt[rng.integers(0, len(dt), (5000, len(dt)))], 1)
    md = ["# 斜面の低い雲の頻度 1.0版（500 m）：旧版との比較", "", "手順：docs/SLOPE_V1_PLAN.md", "", f"時刻 {nt}（旧版 {n0}）、暖候期の有効観測の中央値 {np.nanmedian(L['n_warm'][hill]):.0f}（旧版 {np.nanmedian(O['n_warm'][hill]):.0f}）", "", "|検証（1°区画の平均）|旧版|1.0版|差（95%区間）|", "|---|---:|---:|---|", f"|A Sentinel-2との相関（{len(x)}区画）|{x.s2_v0.mean():.3f}|{x.s2.mean():.3f}|{dd.mean():+.3f}（{lo:+.3f}〜{hi:+.3f}）|", f"|B 日付を分けた相関|{D.t1_v0.mean():.3f}|{D.t1.mean():.3f}|{np.nanmean(dt):+.3f}（{np.quantile(bt, .025):+.3f}〜{np.quantile(bt, .975):+.3f}）|", "", f"C ひまわり8号の期間と9号の期間の相関：中央値 {D.h8h9.median():.2f}（四分位 {D.h8h9.quantile(.25):.2f}〜{D.h8h9.quantile(.75):.2f}）", "", f"上空の雲で隠れた時刻を除いた補正版と元の層の相関（同じ標高での差）：中央値 {D.corr_vs_plain.median():.2f}", "", f"区画の合否：{int(D.ok.sum())}/{len(D)}（{100 * D.ok.mean():.0f}%、旧版67/74）。不合格：" + "、".join(f"{r.lat}°N {r.lon}°E（{r.t1:.2f}、{r.s2:.2f}）" for r in D[~D.ok].itertuples()), "", f"判定：{'1.0版を採用' if adopt else '旧版のまま'}", "", "|層|200 m以上の平均|値のある割合|", "|---|---:|---:|"]
    FR = ["warm", "annual", "MAM", "JJA", "SON", "DJF", "warm_0800", "warm_1030", "warm_1200", "warm_1500", "wind_N", "wind_E", "wind_S", "wind_W", "warm_high", "warm_corrected"]; md += [f"|{k}|{100 * np.nanmean(L[k][hill]):.1f}%|{100 * np.isfinite(L[k][hill]).mean():.0f}%|" for k in FR]
    md += ["", "D 開発で使っていない4山域のLandsatとの相関（周囲2.5 kmとの差、500 m版）", "", "|山域|旧版|1.0版|", "|---|---:|---:|"]; tr = from_origin(sj.W, sj.N, sj.D, sj.D); Path("rel").mkdir(exist_ok=True); Path("res").mkdir(exist_ok=True)
    def cog(name, B_, dt, nod, desc, scale=None):
        with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(B_), dtype=dt, crs="EPSG:4326", transform=tr, nodata=nod, compress="deflate") as f:
            for k, (b, n) in enumerate(zip(B_, desc)): f.write(b().astype(dt), k + 1); f.set_band_description(k + 1, n)
            if scale: f.scales = [scale] * len(B_)
        rio.shutil.copy("t.tif", f"rel/{name}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest")
    cog("kiri_slope_cloud_v0_japan_500m", [lambda k=k: np.where(np.isfinite(L[k]), np.round(np.nan_to_num(L[k]) * 1e4), 65535) for k in FR], "uint16", 65535, FR, 1e-4); cog("kiri_slope_cloud_v0_equal_elevation_difference", [lambda: np.where(np.isfinite(d), np.round(np.nan_to_num(d) * 1e4), -32768)], "int16", -32768, ["warm_minus_local_mean_at_same_elevation"], 1e-4)
    cog("kiri_slope_cloud_v0_quality", [lambda: flag, lambda: np.nan_to_num(L["snow_months"]), lambda: np.minimum(np.nan_to_num(L["n_warm"]) // 20, 255), lambda: np.round(np.clip(z, 0, 5000) / 20)], "uint8", None, ["cell_check_1ok_2untested_3failed_0below200m", "months_with_snow_or_no_data", "n_warm_div20", "elevation_div20"])
    for key in fj.NEW:
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); r = []; H, Wd, gt = f1.grid(key)
        for path in ("rel0/kiri_slope_cloud_v0_japan_500m.tif", "rel/kiri_slope_cloud_v0_japan_500m.tif"):
            from rasterio.warp import reproject, Resampling
            p = np.full((H, Wd), np.nan, np.float32)
            with rio.open(path) as s: reproject(rio.band(s, list(s.descriptions).index("warm_1030") + 1), p, dst_transform=gt, dst_crs="EPSG:4326", src_nodata=65535, dst_nodata=np.nan, resampling=Resampling.bilinear)
            m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & np.isfinite(p + g["ls"]) & (g["t_z"] > 100); u, w = p - f1.box(p, m), g["ls"] - f1.box(g["ls"], m); k = m & np.isfinite(u + w); r.append(float(np.corrcoef(u[k], w[k])[0, 1]))
        md.append(f"|{fj.NEW[key][0]}|{r[0]:.3f}|{r[1]:.3f}|")
    D.round(3).to_csv("res/cells.csv", index=False); json.dump(dict(adopt=bool(adopt)), open("res/adopt.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print(json.dumps({x_.name: x_.stat().st_size for x_ in Path("rel").iterdir()}))


if __name__ == "__main__": c = sys.argv[1]; probe() if c == "probe" else merge() if c == "merge" else extract(sys.argv[2]) if c == "extract" else stats(int(sys.argv[2]))
