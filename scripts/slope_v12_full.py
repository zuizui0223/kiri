"""V1.2: low-cloud parallax for the whole record (docs/SLOPE_V12_FULL_PLAN.md). probe | extract MONTH | stats K | merge P | compare"""
import sys, glob, re, json, time
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sat_contact as sc, slope_japan as sj, slope_v1 as sv, hima500 as hm


def geo():
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"].astype(np.float32); R, C = sj.nav(la, lo, z); R1, C1 = sj.nav(la, lo, z + 1000); return dict(la=la, lo=lo, z=z, R=R, C=C, dR=(R1 - R) / 1000, dC=(C1 - C) / 1000)


def offsets():
    T = pd.read_csv(next(Path("geo").rglob("geo_offsets.csv"))); return {(r.month, r.sat, r.hour): (r.drow / 4, r.dcol / 4) for r in T.itertuples()}


def load(t, G, tmp):
    import fsspec, h5py
    from satpy import Scene
    from scipy.ndimage import uniform_filter
    ks = [k for k in sc.s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/") if re.search(r"_B0(3_FLDK_R05|5_FLDK_R20)_S0(2|3)10\.DAT", k)]
    if len(ks) != 4: raise IOError(f"L1b files {len(ks)}")
    k = [x for x in sc.s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/") if "AHI-CHGT_" in x or "CLOUD_HEIGHT" in x]
    if not k: raise IOError("no CHGT")
    def dl(x):
        r = sc.get(f"{sc.H9}/{x}")
        if r is None: raise IOError(x)
        p = tmp / Path(x).name; p.write_bytes(r.content); return str(p)
    with ThreadPoolExecutor(4) as ex: fs = list(ex.map(dl, ks))
    s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B03", "B05"]); r0, r1, c0, c1 = int(G["R"].min()) - 15, int(G["R"].max()) + 15, int(G["C"].min()) - 15, int(G["C"].max()) + 15; o = {}
    for b, f in (("B03", 4), ("B05", 1)): q = s[b]; y0 = 0 if q.shape[0] == 5500 * f else 550 * f; o[b] = np.nan_to_num(np.asarray(q[r0 * f - y0:r1 * f - y0, c0 * f:c1 * f].values, np.float32), nan=-999)
    for p in fs: Path(p).unlink()
    if not (o["B03"] > -900).any(): raise IOError("empty window")
    with fsspec.filesystem("http", block_size=2 ** 20).open(f"{sc.H9}/{k[0]}") as fh, h5py.File(fh) as f: h = np.asarray(f["CldTopHght" if "CldTopHght" in f else next(v for v in f if "hght" in v.lower() or "height" in v.lower())][r0:r1, c0:c1], np.float32)
    return o["B03"], uniform_filter(o["B03"], 4, origin=-2)[::4, ::4], o["B05"], h, r0, c0


def place(D, G, mu):
    """Codes without cloud parallax, with P1 and with P2, the high-cloud flag, and the shares moved."""
    from scipy.ndimage import map_coordinates as mc
    B3, B3c, B5, hh, r0, c0 = D; z, R, C, dR, dC = (G[k] for k in ("z", "R", "C", "dR", "dC")); lim = np.maximum(4000, z + 2000)
    def h_at(r, c): return hh[np.round(r).astype(np.int32) - r0, np.round(c).astype(np.int32) - c0]
    def low(h): return np.isfinite(h) & (h > z) & (h <= lim)
    def pos(h): return R + dR * (h - z), C + dC * (h - z)
    def sample(r, c):
        v = mc(B3, [(r + .5) * 4 - .5 - r0 * 4, (c + .5) * 4 - .5 - c0 * 4], order=1); w3 = mc(B3c, [r - r0, c - c0], order=1); w5 = mc(B5, [r - r0, c - c0], order=1); ok = (v >= 0) & (mu > .15) & (w3 > 0) & (w5 >= 0); m = np.maximum(mu, .15); b3, b5 = w3 / m / 100, w5 / m / 100; nd = (b3 - b5) / np.maximum(b3 + b5, 1e-3); snow = (b3 > .15) & ((nd > .4) | ((nd > .2) & (b3 < .45)))
        return np.where(ok, np.where(snow, 253, np.clip(v / m * 2, 0, 250)), 255).astype(np.uint8)
    h = h_at(R, C); high = np.where(h >= 0, h, 0) > lim; v1 = low(h); h1 = np.where(v1, h, z); h2 = h_at(*pos(h1)); h1 = np.where(v1 & low(h2), h2, h1); hp = np.full(len(z), np.nan, np.float32); top = float(lim.max())
    for H in np.arange(np.ceil(top / 250) * 250, 0, -250):
        w = np.flatnonzero(np.isnan(hp) & (H > z) & (H - 250 <= lim))
        if not len(w): continue
        g = H - z[w]; x = hh[np.round(R[w] + dR[w] * g).astype(np.int32) - r0, np.round(C[w] + dC[w] * g).astype(np.int32) - c0]; k = np.isfinite(x) & (abs(x - H) <= 250) & (x > z[w]) & (x <= lim[w]); hp[w[k]] = x[k]
    f = np.isfinite(hp); base, p1 = sample(R, C), sample(*pos(h1)); w = np.where(f, hp, h1); p2 = sample(*pos(w)); return base, p1, p2, high, (float(v1.mean()), float(f.mean()), float((f & ~v1 & ~high).mean()), float((v1 & ~f).mean()), float(np.hypot(dR, dC)[f] @ (hp - z)[f] / max(f.sum(), 1) * 2))


def one(t, G, tmp, off=None):
    order = (8, 9) if t < datetime(2022, 12, 13, tzinfo=timezone.utc) else (9, 8); err = None
    for s in order:
        sc.H9 = sv.B[s]
        g = G
        if off is not None: a, b = off[(f"{t:%Y-%m}", s, t.hour)]; g = {**G, "R": G["R"] + a, "C": G["C"] + b}              # ground position of this satellite, month and hour
        try: return (*place(load(t, g, tmp), g, sj.cosz(t, G["la"], G["lo"])), s)
        except IOError as e: err = err or e
    raise err


def probe():
    import slope_v12_parallax_wind as pw
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); G = geo()
    for t in (datetime(2021, 7, 20, 1, 30, tzinfo=timezone.utc), datetime(2022, 9, 3, 6, tzinfo=timezone.utc), datetime(2024, 7, 11, 1, 30, tzinfo=timezone.utc), datetime(2024, 10, 9, 23, tzinfo=timezone.utc), datetime(2025, 10, 20, 3, tzinfo=timezone.utc)):
        a = time.time(); b, p1, p2, hi, sh, s = one(t, G, tmp); e = time.time() - a; b0, h0 = sj.one(t, G["R"], G["C"], G["la"], G["lo"], G["z"], tmp); q0, q1, _ = pw.paired_one(t, G["R"], G["C"], G["la"], G["lo"], G["z"], tmp); cl = lambda x: ((x > 45) & (x < 251) & ~hi).mean()  # noqa: E731
        print("OUT", t, "satellite", s, f"{e:.0f} s; same as V1.1 {(b == b0).mean():.5f} high {(hi == h0).mean():.5f}; P1 same as the tested code {(abs(p1.astype(int) - q1) <= 1).mean():.5f}; low at ground position, P2 found, added, dropped, mean shift km", [round(x, 3) for x in sh], "bright share base/P1/P2", [round(float(cl(x)), 3) for x in (b, p1, p2)], flush=True)
        assert (b == b0).mean() > .999 and (hi == h0).mean() > .9999 and (abs(p1.astype(int) - q1) <= 1).mean() > .995


def extract(month):
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); G = geo(); ds = sj.zarr(); A0, A1, A2, H, T, V, S, Q = [], [], [], [], [], [], [], []; ts = sj.times(month); off = offsets()
    for t in ts:
        try:
            with ThreadPoolExecutor(2) as ex: f = ex.submit(sj.wind, ds, t); p0, p1, p2, h, sh, s = one(t, G, tmp, off); v = f.result()
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        A0.append(p0); A1.append(p1); A2.append(p2); H.append(np.packbits(h)); T.append(t.isoformat()); V.append(v); S.append(s); Q.append(sh)
    H = np.unpackbits(np.array(H), axis=1)[:, :len(G["z"])]
    for p, A in (("p0", np.array(A0)), ("p1", np.array(A1)), ("p2", np.array(A2))):
        Path(p).mkdir(exist_ok=True)
        for c, k in enumerate(np.array_split(np.arange(len(G["z"])), sv.NCH)): np.savez_compressed(f"{p}/c{c}_{month}.npz", a=A[:, k], h=np.packbits(H[:, k], axis=1))
        np.savez_compressed(f"{p}/m_{month}.npz", t=np.array(T), v=np.array(V), s=np.array(S))
    print("OUT", month, len(T), "of", len(ts), "satellites", np.unique(S, return_counts=True), "shares", np.round(np.mean(Q, 0), 3))


def layers(d, q, keys=("t1030_son", "halfA", "halfB", "warm_0800", "warm_1030", "warm_1200", "warm_1500")):
    o = {k: np.full((sj.NR, sj.NC), np.nan, np.float32) for k in keys}; F = sorted(glob.glob(f"{d}/**/s_*.npz", recursive=True)); assert len(F) == sv.NCH, (d, len(F))
    for f in F:
        with np.load(f) as s:
            ix = s["ix"]; print("OUT", d, Path(f).name, "times", int(s["nt"])) if f == F[0] else None
            for k in keys: o[k][q["i"][ix], q["j"][ix]] = s[k]
    return o


def compare100():
    """New 100 m map against the published one on four mountains never used for training (unrounded)."""
    import rasterio as rio, rasterio.windows, fine100 as ff, fine_japan as fj  # noqa: F401
    old, qo = (next(Path("v11").rglob(n)) for n in ("kiri_slope_cloud_100m.tif", "kiri_slope_cloud_100m_quality.tif")); new, qn = (next(Path("fj").rglob(n)) for n in ("kiri_slope_cloud_v1_japan_100m.tif", "kiri_slope_cloud_v1_quality_100m.tif")); R = []
    for key, (nm, w, s, e, n) in fj.NEW.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); H, W, _ = ff.grid(key); win = rio.windows.Window(int(round((w - 122) / .001)), int(round((46 - n) / .001)), W, H); rd = []
        for x in (old, new, qo, qn):
            with rio.open(x) as f: rd.append(f.read(1, window=win).astype(np.float32))
        a, b = (np.where(x < 65535, x * 1e-4, np.nan) for x in rd[:2]); m = (rd[2] == 1) & (rd[3] == 1) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100) & np.isfinite(a + b + g["ls"] + g["ls_a"] + g["ls_b"]); d = dict(mountain=nm, n=int(m.sum()))
        for me, fn in (("2.5km", ff.box), ("in500m", ff.cell)):
            x = [v - fn(v, m) for v in (a, b, g["ls"])]; k = m & np.isfinite(sum(x)); d[f"old_{me}"], d[f"new_{me}"] = (float(np.corrcoef(v[k], x[2][k])[0, 1]) for v in x[:2])
        R.append(d)
    D = pd.DataFrame(R); de = D["new_2.5km"] - D["old_2.5km"]; ok = bool(de.mean() > 0 and (de > 0).sum() >= 3); md = ["# 100 m版：V1.2の候補と公開版（学習に使っていない4山域、Landsat、丸める前の値）", "", "|山域|画素|約2.5 km：公開版|候補|500 m内：公開版|候補|", "|---|---:|---:|---:|---:|---:|"] + [f"|{r['mountain']}|{r['n']:,}|" + "|".join(f"{r[c]:.4f}" for c in D.columns[2:]) + "|" for _, r in D.iterrows()] + ["|**平均**||" + "|".join(f"{D[c].mean():.4f}" for c in D.columns[2:]) + "|", "", f"約2.5 kmの差の平均 {de.mean():+.4f}、上の山 {int((de > 0).sum())}/4 → **{'候補を採用' if ok else '公開中の100 m版を続ける'}**"]
    Path("res").mkdir(exist_ok=True); Path("res/README100.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def compare():
    """Choose P1 or P2 with Sentinel-2, then test it against V1.1 with Landsat."""
    import rasterio as rio, rasterio.windows, fine100 as ff, fine_japan as fj  # noqa: F401
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; L = {k: layers(d, q) for k, d in (("V1.1", "stv"), ("P0", "st0"), ("P1", "st1"), ("P2", "st2"))}; S = np.zeros_like(z); C = np.zeros_like(z); names = list(L); md = ["# V1.2：視差の補正を全期間に入れた結果", "", "手順：docs/SLOPE_V12_FULL_PLAN.md", ""]
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; C += g["c"]
    S = np.where((C > 0) & (z > 0), S / np.maximum(C, 1), np.nan); rows, sh = [], []; cc = lambda x, y: float(np.corrcoef(x, y)[0, 1])  # noqa: E731
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.isfinite(S[s]) & np.logical_and.reduce([np.isfinite(L[k][v][s]) for k in names for v in ("t1030_son", "halfA", "halfB", "warm_0800", "warm_1030", "warm_1200", "warm_1500")])
            if m.sum() < 400: continue
            r = lambda x: hm.resid(x[s], z[s], m)[0]; rs = r(S); d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(m.sum())); k0 = np.isfinite(rs)  # noqa: E731
            for k in names:
                x, u, w = r(L[k]["t1030_son"]), r(L[k]["halfA"]), r(L[k]["halfB"]); d[f"s2_{k}"] = cc(x[k0], rs[k0]); d[f"t1_{k}"] = cc(u[k0], w[k0])
                for h in ("0800", "1030", "1200", "1500"): d[f"{h}_{k}"] = cc(r(L[k]["warm_" + h])[k0], r(L["V1.1"]["warm_" + h])[k0]); d[f"m{h}_{k}"] = float(L[k]["warm_" + h][s][m].mean())
                if 8 < a and a + 208 < sj.NR and 8 < o and o + 208 < sj.NC:
                    for dy in range(-4, 5):
                        for dx in range(-4, 5):
                            v = L[k]["t1030_son"][a + dy:a + 200 + dy, o + dx:o + 200 + dx]; e = m & np.isfinite(v)
                            if e.sum() > 300: y = hm.resid(v, z[s], e)[0]; e &= np.isfinite(y) & k0; sh.append((k, dy, dx, cc(y[e], rs[e])))
            rows.append(d)
    D = pd.DataFrame(rows); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy()
    def bt(x, g): u = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(g))).dropna().groupby("g").x.agg(["sum", "count"]); ix = rng.integers(0, len(u), (10000, len(u))); b = u["sum"].to_numpy()[ix].sum(1) / u["count"].to_numpy()[ix].sum(1); return float(np.nanmean(x)), *map(float, np.quantile(b, [.025, .975])), int((np.asarray(x) > 0).sum()), int(np.isfinite(x).sum())
    F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"  # noqa: E731
    best = "P2" if D.s2_P2.mean() > D.s2_P1.mean() else "P1"; s2, t1 = bt((D[f"s2_{best}"] - D["s2_V1.1"]).to_numpy(), gr), bt((D[f"t1_{best}"] - D["t1_V1.1"]).to_numpy(), gr)
    md += [f"## 1 方法の選択（Sentinel-2、{len(D)}区画）", "", "||V1.1|P0 位置だけ|P1|P2|", "|---|---:|---:|---:|---:|", "|Sentinel-2との相関|" + "|".join(f"{D['s2_' + k].mean():.4f}" for k in names) + "|", "|日付を分けた相関|" + "|".join(f"{D['t1_' + k].mean():.4f}" for k in names) + "|", "", f"選んだ方法：**{best}**。V1.1との差（2°区画のブートストラップ）：Sentinel-2 {F(s2)}、日付を分けた相関 {F(t1)}", ""]
    X = pd.DataFrame(sh, columns="k dy dx r".split()).groupby(["k", "dy", "dx"]).r.mean(); md += ["## 位置ずれ（地図をずらしてSentinel-2と最もよく合う位置。行は南へ正、列は東へ正、1画素＝0.005°）", "", "|版|最もよく合う位置（南北, 東西）|そのときの相関|ずらさないとき|", "|---|---|---:|---:|"] + [f"|{k}|{X[k].idxmax()}|{X[k].max():.4f}|{X[k][(0, 0)]:.4f}|" for k in names] + [""]
    def landsat(root):
        R = []
        with rio.open(next(Path("v11").rglob("kiri_slope_cloud_100m.tif"))) as f100:
            for key, (_, w, so, e, n) in ff.RG.items():
                fs = glob.glob(f"{root}/**/f_{key}.npz", recursive=True); assert len(fs) == 1, (key, fs); g = np.load(fs[0]); ls = g["ls"]; Hh, W = ls.shape; m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(ls) & (g["t_z"] >= 200); ag = lambda x: x.reshape(Hh // 5, 5, W // 5, 5).sum((1, 3)); n_ = ag(m.astype(float)); y = np.where(n_ >= 13, ag(np.where(m, ls, 0)) / np.maximum(n_, 1), np.nan)  # noqa: E731
                i, j = int(round((sj.N - n) / sj.D)), int(round((w - sj.W) / sj.D)); s = np.s_[i:i + Hh // 5, j:j + W // 5]; zz = z[s]; x = f100.read(1, window=rio.windows.Window(j * 5, i * 5, W, Hh)).astype(np.float32); ok = x != 65535; c = ag(ok.astype(float)); P = {k: L[k]["warm_1030"][s] for k in names}; P["100 m版"] = np.where(c >= 13, ag(np.where(ok, x, 0)) / np.maximum(c, 1) * 1e-4, np.nan); m = (zz >= 200) & np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in P.values()])
                if m.sum() < 150: print("OUT few", key, int(m.sum())); continue
                yr, pr = hm.resid(y, zz, m)[0], {k: hm.resid(v, zz, m)[0] for k, v in P.items()}
                def hp(v, k): b = uniform_filter(m.astype(float), k); return np.where(m & (b > .5), v - uniform_filter(np.where(m, np.nan_to_num(v), 0), k) / np.maximum(b, 1e-8), np.nan)
                for me, k in (("標高を除いた差", 0), ("約2.5 km", 5), ("約5 km", 10)):
                    yy = hp(yr, k) if k else yr; pp = {a: hp(v, k) if k else v for a, v in pr.items()}; mm = m & np.isfinite(yy) & np.logical_and.reduce([np.isfinite(v) for v in pp.values()])
                    if mm.sum() >= 100: R.append(dict(region=key, new=key in fj.NEW, g=f"{int(so) // 2}_{int(w) // 2}", metric=me, n=int(mm.sum()), **{a: cc(v[mm], yy[mm]) for a, v in pp.items()}))
        return pd.DataFrame(R)
    out = {}; Path("res").mkdir(exist_ok=True)
    for root, ti in (("f", "2 Landsat、17山域、複数年の5〜10月（判定に使う）"), ("fs", "Landsat、季節と年をそろえた2024・2025年（記述）")):
        E = landsat(root); E.round(4).to_csv(f"res/landsat_{root}.csv", index=False); md += [f"## {ti}", "", "|指標|V1.1|P0 位置だけ|P1|P2|100 m版（参考）|選んだ方法−V1.1（95%区間）、上の山域|選んだ方法−P0|", "|---|---:|---:|---:|---:|---:|---|---|"]
        for me, g in E.groupby("metric", sort=False): out[(root, me)] = b = bt((g[best] - g["V1.1"]).to_numpy(), g.g); md.append(f"|{me}|" + "|".join(f"{g[k].mean():.4f}" for k in (*names, "100 m版")) + f"|{F(b)}|{F(bt((g[best] - g['P0']).to_numpy(), g.g))}|")
        md.append("")
    a, b = out[("f", "約5 km")], out[("f", "約2.5 km")]; J = {"Landsat 約5 km": a[0] > 0 and a[1] >= -.005, "Landsat 約2.5 km": b[0] >= 0, "Sentinel-2": s2[0] > 0 and s2[1] >= -.005, "再現性": t1[0] >= -.02}
    md += ["## 判定", ""] + [f"- {k}：{'満たす' if v else '満たさない'}" for k, v in J.items()] + ["", f"→ **{best + ' を500 m版V1.2に採用' if all(J.values()) else '不採用。V1.1を続ける'}**", "", "## 時刻ごとの変化（検証なし、1°区画の平均）", "", "|時刻|V1.1の頻度|選んだ方法の頻度|同じ標高での差の相関|", "|---|---:|---:|---:|"] + [f"|{h[:2]}:{h[2:]}|{100 * D[f'm{h}_V1.1'].mean():.1f}%|{100 * D[f'm{h}_{best}'].mean():.1f}%|{D[f'{h}_{best}'].mean():.3f}|" for h in ("0800", "1030", "1200", "1500")]
    D.round(4).to_csv("res/cells.csv", index=False); X.round(5).to_csv("res/shift.csv"); json.dump(dict(best=best, adopt=bool(all(J.values()))), open("res/adopt.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": c = sys.argv[1]; {"probe": probe, "compare": compare, "compare100": compare100, "merge": sv.merge}[c]() if c in ("probe", "compare", "compare100", "merge") else extract(sys.argv[2]) if c == "extract" else sv.stats(int(sys.argv[2]))
