"""Kyushu: regional level of the total low-cloud estimate and monthly maps (docs/KYUSHU_PLAN.md). counts YEAR | score. Prints and writes aggregates only."""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv
HO = (23, 1, 3, 6); MS = range(5, 11); PA, PB = .570, .107; F5 = "z16/kiri_slope_cloud_500m.tif"


def counts(year):
    """Low, hidden and usable looks by month (May-October) and time of day for one year, from the V1.3.1 classes."""
    fs = [glob.glob(f"y/**/c{k}_{year}-*.npz", recursive=True) for k in range(sv.NCH)]; mo = sorted({re.search(r"(\d{4}-\d\d)\.npz", x)[1] for x in fs[0]}); O = []
    for k in range(sv.NCH):
        t, Y = [], []
        for m in mo: t.append(np.load(glob.glob(f"y/**/m_{m}.npz", recursive=True)[0])["t"]); Y.append(np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"])
        t = pd.to_datetime(np.concatenate(t), format="ISO8601"); Y = np.concatenate(Y); mon = np.asarray((t + pd.Timedelta(hours=9)).month); hod = np.asarray(t.hour); assert len(t) == len(Y)
        O.append(np.stack([np.stack([np.stack([fn(Y[(mon == m) & (hod == h)]).sum(0) for h in HO]) for m in MS]) for fn in (lambda x: x == 1, lambda x: x == 2, lambda x: x < 255)]).astype(np.uint8))
    O = np.concatenate(O, -1); Path("cnt").mkdir(exist_ok=True); np.savez_compressed(f"cnt/c_{year}.npz", c=O); print("OUT", year, O.shape, "looks by month", O[2].sum(1).max(1).tolist(), "low %.3f hidden %.3f" % (O[0].sum() / O[2].sum(), O[1].sum() / O[2].sum()), flush=True)


def full(x, q): o = np.full((sj.NR, sj.NC), np.nan, np.float32); o[q["i"], q["j"]] = x; return o


def monthly(years=None, hs=(0, 1, 2, 3), need=15):
    """Frequencies by month of low cloud and of hidden looks: looks pooled over years and times of day."""
    C = sum(np.load(f)["c"].astype(np.float32) for f in sorted(glob.glob("cnt/**/c_*.npz", recursive=True)) if years is None or int(re.search(r"c_(\d+)", f)[1]) in years)[:, :, list(hs)].sum(2); ok = C[2] >= need; return tuple(np.where(ok, C[i] / np.maximum(C[2], 1), np.nan).astype(np.float32) for i in (0, 1))


def pub(*n):
    import rasterio as rio
    with rio.open(F5) as s: return [np.where((a := s.read(s.descriptions.index(k) + 1)) == 65535, np.nan, a * 1e-4).astype(np.float32) for k in n]


def smooth(d, sig):
    from scipy.ndimage import gaussian_filter as gf
    if sig == 0: return d
    m = np.isfinite(d); return np.where(m, gf(np.where(m, d, 0).astype(np.float32), sig) / np.maximum(gf(m.astype(np.float32), sig), 1e-6), np.nan).astype(np.float32)


def km(a, b): p = np.radians; return 6371 * np.hypot(p(a[:, None, 0] - b[None, :, 0]), p(a[:, None, 1] - b[None, :, 1]) * np.cos(p(a[:, None, 0])))


def region(tgt, src, r, w, L, k, ex=40):
    """Regional term at tgt from the residuals r at src (weight w), stations closer than ex km left out."""
    d = km(tgt, src); g = np.exp(-d ** 2 / 2 / L ** 2) * (d >= ex) * w; return (g * r).sum(1) / (g.sum(1) + k)


def score():
    import rasterio as rio, kyushu_budget as kb, fine100 as f, modis250 as md, holdout12 as h
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); s, a = kb.stations(); s = s.reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); s["f"] = PA + PB * np.clip(s.z / 1000, 0, 2); r = (s.pi - s.f).to_numpy(); ky = s.ky.to_numpy(); hi = s.warm_high.to_numpy(); T = s["T"].to_numpy(); w1 = np.ones(len(s)); o = ["# 九州の雲の量と、月ごとの地図：結果", "", "手順：docs/KYUSHU_PLAN.md", ""]; res = {}
    est = lambda g: np.clip(s.warm.to_numpy() + hi * (s.f.to_numpy() + g), 0, 1); err = lambda g: 100 * (est(g) - T); box = (s.lat.astype(int).astype(str) + "_" + s.lon.astype(int).astype(str)).to_numpy()  # noqa: E731
    def boot(d, b, n=10000): u = np.unique(b); S, N = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (n, len(u))); v = S[i].sum(1) / N[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])
    G = {(L, k): region(P, P, r, w1, L, k) for L in (75, 150, 300) for k in (1, 3)}; cv = {c: float(abs(err(g))[~ky].mean()) for c, g in G.items()}; best = min(cv, key=cv.get); g = G[best]; e0, e1 = err(0 * g), err(g); D = boot(abs(e1[ky]) - abs(e0[ky]), box[ky]); Do = boot(abs(e1[~ky]) - abs(e0[~ky]), box[~ky]); okA = D[2] < 0 and abs(e1[ky].mean()) <= 1; nat = Do[0] <= .1
    o += ["## A. 総量の地域のずれ", "", f"九州以外で選んだ組：L＝{best[0]} km、k＝{best[1]}（抜いた予測の誤差：" + "、".join(f"{c[0]}/{c[1]} {v:.2f}" for c, v in cv.items()) + "）", "", "|地域|地点|誤差：いまの式|新しい式|ずれ：いまの式|新しい式|誤差の差（95%区間）|", "|---|---:|---:|---:|---:|---:|---|", *(f"|{n}|{int(m.sum())}|{abs(e0[m]).mean():.2f}|{abs(e1[m]).mean():.2f}|{e0[m].mean():+.2f}|{e1[m].mean():+.2f}|{d[0]:+.2f}（{d[1]:+.2f}〜{d[2]:+.2f}）|" for n, m, d in (("九州", ky, D), ("九州以外（南西諸島を含む）", ~ky, Do), ("うち南西諸島", s.isl.to_numpy(), boot(abs(e1[s.isl]) - abs(e0[s.isl]), box[s.isl])))), "", f"→ **{'採用' if okA else '採用しない'}**" + (f"（{'全国に使う' if nat else '九州だけに使う'}）" if okA else "")]; res["A"] = dict(ok=bool(okA), national=bool(nat), L=best[0], k=best[1]); gA = g if okA else 0 * g
    # ---- B: months
    W, Hh = monthly(); W, Hh = [full(x, q) for x in W], [full(x, q) for x in Hh]; pw, ph = pub("warm", "warm_high"); land = np.isfinite(pw); d = np.mean(W, 0) - pw; k = land & np.isfinite(d); print("OUT mean of months minus the public May-October layer: mean %.3f sd %.3f points" % (100 * d[k].mean(), 100 * d[k].std())); dh = np.mean(Hh, 0) - ph; print("OUT hidden: mean %.3f sd %.3f" % (100 * np.nanmean(dh[k]), 100 * np.nanstd(dh[k])))
    ij = [(int((sj.N - x) / sj.D), int((y - sj.W) / sj.D)) for x, y in P]; sam = lambda x: np.array([np.nanmean(x[i - 1:i + 2, j - 1:j + 2]) for i, j in ij]); wm, hm = (np.stack([sam(x) for x in X], 1) for X in (W, Hh)); t = a[a.h.isin([9, 15])].pivot_table(index="STATION", columns="m", values="mean").reindex(s.STATION)[list(MS)].to_numpy(); base = wm + hm * (s.f.to_numpy() + gA)[:, None]; dl = np.array([np.nanmedian(((t - base) / hm)[~ky, m]) for m in range(6)]); E = np.clip(base + hm * dl, 0, 1); sea = np.nanmean((t - t.mean(1, keepdims=True))[~ky], 0); B1 = np.repeat(est(gA)[:, None], 6, 1); B0 = B1 + sea; v = np.isfinite(t + E)
    er = {n: 100 * np.where(v, x - t, np.nan)[ky] for n, x in (("月の地図", E), ("B0 5〜10月＋全国の季節変化", B0), ("B1 5〜10月のまま", B1))}; dd = lambda x, y: boot(np.nanmean(abs(er[x]) - abs(er[y]), 1), box[ky]); Db, Db1 = dd("月の地図", "B0 5〜10月＋全国の季節変化"), dd("月の地図", "B1 5〜10月のまま"); okB = Db[2] < 0; cr = lambda x: float(np.corrcoef((x - np.nanmean(x, 1, keepdims=True))[ky][v[ky]], (t - np.nanmean(t, 1, keepdims=True))[ky][v[ky]])[0, 1])  # noqa: E731
    o += ["", f"## B. 月ごとの総量（九州の{int(ky.sum())}地点×6か月、目視との差）", "", "月の項 δ（九州以外から）：" + "、".join(f"{m}月 {x:+.2f}" for m, x in zip(MS, dl)), "", "|方法|誤差の平均|" + "|".join(f"{m}月のずれ" for m in MS) + "|", "|---|" + "---:|" * 7, *(f"|{n}|{np.nanmean(abs(x)):.2f}|" + "|".join(f"{y:+.1f}" for y in np.nanmean(x, 0)) + "|" for n, x in er.items()), "", f"- 月の地図 − B0：{Db[0]:+.2f}（{Db[1]:+.2f}〜{Db[2]:+.2f}）、月の地図 − B1：{Db1[0]:+.2f}（{Db1[1]:+.2f}〜{Db1[2]:+.2f}）", f"- 地点の中の季節変化の相関：月の地図 {cr(E):.2f}、B0 {cr(B0):.2f}", "", f"→ **{'採用' if okB else '採用しない'}**"]; res["B"] = dict(ok=bool(okB), delta=dl.tolist())
    # ---- C: fine pattern of the months
    la = sj.N - (np.arange(sj.NR) + .5) * sj.D; lo = sj.W + (np.arange(sj.NC) + .5) * sj.D; i0, i1 = np.searchsorted(-la, [-34.2, -29.8]); j0, j1 = np.searchsorted(lo, [128.8, 132.4]); wn = np.s_[i0:i1, j0:j1]; dv = {}
    for n, ys in (("odd", (2021, 2023, 2025)), ("even", (2020, 2022, 2024, 2026))): X, _ = monthly(ys, need=30); X = [full(x, q)[wn] for x in X]; mu = np.mean(X, 0); dv[n] = [x - mu for x in X]
    tab = {}
    for sg in (0, 1, 2, 4, 8, 16, 32):
        A, B = [], []
        for u, y in (("odd", "even"), ("even", "odd")):
            for m in range(6): x = smooth(dv[u][m], sg); k = np.isfinite(x + dv[y][m]); A.append(x[k][::5]); B.append(dv[y][m][k][::5])
        A, B = np.concatenate(A), np.concatenate(B); c = float((A * B).sum() / (A * A).sum()); tab[sg] = (c, float(100 * np.sqrt(((B - c * A) ** 2).mean())))
    sg = min(tab, key=lambda x: tab[x][1]); c = tab[sg][0]; f.RG.update(md.AR); wd = {t_: pub(*n) for t_, n in (("am", ("warm_0800", "warm_1030")), ("pm", ("warm_1200", "warm_1500")))}; R = []; Mo = {}
    for t_, hs in (("am", (0, 1)), ("pm", (2, 3))): X, _ = monthly(hs=hs); X = [full(x, q) for x in X]; mu = np.mean(X, 0); se = np.mean(wd[t_], 0); Mo[t_] = (se, [se + c * smooth(x - mu, sg) for x in X], [se + tab[32][0] * smooth(x - mu, 32) for x in X])
    def at(x, key): H, Wd, tr = f.grid(key); i, j = int(round((sj.N - tr.f) / sj.D)), int(round((tr.c - sj.W) / sj.D)); return np.repeat(np.repeat(x[i:i + H // 5, j:j + Wd // 5], 5, 0), 5, 1)
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    for key in [*md.A13, *md.A16]:
        g0 = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); wood = (g0["tree"] >= .8) & (g0["ls_clr"] < .08) & (g0["s2_clr"] < .08) & (g0["t_z"] > 100); H, Wd, tr = f.grid(key)
        for t_, pat in (("am", "m"), ("pm", "aqua")):
            A, Tm = [], []
            for x in sorted(glob.glob(f"m/**/{pat}_*.npz", recursive=True)):
                if int(re.search(r"_(\d{4})", Path(x).stem)[1]) > 2019: continue
                z = np.load(x)
                if f"a_{key}" in z.files: A.append(z[f"a_{key}"]); Tm += z[f"d_{key}"].astype(str).tolist()
            A = np.concatenate(A); Tm = pd.to_datetime(Tm); cc_, rr, _, _ = md.win(key)
            for m in MS:
                b = A[np.isin(Tm.month, (m - 1, m, m + 1))].copy(); b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); cl = np.take_along_axis(b, np.floor(.12 * np.maximum(n - 1, 0)).astype(int)[None], 0)[0].astype(np.int16); y = A[Tm.month == m]; vv = (y < 255) & (n >= 15) & (cl < 51); fr = np.where(vv.sum(0) >= 40, (vv & (y != 253) & (y > cl + 16) & (y > 30)).sum(0) / np.maximum(vv.sum(0), 1), np.nan).astype(np.float32); z = np.full((H, Wd), np.nan, np.float32); reproject(fr, z, src_transform=from_origin(-180 + cc_ * md.G, 90 - rr * md.G, md.G, md.G), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
                X = [at(x, key) for x in (Mo[t_][0], Mo[t_][1][m - 5], Mo[t_][2][m - 5])]; k = wood & np.isfinite(z + sum(X))
                if k.sum() < 5000: continue
                hp = lambda x: f.box(x, k, (5, 5)) - f.box(x, k, (101, 101)); Z = [hp(np.where(k, x, 0)) for x in (z, *X)]; ok = k & np.isfinite(sum(Z)); R.append(dict(region=key, name=md.AR[key][0], kyushu=key in kb.KY, t=t_, m=m, ref_mean=float(z[k].mean()), map_mean=float(X[1][k].mean()), **{n_: float(np.corrcoef(Z[0][ok], Z[i + 1][ok])[0, 1]) for i, n_ in enumerate(("season", "month", "wide"))}))  # noqa: E731
        print("OUT", key, len(R), flush=True)
    R = pd.DataFrame(R); g_ = R.groupby("region").agg(name=("name", "first"), kyushu=("kyushu", "first"), season=("season", "mean"), month=("month", "mean"), wide=("wide", "mean")); K = g_[g_.kyushu]; dA = h.boot((g_.month - g_.season).to_numpy(), rng); dK = K.month - K.season; okC = bool((dK > 0).sum() >= 4 and dK.mean() > 0 and dA[1] > 0); res["C"] = dict(ok=okC, sigma=int(sg), a=float(c), wide=float(tab[32][0]))
    o += ["", "## C. 月ごとの細かい模様", "", "奇数年と偶数年の予測（九州の陸）：" + "、".join(f"σ {x}：a {y[0]:.2f}・誤差 {y[1]:.2f}" for x, y in tab.items()) + f"。選んだ組：σ＝{sg}画素、a＝{c:.2f}", "", "2019年以前のTerra・Aquaの月ごとの雲頻度との相関（周囲10 kmとの差、6か月×2時刻の平均）：", "", "|山域|5〜10月の地図|月の地図|差|なめらかな月の偏りだけ|", "|---|---:|---:|---:|---:|", *(f"|{x['name']}|{x.season:.3f}|{x.month:.3f}|{x.month - x.season:+.3f}|{x.wide:.3f}|" for _, x in K.iterrows()), f"|**九州5山域の平均**|{K.season.mean():.3f}|{K.month.mean():.3f}|{dK.mean():+.3f}|{K.wide.mean():.3f}|", f"|29山域の平均|{g_.season.mean():.3f}|{g_.month.mean():.3f}|{dA[0]:+.4f}（{dA[1]:+.4f}〜{dA[2]:+.4f}）、{dA[3]}/{dA[4]}|{g_.wide.mean():.3f}|", "", "月ごと（九州5山域の平均）：", "", "|月|" + "|".join(f"{m}月" for m in MS) + "|", "|---|" + "---:|" * 6, *(f"|{n_}|" + "|".join(f"{x:.3f}" for x in R[R.kyushu].groupby("m")[c_].mean()) + "|" for n_, c_ in (("5〜10月の地図", "season"), ("月の地図", "month")))]
    u = R.copy(); u["rs"] = u.ref_mean - u.groupby(["region", "t"]).ref_mean.transform("mean"); u["ms"] = u.map_mean - u.groupby(["region", "t"]).map_mean.transform("mean"); o += ["", f"山域の平均の季節変化の相関：九州 {np.corrcoef(u[u.kyushu].rs, u[u.kyushu].ms)[0, 1]:.2f}、29山域 {np.corrcoef(u.rs, u.ms)[0, 1]:.2f}（MODISは上空の雲も含む）", "", f"→ **{'採用' if okC else '採用しない（なめらかな月の偏りだけを使う）'}**"]
    Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/months.csv", index=False); json.dump(res, open("res/verdict.json", "w"), indent=1); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))



def field(P, r, w, L, k, tgt=None, ex=40): return region(P if tgt is None else tgt, P, r, w, L, k, ex)


def setup():
    """Stations with their May-October and monthly truth, the adopted regional term, and the smooth monthly layers."""
    import kyushu_budget as kb
    q = np.load("p/px.npz"); s, a = kb.stations(); s = s.reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); f_ = PA + PB * np.clip(s.z.to_numpy() / 1000, 0, 2); r = s.pi.to_numpy() - f_; w1 = np.ones(len(s)); g = field(P, r, w1, 75, 1); W, Hh = monthly(); W, Hh = [full(x, q) for x in W], [full(x, q) for x in Hh]; pw, ph = pub("warm", "warm_high"); mw, mh = np.mean(W, 0), np.mean(Hh, 0)
    W = [np.clip(pw + .78 * smooth(x - mw, 32), 0, 1) for x in W]; Hh = [np.clip(ph + smooth(x - mh, 32), 0, 1) for x in Hh]; t = a[a.h.isin([9, 15])].pivot_table(index="STATION", columns="m", values="mean").reindex(s.STATION)[list(MS)].to_numpy(); return q, s, P, f_, r, w1, g, W, Hh, pw, ph, t


def sample(x, P): return np.array([np.nanmean(x[i - 1:i + 2, j - 1:j + 2]) for i, j in ((int((sj.N - a) / sj.D), int((b - sj.W) / sj.D)) for a, b in P)])


def second():
    """Second attempt for the months: regional term month by month, with or without the satellite's monthly values."""
    rng = np.random.default_rng(0); q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = setup(); ky = s.ky.to_numpy(); box = (s.lat.astype(int).astype(str) + "_" + s.lon.astype(int).astype(str)).to_numpy(); wm, hm = (np.stack([sample(x, P) for x in X], 1) for X in (W, Hh)); ok = np.isfinite(t).all(1); P1, w = P[ok], np.ones(int(ok.sum()))
    def boot(d, b, n=10000): u = np.unique(b); S, N = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (n, len(u))); v = S[i].sum(1) / N[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])
    base = wm + hm * (f_ + g)[:, None]; dl = np.array([np.median(((t - base) / hm)[ok & ~ky, m]) for m in range(6)]); rm = (t - base) / hm - dl; g1 = np.stack([field(P1, rm[ok, m], w, 75, 1, P) for m in range(6)], 1); E1 = np.clip(base + hm * (dl + g1), 0, 1); sea = np.clip(s.warm.to_numpy() + s.warm_high.to_numpy() * (f_ + g), 0, 1)[:, None]; an = t - t.mean(1, keepdims=True); nat = an[ok & ~ky].mean(0); g2 = np.stack([field(P1, (an - nat)[ok, m], w, 75, 1, P) for m in range(6)], 1); E2 = np.clip(sea + nat + g2, 0, 1); B0 = sea + nat; old = np.clip(s.warm.to_numpy() + s.warm_high.to_numpy() * f_, 0, 1)[:, None] + 0 * t
    er = {n: 100 * (x - t) for n, x in (("案1 衛星の月の値＋目視", E1), ("案2 目視だけ", E2), ("B0 5〜10月＋全国の季節変化", B0), ("V1.6の5〜10月のまま", old))}; mae = lambda n, k: float(abs(er[n][k & ok]).mean()); pick = min(list(er)[:2], key=lambda n: mae(n, ~ky)); d = {k: boot((abs(er[pick]) - abs(er[list(er)[2]])).mean(1)[m & ok], box[m & ok]) for k, m in (("ky", ky), ("rest", ~ky))}; go, nat_ = d["ky"][2] < 0, d["rest"][2] < 0; hill = s.z.to_numpy() >= 400
    o = ["# 九州の月ごとの総量：2回目", "", "手順：docs/KYUSHU_PLAN.md（Bの2回目）", "", f"6か月そろう地点：九州 {int((ky & ok).sum())}、九州以外 {int((~ky & ok).sum())}、うち標高400 m以上 {int((hill & ok).sum())}", "", "|方法|誤差：九州以外（選ぶため）|**九州**|標高400 m以上|" + "|".join(f"九州のずれ {m}月" for m in MS) + "|", "|---|" + "---:|" * 9, *(f"|{n}|{mae(n, ~ky):.2f}|**{mae(n, ky):.2f}**|{mae(n, hill):.2f}|" + "|".join(f"{v:+.1f}" for v in er[n][ky & ok].mean(0)) + "|" for n in er), "", f"選んだ案：{pick}", "", f"- B0との差：九州 {d['ky'][0]:+.2f}（{d['ky'][1]:+.2f}〜{d['ky'][2]:+.2f}）、九州以外 {d['rest'][0]:+.2f}（{d['rest'][1]:+.2f}〜{d['rest'][2]:+.2f}）", "", "標高400 m以上の月ごとのずれ：" + "、".join(f"{m}月 {v:+.1f}" for m, v in zip(MS, er[pick][hill & ok].mean(0))) + f"（V1.6のまま：" + "、".join(f"{v:+.1f}" for v in er["V1.6の5〜10月のまま"][hill & ok].mean(0)) + "）", "", f"→ **{('採用（全国の月の地図）' if nat_ else '採用（九州だけ）') if go else '採用しない'}**"]
    Path("res").mkdir(exist_ok=True); json.dump(dict(ok=bool(go), national=bool(nat_), pick=pick, delta=dl.tolist(), nat=nat.tolist()), open("res/verdict_second.json", "w"), ensure_ascii=False); Path("res/README_second.md").write_text("\n".join(o) + "\n"); print("\n".join(o))



MN = ("may", "jun", "jul", "aug", "sep", "oct")


def build(out):
    """Maps of the total estimate with the regional term, and of its six months (their mean equals the May-October map); errors with the stations within 40 km left out."""
    import rasterio as rio, rasterio.shutil  # noqa: F401
    from scipy.ndimage import map_coordinates as mc
    q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = setup(); ky, hill = s.ky.to_numpy(), s.z.to_numpy() >= 400; ok = np.isfinite(t).all(1); P1, w = P[ok], np.ones(int(ok.sum())); wm, hm = (np.stack([sample(x, P) for x in X], 1) for X in (W, Hh)); base = wm + hm * (f_ + g)[:, None]; dl = np.array([np.median(((t - base) / hm)[ok & ~ky, m]) for m in range(6)]); rm = (t - base) / hm - dl
    g1 = np.stack([field(P1, rm[ok, m], w, 75, 1, P) for m in range(6)], 1); E = base + hm * (dl + g1); sea = np.clip(s.warm.to_numpy() + s.warm_high.to_numpy() * (f_ + g), 0, 1); Ec = np.clip(E + (sea - E.mean(1))[:, None], 0, 1); T = s["T"].to_numpy(); old = s.warm.to_numpy() + s.warm_high.to_numpy() * f_; isl = s.isl.to_numpy(); rows, rm_ = [], []
    for n, m in (("Kyushu (30-34N)", ky), ("Kyushu, 400 m or higher", ky & hill), ("Nansei Islands (south of 30N)", isl), ("rest of Japan", ~ky & ~isl), ("all stations at 400 m or higher", hill), ("all stations", np.ones(len(s), bool))):
        rows.append(dict(stations=n, n=int(m.sum()), v1_6_mean_absolute_error_points=round(float(100 * abs(old - T)[m].mean()), 2), v1_6_bias_points=round(float(100 * (old - T)[m].mean()), 2), v1_7_mean_absolute_error_points=round(float(100 * abs(sea - T)[m].mean()), 2), v1_7_bias_points=round(float(100 * (sea - T)[m].mean()), 2))); k = m & ok
        rm_.append(dict(stations=n, n=int(k.sum()), may_october_map_mean_absolute_error_points=round(float(100 * abs(sea[:, None] - t)[k].mean()), 2), monthly_map_mean_absolute_error_points=round(float(100 * abs(Ec - t)[k].mean()), 2), before_matching_the_may_october_mean=round(float(100 * abs(np.clip(E, 0, 1) - t)[k].mean()), 2), **{f"bias_{a}": round(float(100 * (Ec - t)[k, j].mean()), 1) for j, a in enumerate(MN)}))
    o = Path(out); o.mkdir(exist_ok=True); A, B = pd.DataFrame(rows), pd.DataFrame(rm_); A.to_csv(o / "validation_total_estimate.csv", index=False); B.drop(columns="before_matching_the_may_october_mean").to_csv(o / "validation_total_by_month.csv", index=False); print("OUT", A.to_string().replace("\n", "\nOUT ")); print("OUT", B.to_string().replace("\n", "\nOUT "))
    la, lo = np.arange(46, 23.9, -.05), np.arange(122, 147.1, .05); N = np.stack(np.meshgrid(la, lo, indexing="ij"), -1).reshape(-1, 2); I, J = np.meshgrid((np.arange(sj.NR) + .5) * sj.D / .05, (np.arange(sj.NC) + .5) * sj.D / .05, indexing="ij"); up = lambda v: mc(v.reshape(len(la), len(lo)).astype(np.float32), [I, J], order=1).astype(np.float32)  # noqa: E731
    G = up(field(P, r, w1, 75, 1, N, 0)); GM = [up(field(P1, rm[ok, m], w, 75, 1, N, 0)) for m in range(6)]
    with rio.open("z16/kiri_slope_cloud_500m_quality.tif") as x: z = x.read(4).astype(np.float32) * 20; ck = x.read(1)
    pi = PA + PB * np.clip(z / 1000, 0, 2) + G; tot = np.clip(pw + ph * pi, 0, 1); X = [W[m] + Hh[m] * (pi + dl[m] + GM[m]) for m in range(6)]; d = tot - np.mean(X, 0); X = [np.clip(x + d, 0, 1) for x in X]; v = np.isfinite(tot); ot = np.clip(pw + ph * (PA + PB * np.clip(z / 1000, 0, 2)), 0, 1)
    print("OUT share under high cloud: range %.2f-%.2f; regional term %.3f to %.3f; shift to match the May-October mean: mean %.2f sd %.2f points; mean of months minus the May-October map: max %.3f points" % (np.nanmin(np.where(v, pi, np.nan)), np.nanmax(np.where(v, pi, np.nan)), np.nanmin(np.where(v, G, np.nan)), np.nanmax(np.where(v, G, np.nan)), 100 * np.nanmean(d), 100 * np.nanstd(d), 100 * np.nanmax(abs(np.mean(X, 0) - tot)[v])))
    hl = v & (z >= 200); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K = np.zeros(z.shape, bool); K[np.ix_((lat > 30) & (lat < 34), (lon > 129) & (lon < 132.2))] = True; K &= v
    for n, m in (("Japan", v), ("Kyushu", K), ("Kyushu above 600 m", K & (z >= 600))): c = 100 * (tot - ot)[m]; print("OUT", n, "pixels", int(m.sum()), "total %.1f%% (V1.6 %.1f%%), change %.2f sd %.2f, range %.1f to %.1f; months" % (100 * tot[m].mean(), 100 * ot[m].mean(), c.mean(), c.std(), c.min(), c.max()), [round(float(100 * x[m].mean()), 1) for x in X])
    a, b = sj.local_diff(np.where(v, ot, np.nan), z, hl), sj.local_diff(np.where(v, tot, np.nan), z, hl); k = np.isfinite(a + b); rk = lambda x: pd.Series(x).rank().to_numpy(); k2 = v & (ck == 1); tq = lambda x: x >= np.quantile(x, .75); print("OUT equal-elevation differences V1.6-V1.7 r %.3f; checked cells: rank correlation total V1.6-V1.7 %.3f, warm-total %.3f, top quarter of warm kept %.3f" % (np.corrcoef(a[k], b[k])[0, 1], np.corrcoef(rk(ot[k2]), rk(tot[k2]))[0, 1], np.corrcoef(rk(pw[k2]), rk(tot[k2]))[0, 1], (tq(pw[k2]) & tq(tot[k2])).sum() / tq(pw[k2]).sum()))  # noqa: E731
    for name, B_, D_ in (("kiri_slope_cloud_500m_total_estimate.tif", (tot, tot - pw), ("total_low_cloud_estimate", "part_estimated_under_high_cloud")), ("kiri_slope_cloud_500m_total_by_month.tif", X, [f"total_{m}" for m in MN])):
        with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(B_), dtype="uint16", crs="EPSG:4326", transform=rio.transform.from_origin(sj.W, sj.N, sj.D, sj.D), nodata=65535, compress="deflate") as x:
            for i, (b, d_) in enumerate(zip(B_, D_), 1): x.write(np.where(np.isfinite(b), np.round(np.clip(np.nan_to_num(b), 0, 1) * 1e4), 65535).astype(np.uint16), i); x.set_band_description(i, d_)
            x.scales = [1e-4] * len(B_)
        rio.shutil.copy("t.tif", o / name, driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")
    import matplotlib; matplotlib.use("Agg")  # noqa: E702
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap as LC
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 13}); SEQ = LC.from_list("s", ["#f1f5fb", "#b7d0f1", "#6fa3e4", "#2a6fc9", "#123f7a"]); DIV = LC.from_list("d", ["#2a6fc9", "#a9c6ee", "#e9e9e6", "#f0b493", "#c2551b"]); s_ = np.s_[int((34.1 - 0) * -200 + 9200):int(9200 - 30.1 * 200), int((129.2 - 122) * 200):int((132.2 - 122) * 200)]; fig, ax = plt.subplots(2, 4, figsize=(20, 14.5), layout="constrained"); M = [100 * np.where(v, x, np.nan)[s_] for x in X]; lim = np.nanquantile(np.stack(M), [.005, .995])
    for a, x, m in zip(ax.ravel()[[0, 1, 2, 4, 5, 6]], M, range(5, 11)): im = a.imshow(x, cmap=SEQ, vmin=lim[0], vmax=lim[1], aspect=1.18, interpolation="nearest"); a.set_title(f"{m}月", loc="left"); a.axis("off")
    fig.colorbar(im, ax=ax[:, :3], shrink=.5, label="低い雲の総量の推定（昼、%）", location="bottom")
    a = ax[0, 3]; x = 100 * np.where(v, tot, np.nan)[s_]; im = a.imshow(x, cmap=SEQ, vmin=lim[0], vmax=lim[1], aspect=1.18, interpolation="nearest"); a.set_title("5〜10月の平均", loc="left"); a.axis("off"); a = ax[1, 3]; x = 100 * np.where(v, tot - ot, np.nan)[s_]; im = a.imshow(x, cmap=DIV, vmin=-8, vmax=8, aspect=1.18, interpolation="nearest"); a.set_title("5〜10月：V1.6からの変化", loc="left"); a.axis("off"); fig.colorbar(im, ax=a, shrink=.7, label="ポイント", location="bottom"); Path("pv").mkdir(exist_ok=True); fig.savefig("pv/kyushu.png", dpi=62)


if __name__ == "__main__": counts(sys.argv[2]) if sys.argv[1] == "counts" else second() if sys.argv[1] == "second" else build(sys.argv[2]) if sys.argv[1] == "build" else score()
