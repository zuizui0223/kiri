"""Kyushu, second round: share under high cloud that depends on the place, cause of the weak afternoon contrast, morning and afternoon totals (docs/KYUSHU2_PLAN.md). Aggregates only."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, kyushu_month as km
HB = ("0800", "1030", "1200", "1500")


def hours(q):
    """Hidden share by time of day (May-October mean of months)."""
    return [km.full(np.mean(km.monthly(hs=(h,), need=10)[1], 0), q) for h in range(4)]


def main():
    rng = np.random.default_rng(0); Path("res").mkdir(exist_ok=True); q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = km.setup(); T = s["T"].to_numpy(); w, hi = s.warm.to_numpy(), s.warm_high.to_numpy(); z = np.clip(s.z.to_numpy() / 1000, 0, 2); ky, hill = s.ky.to_numpy(), s.z.to_numpy() >= 400; al = np.ones(len(s), bool); D = km.km(P, P); box = (s.lat.astype(int).astype(str) + "_" + s.lon.astype(int).astype(str)).to_numpy(); o = ["# 九州の精度（2）：結果", "", "手順：docs/KYUSHU2_PLAN.md", ""]; res = {}
    def boot(d, b, n=10000): u = np.unique(b); S, N = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (n, len(u))); v = S[i].sum(1) / N[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])
    def loo(A, y):
        p = np.zeros(len(y))
        for i in range(len(y)): u = D[i] >= 40; c = np.linalg.lstsq(A[u], y[u], rcond=None)[0]; p[i] = A[i] @ c + km.region(P[i:i + 1], P[u], (y - A @ c)[u], np.ones(int(u.sum())), 75, 1)[0]
        return p
    # ---- A2
    pi = s.pi.to_numpy(); v = w / (1 - hi); one = np.ones(len(s)); A0, A1 = np.stack([one, z], 1), np.stack([one, z, v], 1); M = {"V1.7（標高＋地域、a・bは固定）": f_ + g, "標高＋地域（a・bも抜いて決める）": loo(A0, pi), "標高＋地域＋見えた低い雲の割合 v": loo(A1, pi)}; E = {k: 100 * (np.clip(w + hi * x, 0, 1) - T) for k, x in M.items()}; k0, k1 = "V1.7（標高＋地域、a・bは固定）", "標高＋地域＋見えた低い雲の割合 v"; d = abs(E[k1]) - abs(E[k0]); Da = {n: boot(d[m], box[m]) for n, m in (("全国", al), ("九州", ky), ("標高400 m以上", hill))}; c = np.linalg.lstsq(A1, pi, rcond=None)[0]; ub = np.unique(box); cs = []
    for _ in range(3000): ii = np.concatenate([np.flatnonzero(box == x) for x in rng.choice(ub, len(ub))]); cs.append(np.linalg.lstsq(A1[ii], pi[ii], rcond=None)[0][2])
    okA = Da["全国"][2] < 0 and Da["九州"][0] <= 0 and Da["標高400 m以上"][0] <= 0; res["A2"] = dict(ok=bool(okA), coef=c.tolist()); mae = lambda e, m: f"{abs(e[m]).mean():.2f}（{e[m].mean():+.2f}）"  # noqa: E731
    o += ["## A2. 隠れた時刻の割合 π は、見えた低い雲の割合で変わるか", "", f"144地点の回帰：π ＝ {c[0]:.3f} {c[1]:+.3f}×標高km {c[2]:+.3f}×v（v の係数の95%区間 {np.quantile(cs, .025):+.2f}〜{np.quantile(cs, .975):+.2f}）", "", "|式|誤差（ずれ）：全国144|九州22|標高400 m以上12|", "|---|---:|---:|---:|", *(f"|{k}|{mae(e, al)}|{mae(e, ky)}|{mae(e, hill)}|" for k, e in E.items()), "", "誤差の差（v を入れた式 − V1.7）：" + "、".join(f"{n} {x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）" for n, x in Da.items())]
    i, j = np.triu_indices(len(s), 1); near = (D[i, j] <= 75) & (abs(s.z.to_numpy()[i] - s.z.to_numpy()[j]) <= 150); dv, dp = (v[i] - v[j])[near], (pi[i] - pi[j])[near]; o += ["", f"近い地点の組（75 km以内、標高差150 m以内、{int(near.sum())}組）：v の差と π の差の相関 {np.corrcoef(np.r_[dv, -dv], np.r_[dp, -dp])[0, 1]:+.2f}、傾き {(dv * dp).sum() / (dv ** 2).sum():+.2f}", "", f"→ **{'採用' if okA else '採用しない'}**", ""]
    # ---- C2
    import kyushu_budget as kb
    _, a = kb.stations(); Th = np.stack([a[a.h == h].groupby("STATION")["mean"].mean().reindex(s.STATION).to_numpy() for h in (9, 15)], 1); H = hours(q); L = km.pub(*("warm_" + h for h in HB)); mix = lambda X: (.6 * X[0] + .4 * X[1], X[3]); wh, hh = (np.stack([km.sample(x, P) for x in mix(X)], 1) for X in (L, H)); base = wh + hh * (f_ + g)[:, None]; dl = np.array([np.median(((Th - base) / hh)[~ky, k]) for k in (0, 1)]); rm = (Th - base) / hh - dl; gh = np.stack([km.field(P, rm[:, k], one, 75, 1) for k in (0, 1)], 1); C = np.clip(base + hh * (dl + gh), 0, 1); sea = np.clip(w + hi * (f_ + g), 0, 1)[:, None]; nat = (Th - T[:, None])[~ky].mean(0); B0 = sea + nat; ec, eb = 100 * (C - Th), 100 * (B0 - Th); Dc = {n: boot((abs(ec) - abs(eb)).mean(1)[m], box[m]) for n, m in (("九州", ky), ("九州以外", ~ky), ("標高400 m以上", hill))}; df = lambda x: x[:, 1] - x[:, 0]; okC = Dc["九州"][2] < 0; res["C2"] = dict(ok=bool(okC), national=bool(Dc["九州以外"][2] < 0), delta=dl.tolist())  # noqa: E731
    o += ["## C2. 朝（9時）と昼すぎ（15時）の総量", "", f"目視の平均：九州 朝 {100 * Th[ky, 0].mean():.1f}%・昼すぎ {100 * Th[ky, 1].mean():.1f}%、九州以外 {100 * Th[~ky, 0].mean():.1f}%・{100 * Th[~ky, 1].mean():.1f}%、標高400 m以上 {100 * Th[hill, 0].mean():.1f}%・{100 * Th[hill, 1].mean():.1f}%。時刻の項 δ：朝 {dl[0]:+.2f}、昼すぎ {dl[1]:+.2f}", "", "|方法|九州：誤差|ずれ 朝|ずれ 昼すぎ|九州以外：誤差|標高400 m以上：誤差|「昼すぎ−朝」の地点間の相関：全国|九州|", "|---|" + "---:|" * 7]
    for n, x, e in (("時刻ごとの地図", C, ec), ("B0 V1.7の総量＋全国の時刻の差", B0, eb)): cr = lambda m: np.corrcoef(df(x)[m], df(Th)[m])[0, 1] if np.ptp(df(x)[m]) > 1e-6 else np.nan; o.append(f"|{n}|{abs(e[ky]).mean():.2f}|{e[ky, 0].mean():+.1f}|{e[ky, 1].mean():+.1f}|{abs(e[~ky]).mean():.2f}|{abs(e[hill]).mean():.2f}|{cr(al):.2f}|{cr(ky):.2f}|")  # noqa: E731
    o += ["", "誤差の差（時刻ごとの地図 − B0）：" + "、".join(f"{n} {x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）" for n, x in Dc.items()), "", f"→ **{('採用（全国）' if res['C2']['national'] else '採用（九州だけ）') if okC else '採用しない'}**", ""]
    contrast(o, res, H, L); Path("res/README.md").write_text("\n".join(o) + "\n"); json.dump(res, open("res/verdict.json", "w"), indent=1, default=float); print("\n".join(o))


def contrast(o, res, H, L):
    import fine100 as f, modis250 as md, modis250_pm as pm, kyushu_budget as kb
    f.RG.update(md.AR); R = []; am, pmm = (lambda X: X[1]), (lambda X: (X[2] + X[3]) / 2)  # noqa: E731
    def at(x, key): Hh, Wd, tr = f.grid(key); i, j = int(round((sj.N - tr.f) / sj.D)), int(round((tr.c - sj.W) / sj.D)); return np.repeat(np.repeat(x[i:i + Hh // 5, j:j + Wd // 5], 5, 0), 5, 1)
    for key in md.AR:
        if os.path.islink("m"): os.unlink("m")
        os.symlink("m2" if key in md.H14 else "m1", "m"); g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); O = dict(np.load(glob.glob(f"l/**/l_{key}.npz", recursive=True)[0])); V, _ = pm.viirs(key); base = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100)
        for tm, fn, (T, a, b) in (("朝10:30（Landsat、kiriの規則）", am, (g["ls"], g["ls_a"], g["ls_b"])), ("朝10:30（Landsat、CFMask）", am, (O["l8q"], O["l8q_a"], O["l8q_b"])), ("昼すぎ（VIIRS）", pmm, V)):
            w, h = at(fn(L), key), at(fn(H), key)
            for nm, x in (("見えた低い雲", w), ("見えた低い雲＋隠れた割合", w + h), ("隠れた割合だけ", h)):
                m = base & np.isfinite(x + T + a + b)
                if m.sum() < 5000: continue
                for band, dv in kb.BD[1:]:
                    y = kb.stats(x, T, a, b, m, dv)
                    if y: R.append(dict(region=key, kyushu=key in kb.KY, time=tm, x=nm, band=band, **y))
        print("OUT", key, flush=True)
    R = pd.DataFrame(R); R.round(4).to_csv("res/contrast.csv", index=False); o += ["## B2. 差の大きさ（500 m版の値の差1に対する、正解の差。1なら同じ大きさ）", "", "|時刻と正解|細かさ|地図の値|傾き：九州7山域|ほか36山域|雑音補正の相関：九州|ほか|地図の差のSD：九州（ポイント）|", "|---|---|---|---:|---:|---:|---:|---:|"]; pool = lambda x: np.average(x.r / np.sqrt(x.rel.clip(lower=1e-3)), weights=x.rel)  # noqa: E731
    for (tm, band, nm), d in R.groupby(["time", "band", "x"], sort=False): k, n = d[d.kyushu], d[~d.kyushu]; o.append(f"|{tm}|{band}|{nm}|{k.slope.mean():.2f}|{n.slope.mean():.2f}|{pool(k):.2f}|{pool(n):.2f}|{k.sd_map.mean():.2f}|"); res[f"B2 {tm} {band} {nm}"] = [float(k.slope.mean()), float(n.slope.mean())]



def hourslope():
    """Afternoon contrast against VIIRS for each hour of the GK2A layers (description only)."""
    import rasterio as rio, fine100 as f, modis250 as md, modis250_pm as pm, kyushu_budget as kb
    f.RG.update(md.AR); R = []
    with rio.open("z17/kiri_slope_cloud_hourly_500m.tif") as r: X = {h: np.where((a := r.read(r.descriptions.index(f"low_{h}00") + 1)) == -32768, np.nan, a * 1e-4).astype(np.float32) for h in ("10", "11", "12", "13", "14", "15")}
    X["Himawari 12"], X["Himawari 15"] = km.pub("warm_1200", "warm_1500"); X["250 m版"] = None
    import openland as ol
    def at(x, key): Hh, Wd, tr = f.grid(key); i, j = int(round((sj.N - tr.f) / sj.D)), int(round((tr.c - sj.W) / sj.D)); return np.repeat(np.repeat(x[i:i + Hh // 5, j:j + Wd // 5], 5, 0), 5, 1)
    for key in md.AR:
        if os.path.islink("m"): os.unlink("m")
        os.symlink("m2" if key in md.H14 else "m1", "m"); g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); V, _ = pm.viirs(key); Y = {k: at(x, key) if x is not None else ol.get("z17/kiri_slope_cloud_250m_early_afternoon.tif", 1, key) for k, x in X.items()}; m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100) & np.isfinite(sum(V) + sum(Y.values()))
        if m.sum() < 5000: continue
        for k, x in Y.items():
            for band, dv in kb.BD[1:]:
                y = kb.stats(x, *V, m, dv)
                if y: R.append(dict(region=key, kyushu=key in kb.KY, x=k, band=band, freq=100 * float(x[m].mean()), ref=100 * float(V[0][m].mean()), **y))
    R = pd.DataFrame(R); o = ["# 昼すぎの差の大きさと時刻（VIIRS、13時30分ごろ。記述）", "", "|地図|平均（%、九州）|傾き 2.5〜10 km：九州|ほか|傾き 500 m〜2.5 km：九州|ほか|地図の差のSD 2.5〜10 km：九州（ポイント）|", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in X: a, b = (R[(R.x == k) & (R.band == n)] for n in ("2.5〜10 km", "500 m〜2.5 km")); o.append(f"|{k if not k.isdigit() else 'GK2A ' + k + '時'}|{a[a.kyushu].freq.mean():.1f}|{a[a.kyushu].slope.mean():.2f}|{a[~a.kyushu].slope.mean():.2f}|{b[b.kyushu].slope.mean():.2f}|{b[~b.kyushu].slope.mean():.2f}|{a[a.kyushu].sd_map.mean():.2f}|")
    a = R[(R.x == "13") & (R.band == "2.5〜10 km") & R.kyushu]; o += ["", f"VIIRSの平均（九州）{a.ref.mean():.1f}%、本当の差のSD {a.sd_true.mean():.2f}ポイント"]; Path("res").mkdir(exist_ok=True); Path("res/README_hours.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def build(out):
    """Maps of the total low-cloud estimate at 09:00 and 15:00 (C2), all stations used."""
    import rasterio as rio, rasterio.shutil, kyushu_budget as kb  # noqa: F401
    from scipy.ndimage import map_coordinates as mc
    q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = km.setup(); _, a = kb.stations(); ky, hill, isl = s.ky.to_numpy(), s.z.to_numpy() >= 400, s.isl.to_numpy(); Th = np.stack([a[a.h == h].groupby("STATION")["mean"].mean().reindex(s.STATION).to_numpy() for h in (9, 15)], 1); T = s["T"].to_numpy(); mix = lambda X: (.6 * X[0] + .4 * X[1], X[3]); LW, HH = mix(km.pub(*("warm_" + h for h in HB))), mix(hours(q)); wh, hh = (np.stack([km.sample(x, P) for x in X], 1) for X in (LW, HH)); one = np.ones(len(s)); base = wh + hh * (f_ + g)[:, None]; dl = np.array([np.median(((Th - base) / hh)[~ky, k]) for k in (0, 1)]); rm = (Th - base) / hh - dl; gh = np.stack([km.field(P, rm[:, k], one, 75, 1) for k in (0, 1)], 1); C = np.clip(base + hh * (dl + gh), 0, 1); sea = np.clip(s.warm.to_numpy() + s.warm_high.to_numpy() * (f_ + g), 0, 1); B0 = sea[:, None] + (Th - T[:, None])[~ky].mean(0); R = []  # noqa: E731
    for n, m in (("Kyushu (30-34N)", ky), ("Nansei Islands (south of 30N)", isl), ("rest of Japan", ~ky & ~isl), ("all stations at 400 m or higher", hill), ("all stations", one > 0)): R.append(dict(stations=n, n=int(m.sum()), v1_8_mean_absolute_error_points=round(100 * abs(C - Th)[m].mean(), 2), bias_0900=round(100 * (C - Th)[m, 0].mean(), 2), bias_1500=round(100 * (C - Th)[m, 1].mean(), 2), v1_7_plus_mean_daily_change_mean_absolute_error_points=round(100 * abs(B0 - Th)[m].mean(), 2), correlation_of_1500_minus_0900=round(float(np.corrcoef((C[:, 1] - C[:, 0])[m], (Th[:, 1] - Th[:, 0])[m])[0, 1]), 2)))
    o = Path(out); o.mkdir(exist_ok=True); pd.DataFrame(R).to_csv(o / "validation_total_morning_afternoon.csv", index=False); print("OUT", pd.DataFrame(R).to_string().replace("\n", "\nOUT "))
    la, lo = np.arange(46, 23.9, -.05), np.arange(122, 147.1, .05); N = np.stack(np.meshgrid(la, lo, indexing="ij"), -1).reshape(-1, 2); I, J = np.meshgrid((np.arange(sj.NR) + .5) * sj.D / .05, (np.arange(sj.NC) + .5) * sj.D / .05, indexing="ij"); up = lambda v: mc(v.reshape(len(la), len(lo)).astype(np.float32), [I, J], order=1).astype(np.float32); G = up(km.field(P, r, w1, 75, 1, N, 0))  # noqa: E731
    with rio.open("z17/kiri_slope_cloud_500m_quality.tif") as x: z = x.read(4).astype(np.float32) * 20
    X = [np.clip(LW[k] + HH[k] * (km.PA + km.PB * np.clip(z / 1000, 0, 2) + G + dl[k] + up(km.field(P, rm[:, k], one, 75, 1, N, 0))), 0, 1) for k in (0, 1)]; v = np.isfinite(pw) & np.isfinite(X[0] + X[1]); print("OUT pixels", int(v.sum()), "of", int(np.isfinite(pw).sum())); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K = np.zeros(z.shape, bool); K[np.ix_((lat > 30) & (lat < 34), (lon > 129) & (lon < 132.2))] = True; K &= v
    for n, m0 in (("Japan", v), ("Kyushu", K)):
        for a_, b_ in ((0, 200), (200, 600), (600, 1000), (1000, 1500), (1500, 3800)):
            m = m0 & (z >= a_) & (z < b_)
            if m.sum() > 50: print("OUT", n, f"{a_}-{b_} m", int(m.sum()), "09 h %.1f, 15 h %.1f, difference %.1f (sd %.1f)" % (100 * X[0][m].mean(), 100 * X[1][m].mean(), 100 * (X[1] - X[0])[m].mean(), 100 * (X[1] - X[0])[m].std()))
    with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=2, dtype="uint16", crs="EPSG:4326", transform=rio.transform.from_origin(sj.W, sj.N, sj.D, sj.D), nodata=65535, compress="deflate") as x:
        for i, (b, d) in enumerate(zip(X, ("total_0900", "total_1500")), 1): x.write(np.where(v, np.round(np.nan_to_num(b) * 1e4), 65535).astype(np.uint16), i); x.set_band_description(i, d)
        x.scales = [1e-4, 1e-4]
    rio.shutil.copy("t.tif", o / "kiri_slope_cloud_500m_total_morning_afternoon.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")



def bases():
    """Old base of the early-afternoon map and the two candidates for 13:00, 500 m grid."""
    import rasterio as rio, composite as cp
    a, b = km.pub("warm_1200", "warm_1500"); p3 = (a + b) / 2; c1 = (2 * a + b) / 3
    with rio.open("z17/kiri_slope_cloud_hourly_500m.tif") as r: g = np.where((x := r.read(r.descriptions.index("low_1300") + 1)) == -32768, np.nan, x * 1e-4).astype(np.float32)
    return p3, {"c1 13時の内挿": c1, "c2 ＋GK2Aの13時": c1 + .5 * cp.hp(g - c1)}


def fine(a, tr, shape):
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    o = np.full(shape, np.nan, np.float32); reproject(a.astype(np.float32), o, src_transform=from_origin(sj.W, sj.N, sj.D, sj.D), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear); return o


def noon():
    """F2: the early-afternoon map with a base for 13:00, judged against VIIRS."""
    import fine100 as f, modis250 as md, modis250_pm as pm, kyushu_budget as kb, openland as ol, holdout12 as h
    f.RG.update(md.AR); rng = np.random.default_rng(0); p3, C = bases(); R = []; B = (("10 km以内", lambda x, m: x - f.box(x, m, (101, 101))), *kb.BD[1:])
    for key in md.AR:
        if os.path.islink("m"): os.unlink("m")
        os.symlink("m2" if key in md.H14 else "m1", "m"); g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); V, _ = pm.viirs(key); Hh, Wd, tr = f.grid(key); old = ol.get("z17/kiri_slope_cloud_250m_early_afternoon.tif", 1, key); Y = {"いま": old, **{k: old + fine(x - p3, tr, (Hh, Wd)) for k, x in C.items()}}; m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100) & np.isfinite(sum(V) + sum(Y.values()))
        if m.sum() < 5000: continue
        for k, x in Y.items():
            for band, dv in B:
                y = kb.stats(x, *V, m, dv)
                if y: R.append(dict(region=key, dev=key in md.A13, kyushu=key in kb.KY, x=k, band=band, **y))
        print("OUT", key, flush=True)
    R = pd.DataFrame(R); W = R[R.band == "10 km以内"].pivot(index="region", columns="x", values="r"); dev = R.groupby("region").dev.first(); ky = R.groupby("region").kyushu.first(); pick = max(C, key=lambda k: W.loc[dev, k].mean()); d = h.boot((W[pick] - W["いま"])[~dev].to_numpy(), rng); sl = lambda k, q: float(R[(R.x == k) & (R.band == "2.5〜10 km") & R.region.isin(q)].slope.mean()); T, K = list(dev.index[~dev]), list(ky.index[ky]); ok = d[1] > -.002 and all(abs(sl(pick, q) - 1) < abs(sl("いま", q) - 1) for q in (T, K))  # noqa: E731
    o = ["# 昼すぎの250 m版の土台を13時に合わせる（F2）", "", "手順：docs/KYUSHU2_PLAN.md。正解はVIIRS（13時30分ごろ）", "", "|地図|相関（10 km以内）：調整用13|確かめ用30|九州7|傾き 2.5〜10 km：確かめ用30|九州7|傾き 500 m〜2.5 km：確かめ用30|九州7|", "|---|" + "---:|" * 7]
    for k in ("いま", *C): s5 = lambda q: float(R[(R.x == k) & (R.band == "500 m〜2.5 km") & R.region.isin(q)].slope.mean()); o.append(f"|{k}|{W.loc[dev, k].mean():.4f}|{W.loc[~dev, k].mean():.4f}|{W.loc[K, k].mean():.4f}|{sl(k, T):.2f}|{sl(k, K):.2f}|{s5(T):.2f}|{s5(K):.2f}|")  # noqa: E731, B023
    o += ["", f"選んだ候補：{pick}。相関の差（確かめ用30山域）：{d[0]:+.4f}（{d[1]:+.4f}〜{d[2]:+.4f}）、{d[3]}/{d[4]}", "", f"→ **{'採用' if ok else '採用しない'}**"]; Path("res").mkdir(exist_ok=True); json.dump(dict(ok=bool(ok), pick=pick), open("res/verdict_noon.json", "w"), ensure_ascii=False); Path("res/README_noon.md").write_text("\n".join(o) + "\n"); print("\n".join(o)); return ok, C[pick] - p3


def noonmap(out, add):
    """Write the corrected 250 m map and its equal-elevation difference (same pixels as before)."""
    import rasterio as rio, rasterio.shutil  # noqa: F401
    N = "kiri_slope_cloud_250m_early_afternoon"; o = Path(out); o.mkdir(exist_ok=True)
    with rio.open("z17/kiri_slope_cloud_500m_quality.tif") as x: z = x.read(4).astype(np.float32) * 20
    dd = sj.local_diff(add, z, (z >= 200) & np.isfinite(add))
    for nm, a in ((N, add), (N + "_equal_elevation_difference", dd)):
        with rio.open(f"z17/{nm}.tif") as r: b, p, desc, nod = r.read(1), r.profile, r.descriptions[0], r.nodata; e = fine(a, r.transform, r.shape)
        v = b != nod; k = np.isfinite(e); n = np.where(v, np.clip(np.round(b.astype(np.float32) + np.where(k, e, 0) * 1e4), 0 if nod == 65535 else -32000, 10000 if nod == 65535 else 32000), nod).astype(b.dtype); c = (n.astype(np.float32) - b)[v] / 100; print("OUT", nm, "pixels", int(v.sum()), "without a change %.4f" % (v & ~k).sum().__truediv__(v.sum()), "change mean %.2f sd %.2f range %.1f to %.1f points" % (c.mean(), c.std(), c.min(), c.max()))
        with rio.open("t.tif", "w", driver="GTiff", width=p["width"], height=p["height"], count=1, dtype=b.dtype.name, crs=p["crs"], transform=p["transform"], nodata=nod, compress="deflate", tiled=True) as w: w.write(n, 1); w.set_band_description(1, desc); w.scales = [1e-4]
        rio.shutil.copy("t.tif", o / f"{nm}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")


def noonall(out):
    ok, add = noon()
    if ok: noonmap(out, add)


if __name__ == "__main__": c = sys.argv[1:2]; build(sys.argv[2]) if c == ["build"] else hourslope() if c == ["hours"] else noonall(sys.argv[2]) if c == ["noon"] else main()
