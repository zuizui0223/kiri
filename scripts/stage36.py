"""Stage 36 (docs/REALFOG36_PLAN.md): slope | use | rebuild | pairs. Evidence for the use and the publication of the fog map."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
from scipy.stats import t as tt, norm
O = Path("s36"); O.mkdir(exist_ok=True); lo, si = (lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))), (lambda x: 1 / (1 + np.exp(-x))); G1 = lambda p: (lambda q: q[0] if len(q) == 1 else sys.exit(f"{p}: {q}"))(glob.glob(p, recursive=True))  # noqa: E731
A = dict(Karuizawa=(4.86, 4.11), Nikko=(8.57, 8.32), Ibuki=(39.0, 28.1), Unzen=(5.82, 8.79), Aso=(17.8, 19.3), Tsurugi=(34.8, 30.6), Kawaguchiko=(1.35, 3.22), Matsumoto=(.7, .28), Suwa=(.42, .5), Oyama=(30., 33.3), Rokko=(16.2, 12.8), Yashima=(21.2, 11.8), Sugadaira=(2.26, 2.82), Akagi=(15.0, 29.3))
C = dict(Yakushima=(.341, .485), Aso=(.128, .111), Kirishima=(.342, .339), Kuju=(.166, .225), Karasugasen=(.299, .201), Daisenji=(.329, .279), Hiruzen=(.147, .150), Hotaka=(.215, .264), Hiuchi=(.304, .407), Hiuchigatake=(.165, .248), Tateyama=(.335, .335))
BOX = {"屋久島": (30.1, 30.5, 130.3, 130.72), "霧島": (31.8, 32.02, 130.72, 131.0), "阿蘇": (32.7, 33.0, 130.9, 131.22), "九重": (33.0, 33.18, 131.12, 131.4), "雲仙": (32.68, 32.85, 130.2, 130.4), "九州山地 北（国見岳・市房山）": (32.25, 32.68, 130.75, 131.25), "九州山地 南（尾鈴・石堂山）": (32.0, 32.4, 131.1, 131.55), "祖母・傾・大崩": (32.6, 32.95, 131.28, 131.7), "大隅（高隈・肝属）": (31.1, 31.62, 130.7, 131.15), "鰐塚": (31.6, 31.95, 131.1, 131.45), "脊振": (33.3, 33.55, 130.15, 130.55), "多良": (32.9, 33.1, 130.0, 130.2), "英彦山・釈迦岳": (33.15, 33.6, 130.75, 131.05), "由布・鶴見": (33.2, 33.4, 131.32, 131.55), "紫尾・出水": (31.9, 32.2, 130.2, 130.5)}


def slope():
    g = np.random.default_rng(36); ok = []
    for n, D, k in (("A measured, 14", A, .01), ("C photographed slopes, 11", C, 1.)):
        v = np.array(list(D.values())) * k; y, x = lo(v[:, 0]), lo(v[:, 1]); b, a = np.polyfit(x, y, 1); B = []
        for _ in range(5000):
            j = g.integers(0, len(x), len(x))
            if len(set(j)) > 3: B.append(np.polyfit(x[j], y[j], 1)[0])
        q = np.quantile(B, [.025, .975]); p = bool(q[0] <= 1 <= q[1] and .7 <= b <= 1.3); ok.append(p); print("OUT E2", n, "| slope %.2f (%.2f to %.2f)" % (b, *q), "| mean difference %.2f" % (y - x).mean(), "| habit against the map value, correlation %.2f" % np.corrcoef(y - x, x)[0, 1], p)
    print("OUT E2", all(ok))


def layers():
    """climate (p2 layers) and the fog map on the same 500 m cells of 600 m and more"""
    L = np.load(G1("lay/**/layers.npz")); k = L["z"] >= 600; i, j = L["i"][k].astype(int), L["j"][k].astype(int); D = pd.DataFrame({c: L[c][k] for c in ("z", "tas_jja", "tas_djf", "pr_jja", "pr_djf")}); D["i"], D["j"], D["la"], D["lo"] = i, j, 46 - (i + .5) * .005, 122 + (j + .5) * .005; rd = lambda n: rio.open(G1(f"new/**/RealFog_Japan_v1.3-rc2_{n}.tif")).read()[:, i, j].astype(float) * 1e-4  # noqa: E731
    f, r, u = rd("fog"), rd("range68"), rd("uncertainty_logodds"); D["fog"], D["fog_cold"], D["lo68"], D["hi68"], D["sd"] = f[0], f[1], r[0], r[1], u[0]; D = D[(D.fog < 1.01) & (D.lo68 < 1.01)].dropna().reset_index(drop=True); print("OUT cells", len(D), "sd", D.sd.describe()[["min", "50%", "max"]].round(2).to_dict()); return D


def glm(X, y, n=30):
    b = np.zeros(X.shape[1]); P = np.eye(X.shape[1]) * 1e-4
    for _ in range(n): p = si(X @ b); w = np.maximum(p * (1 - p), 1e-6); s = np.linalg.solve((X * w[:, None]).T @ X + P, X.T @ (y - p) - P @ b); b = b + np.clip(s, -3, 3)
    return b, np.linalg.inv((X * w[:, None]).T @ X + P), y - si(X @ b)


def use():
    D = layers(); D["L"] = lo(D.fog); D["m"] = (D.la // .2).astype(int) * 10000 + (D.lo // .2).astype(int); q = D.groupby("m").z.agg(["size", "min", "max"]); D = D[D.m.isin(q.index[(q["size"] >= 20) & (q["max"] - q["min"] >= 200)])].reset_index(drop=True); Z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    D["z1"], D["t1"] = Z(D.z), Z(D.tas_jja); D["z2"] = D.z1 ** 2; K = D[["z1", "z2", "t1"]].assign(c=1.).to_numpy(); res = D.L - K @ np.linalg.lstsq(K, D.L, rcond=None)[0]; S = float(res.std()); print("OUT mountains (0.2 degree)", D.m.nunique(), "| fog not explained by height and temperature, sd %.2f log-odds" % S); ky = D.la.between(30, 34) & D.lo.between(129, 132.2); by = {m: x.index.to_numpy() for m, x in D.groupby("m")}; KY = np.array(sorted(D.m[ky].unique())); AL = np.array(sorted(by)); g = np.random.default_rng(3603); R = []; L, V = D.L.to_numpy(), D[["z1", "z2", "t1"]].to_numpy()
    for where, pool, M in (("Japan", AL, 10), ("Japan", AL, 20), ("Japan", AL, 40), ("Kyushu", KY, len(KY))):
        for e, om in (("none", 1.), ("odds x2", 2.), ("odds x3", 3.)):
            b = np.log(om) / S; r = []
            for _ in range(1000):
                ms = g.choice(pool, M, False); ix = np.concatenate([g.choice(by[m], 10, len(by[m]) < 10) for m in ms]); c = np.repeat(np.arange(M), 10); f = L[ix]; true = f + g.normal(0, .46, M)[c] + g.normal(0, .27, len(ix)); v = V[ix]; eta = b * (true - f.mean()) + .5 * v[:, 0] - .3 * v[:, 1] + .3 * v[:, 2] + g.normal(0, .5, M)[c]; y = (g.random(len(ix)) < si(eta - np.median(eta) - .4)).astype(float)
                X = np.column_stack([f - f.mean(), v, np.ones(len(ix))]); h, W, rs = glm(X, y); s = np.zeros((M, X.shape[1])); np.add.at(s, c, X * rs[:, None]); CR = W @ (s.T @ s) @ W * M / (M - 1) * (len(y) - 1) / (len(y) - X.shape[1]); r.append((h[0], 2 * tt.sf(abs(h[0]) / np.sqrt(CR[0, 0]), M - 1), 2 * norm.sf(abs(h[0]) / np.sqrt(W[0, 0]))))
            r = np.array(r); R.append(dict(where=where, mountains=M, effect=e, right=float((r[:, 1] < .05).mean()), wrong=float((r[:, 2] < .05).mean()), ratio=float(np.median(r[:, 0]) / b) if b else np.nan, sign=float((r[:, 0] > 0).mean()))); print("OUT E3", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R[-1].items()}, flush=True)
    R = pd.DataFrame(R); R.to_csv(O / "use.csv", index=False); n = R[R.effect.eq("none") & (R.mountains >= 20)]; w = R[R.effect.ne("none")]; print("OUT E3 false positives", n[["where", "mountains", "right"]].values.tolist(), "ratio", w.ratio.round(2).tolist(), bool((n.right <= .075).all() and w.ratio.between(.8, 1.2).all()))


def rebuild():
    """every layer of a second build against the stored one"""
    a, b = (sorted(glob.glob(f"{d}/**/*.tif", recursive=True)) for d in ("v13", "stored")); n = lambda v: [Path(f).name for f in v]; assert n(a) == n(b) and len(a) >= 10, (n(a), n(b)); bad = 0  # noqa: E731
    for f, h in zip(a, b): x, y = rio.open(f).read(), rio.open(h).read(); d = int((x != y).sum()); bad += d; print("OUT E4", Path(f).name, x.shape, "different values", d, "largest", int(np.abs(x.astype(int) - y.astype(int)).max()))
    print("OUT E4 layers", len(a), "different values", bad, bad == 0)


def pairs():
    D = layers(); W = {}
    for n, f, b in (("warm", "kiri_slope_cloud_500m.tif", 1), ("total", "kiri_slope_cloud_500m_total_estimate.tif", 1), ("winter", "kiri_slope_cloud_500m_nov_apr_day.tif", 3), ("night", "kiri_slope_cloud_500m_night.tif", 3)):
        with rio.open(G1(f"z21/**/{f}")) as g: a = g.read(b).astype(float); r, c = rio.transform.rowcol(g.transform, D.lo.to_numpy(), D.la.to_numpy()); v = a[np.array(r), np.array(c)]; D[n] = np.where(np.isin(v, [g.nodata, -32768, 65535]), np.nan, v * 1e-4); print("OUT layer", n, g.descriptions[b - 1])
    rows = []
    for a, (s, n, w, e) in BOX.items(): q = D[D.la.between(s, n) & D.lo.between(w, e)]; q = q.assign(band=(q.z // 100 * 100).astype(int)); x = q.groupby("band").agg(px=("z", "size"), **{c: (c, "median") for c in ("z", "tas_jja", "tas_djf", "pr_jja", "pr_djf", "warm", "total", "winter", "night", "fog", "lo68", "hi68", "fog_cold")}).reset_index(); rows.append(x[x.px >= 20].assign(area=a))
    T = pd.concat(rows, ignore_index=True); T.to_csv(O / "areas.csv", index=False); P = []
    for b, x in T.groupby("band"):
        x = x.sort_values("warm", ascending=False).reset_index(drop=True)
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                u, v = x.loc[i], x.loc[j]; P.append(dict(band=b, more=u.area, less=v.area, dT=u.tas_jja - v.tas_jja, dTw=u.tas_djf - v.tas_djf, rain=u.pr_jja / v.pr_jja - 1, cloud_more=100 * u.warm, cloud_less=100 * v.warm, d=100 * (u.warm - v.warm), total=100 * (u.total - v.total), winter=100 * (u.winter - v.winter), night=100 * (u.night - v.night), fog_more=100 * u.fog, fog_less=100 * v.fog, apart=bool(u.lo68 > v.hi68), px=int(min(u.px, v.px))))
    P = pd.DataFrame(P); k = P[(P.dT.abs() <= .5) & (P.dTw.abs() <= 1) & (P.d >= 5)].copy(); k["rain_ok"] = k.rain.abs() <= .15; k["fog_same"] = k.fog_more > k.fog_less; k = k.sort_values(["rain_ok", "d"], ascending=False); k.to_csv(O / "pairs.csv", index=False); print("OUT E6 area x band", len(T), "pairs", len(P), "chosen", len(k), "rain also", int(k.rain_ok.sum()), "fog the same direction", int(k.fog_same.sum())); pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); print("OUT " + k.round(2).to_string(index=False).replace("\n", "\nOUT ")); print("OUT " + T.round(3).to_string(index=False).replace("\n", "\nOUT "))


def use2():
    """F1: the standard error from leaving out one mountain at a time; the true contrast equal to the map, or 0.68 of it"""
    D = layers(); D["L"] = lo(D.fog); D["m"] = (D.la // .2).astype(int) * 10000 + (D.lo // .2).astype(int); q = D.groupby("m").z.agg(["size", "min", "max"]); D = D[D.m.isin(q.index[(q["size"] >= 20) & (q["max"] - q["min"] >= 200)])].reset_index(drop=True); Z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    D["z1"], D["t1"] = Z(D.z), Z(D.tas_jja); D["z2"] = D.z1 ** 2; K = D[["z1", "z2", "t1"]].assign(c=1.).to_numpy(); S = float((D.L - K @ np.linalg.lstsq(K, D.L, rcond=None)[0]).std()); ky = D.la.between(30, 34) & D.lo.between(129, 132.2); by = {m: x.index.to_numpy() for m, x in D.groupby("m")}; KY, AL = np.array(sorted(D.m[ky].unique())), np.array(sorted(by)); g = np.random.default_rng(3607); R = []; L, V = D.L.to_numpy(), D[["z1", "z2", "t1"]].to_numpy()
    for where, pool, M in (("Japan", AL, 10), ("Japan", AL, 20), ("Japan", AL, 40), ("Kyushu", KY, len(KY))):
        for e, om in (("none", 1.), ("odds x2", 2.), ("odds x3", 3.)):
            for sl in ((1.,) if om == 1 else (1., .68)):
                b = np.log(om) / S; r = []
                for _ in range(2000 if om == 1 else 600):
                    ms = g.choice(pool, M, False); ix = np.concatenate([g.choice(by[m], 10, len(by[m]) < 10) for m in ms]); c = np.repeat(np.arange(M), 10); f = L[ix]; true = f.mean() + sl * (f - f.mean()) + g.normal(0, .46, M)[c] + g.normal(0, .27, len(ix)); v = V[ix]; eta = b * (true - f.mean()) + .5 * v[:, 0] - .3 * v[:, 1] + .3 * v[:, 2] + g.normal(0, .5, M)[c]; y = (g.random(len(ix)) < si(eta - np.median(eta) - .4)).astype(float)
                    X = np.column_stack([f - f.mean(), v, np.ones(len(ix))]); h = glm(X, y)[0]; J = np.array([glm(X[c != k], y[c != k], 12)[0][0] for k in range(M)]); se = np.sqrt((M - 1) / M * ((J - h[0]) ** 2).sum()); r.append((h[0], 2 * tt.sf(abs(h[0]) / se, M - 1)))
                r = np.array(r); R.append(dict(where=where, mountains=M, effect=e, contrast=sl, found=float((r[:, 1] < .05).mean()), ratio=float(np.median(r[:, 0]) / b) if b else np.nan, sign=float((r[:, 0] > 0).mean()))); print("OUT F1", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R[-1].items()}, flush=True)
    R = pd.DataFrame(R); R.to_csv(O / "use2.csv", index=False); n = R[R.effect.eq("none") & (R.mountains >= 20)]; print("OUT F1 false positives", n[["where", "mountains", "found"]].values.tolist(), bool((n.found <= .075).all()))


def pairs2():
    D = layers(); W = {}
    for n, f, b in (("warm", "kiri_slope_cloud_500m.tif", 1), ("total", "kiri_slope_cloud_500m_total_estimate.tif", 1), ("winter", "kiri_slope_cloud_500m_nov_apr_day.tif", 3), ("night", "kiri_slope_cloud_500m_night.tif", 3)):
        with rio.open(G1(f"z21/**/{f}")) as g: a = g.read(b).astype(float); r, c = rio.transform.rowcol(g.transform, D.lo.to_numpy(), D.la.to_numpy()); v = a[np.array(r), np.array(c)]; D[n] = np.where(np.isin(v, [g.nodata, -32768, 65535]), np.nan, v * 1e-4)
    D["area"] = ""
    for a, (s, n, w, e) in BOX.items(): D.loc[D.area.eq("") & D.la.between(s, n) & D.lo.between(w, e), "area"] = a
    D = D[D.area.ne("")]; D["u"], D["v"], D["band"] = (D.la // .05).astype(int), (D.lo // .05).astype(int), (D.z // 100 * 100).astype(int); T = D.groupby(["area", "u", "v", "band"]).agg(px=("z", "size"), **{c: (c, "median") for c in ("la", "lo", "z", "tas_jja", "tas_djf", "pr_jja", "pr_djf", "warm", "total", "winter", "night", "fog", "lo68", "hi68", "fog_cold")}).reset_index(); T = T[T.px >= 10].reset_index(drop=True); P = []
    for b, x in T.groupby("band"):
        m = x.merge(x, on="band", suffixes=("_a", "_b")); m = m[(m.area_a != m.area_b) & ((m.tas_jja_a - m.tas_jja_b).abs() <= .5) & ((m.tas_djf_a - m.tas_djf_b).abs() <= 1) & ((m.pr_jja_a / m.pr_jja_b - 1).abs() <= .15) & (m.warm_a - m.warm_b >= .05)]; P.append(m)
    P = pd.concat(P, ignore_index=True); P["d"] = 100 * (P.warm_a - P.warm_b); P = P.sort_values("d", ascending=False); n, K = {}, []
    for r in P.itertuples():
        a, b = (r.area_a, r.u_a, r.v_a), (r.area_b, r.u_b, r.v_b)
        if n.get(a, 0) < 2 and n.get(b, 0) < 2 and len(K) < 12: K.append(r.Index); n[a], n[b] = n.get(a, 0) + 1, n.get(b, 0) + 1
    print("OUT F2 places", len(T), "pairs that meet the rule", len(P), "areas", sorted(set(P.area_a) | set(P.area_b))); C = P.groupby(["area_a", "area_b"]).size().sort_values(ascending=False); print("OUT F2 by areas " + C.head(15).to_string().replace("\n", "\nOUT    ")); print("OUT F2 all pairs: fog of the map in the same direction %.2f, winter cloud %.2f, night cloud %.2f" % ((P.fog_a > P.fog_b).mean(), (P.winter_a > P.winter_b).mean(), (P.night_a > P.night_b).mean())); P.to_csv(O / "pairs5km_all.csv", index=False); K = P.loc[K]; K.to_csv(O / "pairs5km.csv", index=False)
    for r in K.itertuples(): print("OUT F2", int(r.band), "|", r.area_a, "%.3f %.3f" % (r.la_a, r.lo_a), "|", r.area_b, "%.3f %.3f" % (r.la_b, r.lo_b), "| summer T %.1f %.1f winter T %.1f %.1f rain JJA %.0f %.0f" % (r.tas_jja_a, r.tas_jja_b, r.tas_djf_a, r.tas_djf_b, r.pr_jja_a, r.pr_jja_b), "| low cloud %.1f %.1f total %.1f %.1f winter %.1f %.1f night %.1f %.1f" % tuple(100 * v for v in (r.warm_a, r.warm_b, r.total_a, r.total_b, r.winter_a, r.winter_b, r.night_a, r.night_b)), "| fog %.1f (%.1f-%.1f) %.1f (%.1f-%.1f)" % tuple(100 * v for v in (r.fog_a, r.lo68_a, r.hi68_a, r.fog_b, r.lo68_b, r.hi68_b)))


if __name__ == "__main__":
    for a in sys.argv[1:]: {"slope": slope, "use": use, "rebuild": rebuild, "pairs": pairs, "use2": use2, "pairs2": pairs2}[a]()
