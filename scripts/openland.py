"""How much the cloud frequency is off on land without trees, judged by the forest part of the same 500 m pixel (docs/OPENLAND_PLAN.md). wc | score"""
import glob, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, holdout12 as h, modis250 as md, landsat57 as l5
CL = {"crop": (40,), "grass": (20, 30), "bare": (50, 60, 70, 100), "water": (80, 90, 95)}; NM = {"crop": "農地", "grass": "草地・低木", "bare": "裸地・市街地など"}


def wc():
    """Shares of the land classes on the 100 m grid of every area."""
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); f.RG.update(md.AR); Path("w").mkdir(exist_ok=True)
    for key in md.AR:
        H, W, tr = f.grid(key); _, w, s, e, n = f.RG[key]; O = {k: np.zeros((H, W), np.float32) for k in CL}
        for a in range(int(s // 3) * 3, int(np.ceil(n)), 3):
            for b in range(int(w // 3) * 3, int(np.ceil(e)), 3):
                if a + 3 <= s or b + 3 <= w or a >= n or b >= e: continue
                for i in range(5):
                    try:
                        with rio.open(f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{a:02d}E{b:03d}_Map.tif") as r: wi = r.window(max(w, b), max(s, a), min(e, b + 3), min(n, a + 3)).round_offsets().round_lengths(); q = r.read(1, window=wi); t0, crs = r.window_transform(wi), r.crs
                        break
                    except rio.errors.RasterioError as x: err = x; time.sleep(10 * (i + 1))
                else: raise err
                for k, c in CL.items(): t = np.zeros((H, W), np.float32); reproject(np.isin(q, c).astype(np.float32), t, src_transform=t0, src_crs=crs, dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average); O[k] = np.maximum(O[k], t)
        np.savez_compressed(f"w/w_{key}.npz", **O); print("OUT", key, {k: round(float(v.mean()), 3) for k, v in O.items()}, flush=True)


def get(path, band, key):
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    H, W, tr = f.grid(key); o = np.full((H, W), np.nan, np.float32)
    with rio.open(path) as s: b = s.descriptions.index(band) + 1 if isinstance(band, str) else band; reproject(rio.band(s, b), o, dst_transform=tr, dst_crs="EPSG:4326", src_nodata=s.nodata, dst_nodata=np.nan, resampling=Resampling.nearest)
    return o * 1e-4


def agg(x, m=None):
    """Mean over the 5 x 5 pixels of a 500 m pixel, optionally only where m, and the number of pixels used."""
    q = lambda y: y.reshape(y.shape[0] // 5, 5, y.shape[1] // 5, 5).sum((1, 3)); m = np.isfinite(x) if m is None else m & np.isfinite(x); n = q(m.astype(np.float64)); return np.where(n > 0, q(np.where(m, x, 0).astype(np.float64)) / np.maximum(n, 1), np.nan), n  # noqa: E731


def demean(v, b, n): return v - (np.bincount(b, v, n) / np.maximum(np.bincount(b, minlength=n), 1))[b]


def table(key):
    """One row per 500 m pixel: land shares, block, and for each map its value minus the reference from the forest part."""
    g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); O = dict(np.load(glob.glob(f"l/**/l_{key}.npz", recursive=True)[0])); w = dict(np.load(f"w/w_{key}.npz")); H, W = g["ls"].shape; V = [k for k in g if k.startswith("t_")]; Z = np.stack([g[k] for k in V], -1).astype(np.float64); wood = (g["tree"] >= .95) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100)
    mu, sd = Z[wood].mean(0), np.maximum(Z[wood].std(0), 1e-6); Z = np.clip((Z - mu) / sd, -5, 5)
    def terrain(R, m):                                                              # linear terrain formula from the forest pixels, on deviations from the forest mean of the same 500 m pixel
        m = m & np.isfinite(R); up = lambda x: np.repeat(np.repeat(x, 5, 0), 5, 1); o = m & (up(agg(R, m)[1]) >= 6); A = np.stack([(Z[..., i] - up(agg(Z[..., i], m)[0]))[o] for i in range(Z.shape[-1])], -1); c = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.eye(A.shape[1]), A.T @ (R - up(agg(R, m)[0]))[o]); return Z @ c  # noqa: E731
    def ref(R): t = terrain(R, wood); a, n = agg(R - t, wood); return a + agg(t)[0], n
    L, n = ref(g["ls"]); Lq, _ = ref(O["l8q"]); S = {k: agg(w[k])[0] for k in CL}; S["open"] = S["crop"] + S["grass"] + S["bare"]; z = agg(g["t_z"])[0]; I, J = np.indices(L.shape); ok = (n >= 6) & (S["water"] < .02) & (z >= 200) & np.isfinite(L)
    M = {f"500 m版 {t}時": get("z15/kiri_slope_cloud_500m.tif", f"warm_{b}", key) for t, b in (("8", "0800"), ("10:30", "1030"), ("12", "1200"), ("15", "1500"))}; M["100 m版 10:30"] = get("z15/kiri_slope_cloud_100m.tif", 1, key); M["250 m版 昼すぎ"] = get("z15/kiri_slope_cloud_250m_early_afternoon.tif", 1, key); T = dict(region=key, n=n, z=z, L=L, clr=agg(g["ls_clr"])[0], block=(I // 5) * 1000 + J // 5, ok=ok, **S)
    full = lambda x: np.where(agg(x)[1] >= 20, agg(x)[0], np.nan)  # noqa: E731
    for k, x in M.items(): T["v " + k] = full(x); T["y " + k] = full(x) - L
    T["y Landsat 8・9（kiriの規則）"] = full(g["ls"]) - L; T["y Landsat 8・9（CFMask）"] = full(O["l8q"]) - Lq; C, Cq = l5.mix(O), l5.mix(O, k="q"); T["y Landsat 5・7（kiriの規則）"] = full(C) - ref(C)[0]; T["y Landsat 5・7（CFMask）"] = full(Cq) - ref(Cq)[0]; T["y Sentinel-2（kiriの規則）"] = full(g["s2"]) - ref(g["s2"])[0]
    zz = np.stack([agg(Z[..., i])[0] for i in range(Z.shape[-1])], -1); fw = (S["open"] < .05) & (S["water"] < .02) & (z >= 200); b5 = T["block"].ravel(); _, b5 = np.unique(b5, return_inverse=True)
    for k in M:                                                                     # the same from the map alone: terrain formula fitted on the pixels with less than 5 % open land
        v = T["v " + k]; o = (fw & np.isfinite(v)).ravel(); nb = b5.max() + 1; bb = b5[o]; X = np.stack([demean(zz[..., i].ravel()[o], bb, nb) for i in range(zz.shape[-1])], -1); d = demean(v.ravel()[o].astype(np.float64), bb, nb); c = np.linalg.solve(X.T @ X + 1e-3 * len(X) * np.eye(X.shape[1]), X.T @ d); T["s " + k] = v - zz @ c
    La, Lb, Qa, Qb = (ref(x)[0] for x in (g["ls_a"], g["ls_b"], O["l8q_a"], O["l8q_b"])); T.update({"La": La, "Lb": Lb, "Lq": Lq, "Qa": Qa, "Qb": Qb}); T.update({f"T{i}": zz[..., i] for i in range(zz.shape[-1])})
    return pd.DataFrame({k: (np.ravel(v) if not np.isscalar(v) else v) for k, v in T.items()})


def fit(D, y, X, rng=None, w=None):
    """Slopes with block effects; interval by resampling areas."""
    P, Q, K = [], [], []
    for k, d in D.groupby("region", sort=False):
        d = d[np.isfinite(d[y])]; _, b = np.unique(d.block, return_inverse=True); c = np.bincount(b) if len(b) else np.array([]); keep = (c[b] >= 4) if len(b) else np.array([], bool); d = d[keep]
        if len(d) < 50: continue
        _, b = np.unique(d.block, return_inverse=True); nb = b.max() + 1; A = np.stack([demean(d[x].to_numpy(float), b, nb) for x in X], -1); v = demean(d[y].to_numpy(float), b, nb); P.append(A.T @ A); Q.append(A.T @ v); K.append(k)
    P, Q = np.array(P), np.array(Q); est = np.linalg.solve(P.sum(0) + 1e-9 * np.eye(len(X)), Q.sum(0)) * 100
    if rng is None: return est
    i = rng.integers(0, len(K), (10000, len(K))); B = np.linalg.solve(P[i].sum(1) + 1e-9 * np.eye(len(X)), Q[i].sum(1)[..., None])[..., 0] * 100; one = [q[0] / p[0, 0] * 100 for p, q in zip(P, Q)] if len(X) == 1 else []; return est, *np.quantile(B, [.025, .975], 0), one, K


def score():
    f.RG.update(md.AR); rng = np.random.default_rng(0); D = {}
    for key in md.AR: D[key] = table(key); d = D[key]; print("OUT", key, "500 m pixels", int(d.ok.sum()), "with 20 % open land or more", int((d.ok & (d.open >= .2)).sum()), flush=True)
    dev, tst = (pd.concat([D[k] for k in ks], ignore_index=True) for ks in (md.A13, [k for k in md.AR if k not in md.A13])); Path("res").mkdir(exist_ok=True); E, Et = dev[dev.ok], tst[tst.ok]; Y = [c for c in E if c.startswith("y ")]; C3 = ["crop", "grass", "bare"]; o = ["# 森林以外の土地で、雲の頻度はどれだけずれるか", "", "手順：docs/OPENLAND_PLAN.md", "", f"500 m画素：調整用13山域 {len(E):,}（森林以外が20%以上 {int((E.open >= .2).sum()):,}）、確かめ用30山域 {len(Et):,}（{int((Et.open >= .2).sum()):,}）", "", "## 同じ500 mの中の森林を正解とした時のずれ（その土地が100%の時、ポイント。確かめ用30山域、かっこは95%区間）", "", "|地図・観測|調整用13：森林以外|**森林以外**|農地|草地・低木|裸地・市街地など|", "|---|---:|---:|---:|---:|---:|"]; F = lambda a, b, c: f"{a:+.1f}（{b:+.1f}〜{c:+.1f}）"; J = {}  # noqa: E731
    for y in Y: a, b, r = fit(E, y, ["open"], rng), fit(Et, y, ["open"], rng), fit(Et, y, C3, rng); J[y] = dict(dev=a[0][0], est=b[0][0], lo=b[1][0], hi=b[2][0]); o.append(f"|{y[2:]}|{F(a[0][0], a[1][0], a[2][0])}|**{F(b[0][0], b[1][0], b[2][0])}**|" + "|".join(F(r[0][i], r[1][i], r[2][i]) for i in range(3)) + "|")
    o += ["", "## 地図だけから測ったずれ（森林の画素の地形の式からの差。10:30は上の表と比べて方法を確かめるため）", "", "|地図|調整用13|確かめ用30|", "|---|---:|---:|"]; fd, ft = (d[(d.water < .02) & (d.z >= 200)] for d in (dev, tst))
    for s in [c for c in E if c.startswith("s ")]: a, b, r = fit(fd, s, ["open"], rng), fit(ft, s, ["open"], rng), fit(Et, s, ["open"], rng); J[s] = dict(dev=a[0][0], est=b[0][0], lo=b[1][0], hi=b[2][0], same=r[0][0]); o.append(f"|{s[2:]}|{F(a[0][0], a[1][0], a[2][0])}|{F(b[0][0], b[1][0], b[2][0])}（上の表と同じ画素では {r[0][0]:+.1f}）|")
    o += ["", "## 晴天の地面の明るさとの関係（確かめ用30山域。晴天の赤が0.01上がるごとのずれ、ポイント）", ""]
    for y in Y[:6] + Y[6:]: r = fit(Et, y, ["clr"], rng); o.append(f"- {y[2:]}：{r[0][0] / 100:+.2f}（{r[1][0] / 100:+.2f}〜{r[2][0] / 100:+.2f}）")
    o += ["", "## 直し方の試験：調整用13山域の係数を引く（確かめ用30山域）", "", "|地図|直した後の森林以外のずれ|周囲との差の相関：いま|直した後|差（95%区間）|上がった山域|", "|---|---:|---:|---:|---:|---:|"]; V = {}
    for y in ("y 500 m版 10:30時", "y 100 m版 10:30"):
        c = fit(E, y, C3); G = Et.copy(); G["fix"] = sum(c[i] / 100 * G[x] for i, x in enumerate(C3)); G["yf"] = G[y] - G["fix"]; r = fit(G, "yf", ["open"], rng); R = []
        for k, d in G.groupby("region"):
            d = d[np.isfinite(d[y])]; _, b = np.unique(d.block, return_inverse=True); nb = b.max() + 1; q = (d.open >= .2).to_numpy() & (np.bincount(b)[b] >= 4)
            if q.sum() < 100: continue
            u, v, w = (demean(x.to_numpy(float), b, nb)[q] for x in (d["v " + y[2:]], d["v " + y[2:]] - d["fix"], d["L"])); R.append((k, int(q.sum()), np.corrcoef(u, w)[0, 1], np.corrcoef(v, w)[0, 1]))
        R = pd.DataFrame(R, columns=["region", "n", "now", "fixed"]); b = h.boot(R.fixed - R.now, rng); R.round(4).to_csv(f"res/fix_{'500' if '500' in y else '100'}.csv", index=False); V[y] = dict(need=bool(abs(J[y]["est"]) >= 1 and J[y]["lo"] * J[y]["hi"] > 0), left=bool(abs(r[0][0]) < .5), corr=bool(b[1] > 0), coef=[float(x) for x in c]); o.append(f"|{y[2:]}（係数：農地 {c[0]:+.1f}、草地・低木 {c[1]:+.1f}、裸地など {c[2]:+.1f}）|{F(r[0][0], r[1][0], r[2][0])}|{R.now.mean():.3f}|{R.fixed.mean():.3f}|{b[0]:+.4f}（{b[1]:+.4f}〜{b[2]:+.4f}）|{b[3]}/{b[4]}|")
    need = all(v["need"] for v in V.values()); good = all(v["left"] and v["corr"] for v in V.values()); W = lambda x: "はい" if x else "いいえ"  # noqa: E731
    o += ["", "## 判定", "", "1. 直す必要があるか：" + "、".join(f"{k[2:]} {W(v['need'])}" for k, v in V.items()), "2. 土地の割合で引く直し方：" + "、".join(f"{k[2:]} ずれが0.5未満 {W(v['left'])}・相関が上がる {W(v['corr'])}" for k, v in V.items()), "", f"→ **{'直す必要は確かめられない' if not need else '土地の割合で直す方法を採用' if good else 'ずれはあるが、この直し方は採用しない'}**"]
    json.dump(dict(V=V, J=J), open("res/verdict.json", "w"), ensure_ascii=False, indent=1, default=float); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))



def more():
    """After seeing the result (description only): agreement on land with and without trees, offsets after controlling terrain, offsets by the share of open land."""
    f.RG.update(md.AR); rng = np.random.default_rng(0); A = pd.concat([table(k).assign(dev=k in md.A13) for k in md.AR], ignore_index=True); E = A[A.ok]; TT = [c for c in A if c[0] == "T" and c[1:].isdigit()]; MP = [c[2:] for c in A if c.startswith("v ")]; F = lambda a, b, c: f"{a:+.1f}（{b:+.1f}〜{c:+.1f}）"; Path("res2").mkdir(exist_ok=True)  # noqa: E731
    o = ["# 森林以外のずれ：追加の集計（結果を見た後の記述。判定には使わない）", "", "43山域すべて。正解は、同じ500 m画素の中の森林の部分だけのLandsat 8・9号（地形の補正つき）。", "", "## 1. 周囲約2.5 kmとの差の相関：森林の画素と、森林以外を含む画素", "", "|500 m画素の種類|画素|山域|正解|標高|500 m版 10:30|100 m版（500 m平均）|正解の信頼性|雑音補正（100 m版）|正解の差のSD（ポイント）|", "|---|---:|---:|---|" + "---:|" * 6]
    for nm, lo, hi in (("森林以外5%未満", -1, .05), ("5〜20%", .05, .2), ("20〜50%", .2, .5), ("50%以上", .5, 2)):
        for rf, L, a, b in (("kiriの規則", "L", "La", "Lb"), ("CFMask", "Lq", "Qa", "Qb")):
            R = []
            for k, d in E.groupby("region"):
                need = [L, a, b, "z", "v 500 m版 10:30時", "v 100 m版 10:30"]; d = d[np.isfinite(d[need]).all(axis=1)]; _, bl = np.unique(d.block, return_inverse=True); nb = bl.max() + 1; q = ((d.open >= lo) & (d.open < hi)).to_numpy() & (np.bincount(bl)[bl] >= 4)
                if q.sum() < 60: continue
                X = {c: demean(d[c].to_numpy(float), bl, nb)[q] for c in need}; c = lambda x, y: float((X[x] * X[y]).mean() / np.sqrt((X[x] ** 2).mean() * (X[y] ** 2).mean())); r = max(c(a, b), 1e-3); R.append((int(q.sum()), c("z", L), c(need[4], L), c(need[5], L), 2 * r / (1 + r), 100 * np.sqrt((X[L] ** 2).mean())))  # noqa: E731
            if not R: o.append(f"|{nm}|0|0|{rf}|" + "—|" * 6); continue
            R = np.array(R); w = R[:, 0] / R[:, 0].sum(); m = w @ R; o.append(f"|{nm}|{int(R[:, 0].sum()):,}|{len(R)}|{rf}|{m[1]:.2f}|{m[2]:.2f}|{m[3]:.2f}|{m[4]:.2f}|{m[3] / m[4] ** .5:.2f}|{m[5]:.1f}|")
    o += ["", "画素数で重みをつけた山域の平均。", "", "## 2. 500 m画素の地形（標高など）の影響も引いた後のずれ（その土地が100%の時、ポイント）", "", "|地図|正解|森林以外|農地|草地・低木|裸地・市街地など|", "|---|---|---:|---:|---:|---:|"]
    for v in ("500 m版 10:30時", "100 m版 10:30"):
        for rf, L in (("kiriの規則", "L"), ("CFMask", "Lq")): G = E.assign(yy=E["v " + v] - E[L]); a, b = fit(G, "yy", ["open"] + TT, rng), fit(G, "yy", ["crop", "grass", "bare"] + TT, rng); o.append(f"|{v}|{rf}|{F(a[0][0], a[1][0], a[2][0])}|" + "|".join(F(b[0][i], b[1][i], b[2][i]) for i in range(3)) + "|")
    H = A[(A.water < .02) & (A.z >= 200)]; o += ["", "## 3. 地図だけから測ったずれ：森林以外の割合ごと（正解は使わない。周囲2.5 kmの森林の画素と地形の式からの差、ポイント）", "", "|地図|20〜50%|50〜80%|80%以上|80%以上のうち農地|80%以上のうち草地・低木|80%以上のうち裸地・市街地など|", "|---|" + "---:|" * 6]; bins = [("p1", (H.open >= .05) & (H.open < .2)), ("p2", (H.open >= .2) & (H.open < .5)), ("p3", (H.open >= .5) & (H.open < .8)), ("p4", H.open >= .8)]; G = H.assign(**{k: v.astype(float) for k, v in bins}); top = G[["crop", "grass", "bare"]].idxmax(axis=1)
    for k in ("crop", "grass", "bare"): G["p4" + k] = G.p4 * (top == k)
    for v in MP: a, b = fit(G, "s " + v, ["p1", "p2", "p3", "p4"], rng), fit(G, "s " + v, ["p1", "p2", "p3", "p4crop", "p4grass", "p4bare"], rng); o.append(f"|{v}|" + "|".join(F(a[0][i], a[1][i], a[2][i]) for i in (1, 2, 3)) + "|" + "|".join(F(b[0][i], b[1][i], b[2][i]) for i in (3, 4, 5)) + "|")
    o += ["", f"80%以上の画素：{int(G.p4.sum()):,}（農地 {int(G.p4crop.sum()):,}、草地・低木 {int(G.p4grass.sum()):,}、裸地・市街地など {int(G.p4bare.sum()):,}）"]; hi = H[H.z >= 1500]; o.append(f"標高1,500 m以上で森林以外が80%以上の画素：{int((hi.open >= .8).sum()):,}")
    for v in ("500 m版 10:30時", "100 m版 10:30") if (G.z >= 1200).sum() > 5000 else (): a = fit(G[G.z >= 1200], "s " + v, ["p1", "p2", "p3", "p4"], rng); o.append(f"- 標高1,200 m以上だけ、{v}：20〜50% {F(a[0][1], a[1][1], a[2][1])}、50〜80% {F(a[0][2], a[1][2], a[2][2])}、80%以上 {F(a[0][3], a[1][3], a[2][3])}（{len(a[4])}山域）")
    Path("res2/README_more.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": wc() if sys.argv[1] == "wc" else more() if sys.argv[1] == "more" else score()
