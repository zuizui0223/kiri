"""90 m fog-abundance index for Japan, terrain-interpolated reference version (docs/FOG_MAP90_PLAN.md). train | tiles K N | finish"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stewartia_species as ss, stewartia_climate as cl
KEY = ["e", "t_rise", "t_drop", "t_tpi5", "t_tpi1", "t_slope", "tas_jja", "tas_djf", "pr_jja", "pr_djf", "hurs_jja", "h_low", "h_sat"]
HV = ["water", "low", "cloud", "nfog", "nfog3", "wat_dawn", "cod", "dpd", "sat", "sat_dawn", "base", "lcc", "wind", "blh", "sst"]
FE = ["lat", "lon", "ee_y", "ee_s", "ee_w", "tas_jja", "tas_djf", "pr_jja", "pr_djf", "hurs_jja", "e", "t_rise", "t_drop", "t_tpi5", "t_tpi1", "t_slope"] + ["h_" + v for v in HV]


def train():
    import joblib, fog_ml_model as M, public_benchmark as pb, fog_freq as ff, fog_res as fr
    from sklearn.linear_model import RidgeCV
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scipy.spatial import cKDTree
    d = M.load(True); JA = pb.panels(Path("inv"))["D_fog_days_all_jma"]; JA["sid"] = JA.isd.astype(str); JA["days"] = JA.y * 365; JA["used"] = JA.sid.isin(d.sid)
    J = JA[JA.used].reset_index(drop=True); d = d[d.sid.isin(J.sid)].reset_index(drop=True); lon, lat = J.lon.to_numpy(float), J.lat.to_numpy(float)
    C = pd.DataFrame(dict(lat=lat, lon=lon)); C["ee_y"], C["ee_s"], C["ee_w"] = ff.earthenv(lon, lat)
    for v, se, ms in (("tas", "jja", (6, 7, 8)), ("tas", "djf", (12, 1, 2)), ("pr", "jja", (6, 7, 8)), ("pr", "djf", (12, 1, 2)), ("hurs", "jja", (6, 7, 8))):
        C[f"{v}_{se}"] = np.mean([cl.to_units(v, *cl.fetch_sample(f"{v}/CHELSA_{v}_{m:02d}_1981-2010_V.2.1.tif", lon, lat)) for m in ms], 0)
    Z = [fr.dem_patch(a, o) for a, o in zip(lat, lon)]; T, T1 = (pd.DataFrame([fr.terrain(z, r) for z in Z]) for r in (90, 1000))
    for v in ("tas_jja", "tas_djf"): C[v] -= .0055 * (T.e - T1.e)
    A = pd.concat([C, T, fr.himawari_feats(d, d.sid.map(dict(zip(J.sid, T.e))).astype(float)).reindex(J.sid).reset_index(drop=True)], axis=1)[FE]
    X = A.to_numpy(float); med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med); y = np.log1p(J.days.to_numpy())
    r = make_pipeline(StandardScaler(), RidgeCV(np.geomspace(.3, 1000, 25))).fit(X, y); t = ExtraTreesRegressor(400, min_samples_leaf=3, max_features=.5, random_state=0, n_jobs=-1).fit(X, y)
    k = [FE.index(c) for c in KEY]; mu, sd = X[:, k].mean(0), X[:, k].std(0); S = (X[:, k] - mu) / sd; cell = np.array([f"{round(a)}_{round(o)}" for a, o in zip(lat, lon)])
    dn = np.array([np.sqrt(((S[cell != c] - s) ** 2).sum(1)).min() for s, c in zip(S, cell)]); cKDTree(S)
    J["fit"] = np.expm1((r.predict(np.clip(X, X.min(0), X.max(0))) + t.predict(X)) / 2); Path("model").mkdir(exist_ok=True)
    joblib.dump(dict(r=r, t=t, med=med, lo=X.min(0), hi=X.max(0), mu=mu, sd=sd, S=S, thr=float(np.quantile(dn, .95)), X=X), "model/m.joblib")
    JA.merge(J[["sid", "fit"]], on="sid", how="left").to_csv("model/st.csv", index=False); A.assign(sid=J.sid).to_csv("model/feat.csv", index=False); print("OUT trained", len(J), "held-out stations", int((~JA.used).sum()), "AOA threshold %.2f" % np.quantile(dn, .95))


def predict(m, X):
    X = np.where(np.isfinite(X), X, m["med"]); return np.expm1((m["r"].predict(np.clip(X, m["lo"], m["hi"])) + m["t"].predict(X)) / 2)


def navf(lon, lat):
    a, o = np.radians(lat), np.radians(lon - 140.7); c = np.arctan(6356.7523 ** 2 / 6378.137 ** 2 * np.tan(a)); e2 = (6378.137 ** 2 - 6356.7523 ** 2) / 6378.137 ** 2
    rl = 6356.7523 / np.sqrt(1 - e2 * np.cos(c) ** 2); r1 = 42164 - rl * np.cos(c) * np.cos(o); r2 = -rl * np.cos(c) * np.sin(o); r3 = rl * np.sin(c); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    k = 20466275 / 2 ** 16; return 2750.5 - 1 + np.degrees(np.arcsin(-r3 / rn)) * k, 2750.5 - 1 + np.degrees(np.arctan(-r2 / r1)) * k


def grid_sum():
    G = None
    for f in sorted(glob.glob("g/**/g_*.npz", recursive=True)):
        z = np.load(f)
        if G is None: G = {k: z[k].astype(np.float32) if k not in ("zs", "elon", "elat", "box") else z[k] for k in z.files}
        else:
            for k in G:
                if k not in ("zs", "elon", "elat", "box"): G[k] = G[k] + z[k]
    return G


def bil(fr, fc, sh):
    r, c = np.clip(np.floor(fr).astype(int), 0, sh[0] - 2), np.clip(np.floor(fc).astype(int), 0, sh[1] - 2); a, b = np.clip(fr - r, 0, 1), np.clip(fc - c, 0, 1)
    return [(r + i, c + j, (a if i else 1 - a) * (b if j else 1 - b)) for i in (0, 1) for j in (0, 1)]


def cumlook(cum, idx, pos):
    """cum[k] = count below edge k; linear lookup at fractional edge position pos, for flat node index idx."""
    pos = np.clip(pos, 0, len(cum) - 1.001); k = pos.astype(int); f = pos - k; return cum[k, idx] * (1 - f) + cum[k + 1, idx] * f


def dem_block(la, lo, m=80):
    n = 1200; Z = np.zeros((3 * n, 3 * n), np.float32); any_ = False
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            try:
                with rio.open(ss.glo90(lo + j, la + i)) as f: a = f.read(1)
            except rio.errors.RasterioIOError: continue
            Z[(1 - i) * n:(2 - i) * n, (1 + j) * n:(2 + j) * n] = a if a.shape == (n, n) else 0; any_ |= (i == 0 and j == 0)
    return (Z[n - m:2 * n + m, n - m:2 * n + m], m) if any_ else (None, m)


def tiles(k, n):
    import joblib, cv2, requests
    from scipy.spatial import cKDTree
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    m = joblib.load("model/m.joblib"); G = grid_sum(); B = G["box"]; H, W = G["water"].shape; tree = cKDTree(m["S"])
    hc = np.concatenate([np.zeros((1, H * W), np.float32), np.cumsum(G["hist"].reshape(len(G["hist"]), -1), 0)]); ce = {a: np.cumsum(G[a], 0).astype(np.float32) for a in ("hd", "hdw", "hb")}     # ce[k] = count below edge k
    rat = {v: G[a] / np.maximum(G[b], 1) for v, a, b in (("water", "water", "n"), ("cloud", "cloud", "n"), ("nfog", "nfog", "n_ng"), ("nfog3", "nfog3", "n_ng3"), ("wat_dawn", "wat_dawn", "n_dw"), ("cod", "cod", "n_cod"))}
    jp = [f["geometry"] for f in requests.get("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson", timeout=300).json()["features"] if f["properties"]["ADM0_A3"] == "JPN"][0]
    from shapely.geometry import shape, box as sbox
    jpb = shape(jp).buffer(.02); L = [(a, o) for a in range(24, 46) for o in range(122, 146) if jpb.intersects(sbox(o, a, o + 1, a + 1))]; L = L[k::n]; print("OUT tiles", len(L))
    
    D = {a: dem_block(*a)[0] is not None for a in L}; L = [a for a in L if D[a]]; m80 = 80; px = 1 / 1200
    ax = {a: (a[1] - m80 * px + (np.arange(1200 + 2 * m80) + .5) * px, a[0] + 1 + m80 * px - (np.arange(1200 + 2 * m80) + .5) * px) for a in L}
    CR = {a: {} for a in L}                                              # public 1 km rasters, bilinear, one whole-file download each
    def grab(name, url, conv, size=None):
        for _ in range(4):
            r = requests.get(url, timeout=900)
            if r.ok and (size is None or len(r.content) == size): break
        else: raise IOError(url)
        Path("c.tif").write_bytes(r.content)
        with rio.open("c.tif") as s:
            w = rio.windows.from_bounds(121, 23, 147, 47, s.transform).round_offsets().round_lengths(); q = s.read(1, window=w).astype(np.float32); t = s.window_transform(w); q[q == s.nodata] = np.nan; q = conv(q, s)
        bad = ~np.isfinite(q)
        if bad.any():
            from scipy import ndimage
            ii = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True); q = q[tuple(ii)]
        for a in L:
            x, y = ax[a]; X, Y = np.meshgrid((x - t.c) / t.a - .5, (y - t.f) / t.e - .5); v = cv2.remap(q, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)
            CR[a][name] = CR[a].get(name, 0) + v
    fs = {f["name"]: f for f in requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json()}
    for mo in range(1, 13):
        f = fs[f"MCD09_mean_{mo:02d}.tif"]
        grab("mm", f["download_url"], lambda q, s: q / 1e4, f["size"])
        for a in L:
            v = CR[a].pop("mm"); CR[a]["ee_y"] = CR[a].get("ee_y", 0) + v / 12
            if mo in (6, 7, 8): CR[a]["ee_s"] = CR[a].get("ee_s", 0) + v / 3
            if mo in (12, 1, 2): CR[a]["ee_w"] = CR[a].get("ee_w", 0) + v / 3
    for v, se, ms in (("tas", "jja", (6, 7, 8)), ("tas", "djf", (12, 1, 2)), ("pr", "jja", (6, 7, 8)), ("pr", "djf", (12, 1, 2)), ("hurs", "jja", (6, 7, 8))):
        for mo in ms:
            def conv(q, s, v=v): return (cl.to_units(v, q * s.scales[0] + s.offsets[0], float(np.nanmedian(q)), (s.scales[0], s.offsets[0])) / 3).astype(np.float32)
            grab(f"{v}_{se}", f"{cl.BASES[0]}/{v}/CHELSA_{v}_{mo:02d}_1981-2010_V.2.1.tif", conv)
    Path("map").mkdir(exist_ok=True); st = pd.read_csv("model/st.csv", dtype={"sid": str}); ts = []
    for a in L:
        Z, _ = dem_block(*a); x, y = ax[a]; c0 = np.cos(np.radians(a[0] + .5)); dy, dx = px * 111320, px * 111320 * c0
        def ker(R): i, j = np.arange(-int(R // dy), int(R // dy) + 1) * dy, np.arange(-int(R // dx), int(R // dx) + 1) * dx; return (np.hypot(i[:, None], j[None]) <= R).astype(np.uint8)
        k5, k1 = ker(5000), ker(1500); f5, f1 = (cv2.filter2D(Z, -1, q.astype(np.float32) / q.sum(), borderType=cv2.BORDER_REPLICATE) for q in (k5, k1)); e1k = cv2.blur(Z, (int(round(1000 / dx)), int(round(1000 / dy))))
        gx, gy = (np.roll(Z, -1, 1) - np.roll(Z, 1, 1)) / (2 * dx), (np.roll(Z, -1, 0) - np.roll(Z, 1, 0)) / (2 * dy); X, Y = np.meshgrid(x, y); F = dict(CR[a]); F.update(lat=Y, lon=X, e=Z, t_rise=Z - cv2.erode(Z, k5), t_drop=cv2.dilate(Z, k5) - Z, t_tpi5=Z - f5, t_tpi1=Z - f1, t_slope=np.hypot(gx, gy))
        for v in ("tas_jja", "tas_djf"): F[v] = F[v] - .0055 * (Z - e1k)
        cut = slice(m80, -m80); tr = from_origin(a[1], a[0] + 1, px, px); land = rasterize([jpb.__geo_interface__], (1200, 1200), transform=tr) > 0; ld = land & (Z[cut, cut] > 0)
        if not ld.any(): continue
        F = {q: v[cut, cut][ld].astype(np.float32) for q, v in F.items()}; e = F["e"]; r, c = navf(F["lon"].astype(float), F["lat"].astype(float)); nb = bil(r - B[0], c - B[2], (H, W))
        for v in rat: F["h_" + v] = sum(w * rat[v][i, j] for i, j, w in nb)
        F["h_low"] = sum(w * cumlook(hc, i * W + j, (e + 800) / 100) / np.maximum(G["n"][i, j], 1) for i, j, w in nb)
        eh, ew = len(G["elat"]), len(G["elon"]); ne = float(G["ne"]); nb = bil((G["elat"][0] - F["lat"]) / .25, (F["lon"] - G["elon"][0]) / .25, (eh, ew))
        for v in ("lcc", "wind", "blh", "sst"): F["h_" + v] = sum(w * G["e_" + v][i, j] / ne for i, j, w in nb)
        F["h_dpd"], F["h_sat"], F["h_sat_dawn"], F["h_base"] = 0, 0, 0, 0
        for i, j, w in nb:
            q = i * ew + j; dz = e - G["zs"][i, j]; F["h_dpd"] = F["h_dpd"] + w * (G["sd"][i, j] / ne - .0047 * dz)
            F["h_sat"] = F["h_sat"] + w * cumlook(ce["hd"], q, (1 + .0047 * dz + 15) / .1) / ce["hd"][-1, q]; F["h_sat_dawn"] = F["h_sat_dawn"] + w * cumlook(ce["hdw"], q, (1 + .0047 * dz + 15) / .1) / np.maximum(ce["hdw"][-1, q], 1)
            F["h_base"] = F["h_base"] + w * cumlook(ce["hb"], q, (100 + dz + 3000) / 25) / np.maximum(ce["hb"][-1, q], 1)
        A = np.stack([F[v] for v in FE], 1).astype(np.float32); p = np.concatenate([predict(m, A[i:i + 200000]) for i in range(0, len(A), 200000)])
        d = tree.query((A[:, [FE.index(v) for v in KEY]] - m["mu"]) / m["sd"], workers=-1)[0]; o = np.full((2, 1200, 1200), 65535, np.uint16); o[0][ld] = np.round(np.clip(p, 0, 365) * 10); o[1][ld] = d > m["thr"]
        with rio.open(f"map/N{a[0]:02d}E{a[1]:03d}.tif", "w", driver="GTiff", width=1200, height=1200, count=2, dtype="uint16", crs="EPSG:4326", transform=tr, nodata=65535, compress="deflate", predictor=2, tiled=True) as f: f.write(o)
        s = st[(st.lat >= a[0]) & (st.lat < a[0] + 1) & (st.lon >= a[1]) & (st.lon < a[1] + 1)]; id_ = np.full((1200, 1200), -1); id_[ld] = np.arange(ld.sum())
        for _, q in s.iterrows():
            i, j = min(int((a[0] + 1 - q.lat) / px), 1199), min(int((q.lon - a[1]) / px), 1199); z = id_[max(0, i - 3):i + 4, max(0, j - 3):j + 4]; u = id_[i, j] if id_[i, j] >= 0 else (z.max() if (z >= 0).any() else -1)
            if u >= 0: ts.append(dict(sid=q.sid, map=float(p[u]), out=int(d[u] > m["thr"]), **dict(zip(FE, A[u].astype(float)))))
        print("OUT tile", a, int(ld.sum()), "median %.1f p95 %.1f outside %.2f" % (np.median(p), np.quantile(p, .95), (d > m["thr"]).mean()), flush=True)
    pd.DataFrame(ts).to_csv(f"map/st_{k}.csv", index=False)


def finish():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from rasterio.merge import merge
    from matplotlib.colors import LogNorm
    from scipy.stats import spearmanr
    fs = sorted(glob.glob("map/**/N*.tif", recursive=True)); a, t = merge(fs, nodata=65535); Path("res").mkdir(exist_ok=True); Path("rel").mkdir(exist_ok=True)
    with rio.open("rel/kiri_fog_index_v0_japan_90m.tif", "w", driver="COG", width=a.shape[2], height=a.shape[1], count=2, dtype="uint16", crs="EPSG:4326", transform=t, nodata=65535, compress="deflate", predictor=2, BIGTIFF="IF_SAFER") as f:
        f.write(a); f.set_band_description(1, "fog abundance index, fog-day equivalent x10"); f.set_band_description(2, "1 = outside the conditions covered by training stations"); f.update_tags(note="Terrain-interpolated reference version; not observed fog days. Do not use as a count of fog days.")
    s = pd.read_csv("model/st.csv", dtype={"sid": str}).merge(pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in glob.glob("map/**/st_*.csv", recursive=True)]), on="sid", suffixes=("", "_g")); ok = a[0] < 65535; tr, te = s[s.used], s[~s.used]
    md = ["# 霧の多さの指数 90 m（参考版 v0）", "", "作り方：docs/FOG_MAP90_PLAN.md", "", f"陸の画素 {ok.sum():,}、学習局の条件の範囲外 {100 * (a[1][ok] == 1).mean():.0f}%。", "", f"整合：学習局{len(tr)}局で、地図の値と局の特徴から直接出した値の順位相関 {spearmanr(tr['map'], tr.fit)[0]:.2f}、差の中央値 {np.median(abs(tr['map'] - tr.fit)):.1f}日。", "",
          f"## 学習に使っていない{len(te)}局での確認", "", f"順位相関 {spearmanr(te['map'], te.days)[0]:.2f}、平均絶対誤差 {abs(te['map'] - te.days).mean():.1f}日（中央値だけの予測なら {abs(te.days - tr.days.median()).mean():.1f}日）", "", "|局|標高|実測|地図|範囲外|", "|---|---:|---:|---:|---|"] + [f"|{q['name']}|{q.elev:.0f}|{q.days:.0f}|{q['map']:.0f}|{'はい' if q.out else ''}|" for _, q in te.sort_values("days", ascending=False).iterrows()]
    from scipy.stats import rankdata
    def share(i, j):
        z, _ = dem_block(i, j, 0); k = (np.abs(t.c - j) >= 0); r0, c0 = int(round((t.f - i - 1) * 1200)), int(round((j - t.c) * 1200)); v = a[0][r0:r0 + 1200, c0:c0 + 1200]; g = (v < 65535) & k; return spearmanr(v[g][::97], z[g][::97])[0]
    md += ["", f"参考（事後）：未使用局での順位相関 標高だけ {spearmanr(te.elev, te.days)[0]:.2f}、阿蘇山を除く地図 {spearmanr(te[te.elev < 500]['map'], te[te.elev < 500].days)[0]:.2f}。地図と標高の順位相関（1度四方の中）：" + "、".join(f"{n} {share(*q):.2f}" for n, q in (("屋久島", (30, 130)), ("阿蘇", (32, 131)), ("日光", (36, 139)), ("北海道東部", (43, 144))))]
    F = pd.read_csv("model/feat.csv", dtype={"sid": str}).merge(s, on="sid", suffixes=("", "_m")); md += ["", "特徴の整合（局の特徴 対 地図の特徴、順位相関が0.95未満）：" + ("、".join(f"{c} {v:.2f}" for c in FE if c in F and (v := spearmanr(F[c], F[c + '_m'], nan_policy='omit')[0]) < .95) or "なし"), ""]
    def fig(name, w, title):
        i, j = [int(round(v)) for v in ((t.f - w[3]) / -t.e, (w[0] - t.c) / t.a)]; h, l = int((w[3] - w[1]) / -t.e), int((w[2] - w[0]) / t.a); q = a[:, i:i + h, j:j + l]; st_ = max(1, h // 1800); q = q[:, ::st_, ::st_]; v = np.where(q[0] < 65535, q[0] / 10., np.nan)
        f, ax = plt.subplots(figsize=(8, 8 * h / l / np.cos(np.radians((w[1] + w[3]) / 2)) + .6), dpi=150); im = ax.imshow(v, extent=(w[0], w[2], w[1], w[3]), cmap="viridis", norm=LogNorm(3, 200), aspect=1 / np.cos(np.radians((w[1] + w[3]) / 2)), interpolation="nearest")
        g = np.where((q[1] == 1) & (q[0] < 65535), 1., np.nan); ax.imshow(g, extent=(w[0], w[2], w[1], w[3]), cmap="gray", vmin=0, vmax=1.6, alpha=.45, aspect=ax.get_aspect(), interpolation="nearest")
        f.colorbar(im, ax=ax, shrink=.7, label="Fog index (fog-day equivalent, log scale)"); ax.set_title(title + "  (greyed: outside training conditions)", fontsize=9); f.tight_layout(); f.savefig(f"res/{name}.png"); plt.close(f)
    fig("yakushima", (130.35, 30.2, 130.72, 30.5), "Yakushima 90 m"); fig("aso", (130.85, 32.75, 131.3, 33.1), "Aso 90 m"); fig("nikko", (139.2, 36.6, 139.75, 36.95), "Nikko 90 m"); fig("kyushu", (129.3, 30.1, 132.2, 34.0), "Kyushu"); fig("japan", (128, 30, 146, 45.7), "Japan")
    Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": {"train": train, "finish": finish}[sys.argv[1]]() if sys.argv[1] != "tiles" else tiles(int(sys.argv[2]), int(sys.argv[3]))
