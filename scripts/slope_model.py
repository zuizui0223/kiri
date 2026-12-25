"""Weather + terrain model of Himawari 500 m low cloud (docs/SLOPE_MODEL_PLAN.md). era5 MONTH | fit"""
import sys, glob, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hima500 as hm
LV = [600, 700, 750, 800, 850, 875, 900, 925, 950, 975, 1000]
PV = ["temperature", "specific_humidity", "u_component_of_wind", "v_component_of_wind", "geopotential"]
SV = ["low_cloud_cover", "cloud_base_height", "boundary_layer_height", "2m_temperature", "2m_dewpoint_temperature", "surface_pressure", "geopotential_at_surface", "total_precipitation"]


def era5(month):
    import xarray as xr
    ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); b = dict(latitude=slice(33.75, 29.75), longitude=slice(129.75, 131.75))
    p = pd.Period(month, "M"); d0 = pd.Timestamp("2023-08-01"); T = [d + pd.Timedelta(hours=h) for d in pd.date_range(p.start_time.normalize(), p.end_time.normalize(), freq="D") if (d - d0).days % 2 == 0 for h in (1, 2, 3, 6, 23)]
    def g(v, t):
        for k in range(4):
            try:
                a = ds[v].sel(time=t).sel(b) if "time" in ds[v].dims else ds[v].sel(b); return np.asarray((a.sel(level=LV) if "level" in a.dims else a).values, np.float32)
            except Exception as e: err = e; time.sleep(4)  # noqa: BLE001
        raise err
    P, Q, K = [], [], []
    for t in T:
        t0 = time.time()
        try:
            with ThreadPoolExecutor(4) as ex: r = list(ex.map(lambda v: g(v, t), PV + SV))
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        P.append(np.stack(r[:5])); Q.append(np.stack(r[5:])); K.append(t.isoformat()); print("TIME", t, f"{time.time() - t0:.0f}s", flush=True)
    s = ds["temperature"].sel(b); Path("e").mkdir(exist_ok=True); np.savez_compressed(f"e/e_{month}.npz", P=np.array(P), Q=np.array(Q), t=np.array(K), la=s.latitude.values, lo=s.longitude.values); print("OUT", month, len(K), "of", len(T))


def cube(a, hi, hod, mon):
    """Low cloud 1/0, 255 = unknown (same rule as hima500.freq, all dates for the clear-sky reference)."""
    y = np.full(a.shape, 255, np.uint8)
    for h in np.unique(hod):
        for m in range(1, 13):
            w = (hod == h) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = np.flatnonzero((hod == h) & (mon == m))
            if w.sum() < 25 or not len(u): continue
            b = a[w].astype(np.float32); b[b == 255] = np.nan; clr = np.nanpercentile(b, 12, axis=0) / 200
            for i in u: x = a[i] / 200.; y[i] = np.where((a[i] == 255) | hi[i], 255, (x > clr + .08) & (x > .15))        # high cloud hides the slope: unknown
    return y


def terrain(z):
    from scipy.ndimage import uniform_filter
    my, mx = hm.D * 111320, hm.D * 111320 * np.cos(np.radians(hm.LAT)); s5 = uniform_filter(z, 11); g = {}
    for n, q in (("f", z), ("s", s5)): dy, dx = np.gradient(q); g["zx" + n], g["zy" + n] = dx / mx, -dy / my         # eastward, northward slope
    up = []                                                                                 # highest ground within 20 km in 8 upwind directions
    for k in range(8):
        d = np.radians(45 * k); m = np.zeros_like(z)
        for r in range(4, 41, 4):
            i, j = int(round(-r * np.cos(d))), int(round(r * np.sin(d))); q = np.roll(z, (-i, -j), (0, 1)); m = np.maximum(m, q)
        up.append(m)
    return dict(z=z, slope=np.hypot(g["zxf"], g["zyf"]), north=-g["zyf"], east=-g["zxf"], tpi2=z - uniform_filter(z, 5), tpi10=z - uniform_filter(z, 21), **g), np.array(up)


def esat(T): c = T - 273.15; return 611.2 * np.exp(17.67 * c / (c + 243.5))


def feats(P, Q, la, lo, px, T, up, i):
    """Features at pixels (row, col) for one time. P: var,level,lat,lon; Q: var,lat,lon."""
    from scipy.ndimage import map_coordinates
    r, c = px; y, x = (la[0] - hm.LAT[r, c]) / .25, (hm.LON[r, c] - lo[0]) / .25; f = lambda a: map_coordinates(a, [y, x], order=1, mode="nearest")  # noqa: E731
    q = np.array([[f(P[v, k]) for k in range(len(LV))] for v in range(5)]); H = q[4] / 9.80665; z = T["z"][r, c]; pl = np.array(LV)[:, None]; e = q[1] * pl * 100 / (.622 + .378 * q[1]); rh = 100 * e / esat(q[0]); s = [f(a) for a in Q]
    n = len(z); ix = np.arange(n); O = np.argsort(-H, 0)                                                             # levels already ordered high to low
    H, F = np.take_along_axis(H, O, 0), {k: np.take_along_axis(v, O, 0) for k, v in dict(rh=rh, T=q[0], u=q[2], v=q[3]).items()}
    def at(k, h): j = np.clip((H > h).sum(0), 1, len(LV) - 1); a, b = H[j - 1, ix], H[j, ix]; w = np.clip((h - b) / (a - b), 0, 1); return F[k][j, ix] * (1 - w) + F[k][j - 1, ix] * w
    u, v = at("u", z), at("v", z); sp = np.hypot(u, v); k = np.round(np.degrees(np.arctan2(-u, -v)) / 45).astype(int) % 8; zs = s[6] / 9.80665; lcl = zs + 125 * (s[3] - s[4])
    A = dict(z=z, hour=np.full(n, T["hour"]), month=np.full(n, T["month"])); B = dict(lcc=s[0], cbh=np.nan_to_num(s[1], nan=2e4), blh=s[2], t2=s[3], dpd=s[3] - s[4], ps=s[5], pr=s[7], **{f"rh{L}": rh[LV.index(L)] for L in (1000, 925, 850, 700)}, u850=q[2][LV.index(850)], v850=q[3][LV.index(850)])
    C = dict(rhz=at("rh", z), tz=at("T", z), spz=sp, rhu=at("rh", z + 300), rhd=at("rh", np.maximum(z - 300, 0)), dlcl=z - lcl, dcbh=z - (np.nan_to_num(s[1], nan=2e4) + zs), stab=at("T", z + 500) - at("T", np.maximum(z - 500, 0)))
    D = dict(slope=T["slope"][r, c], north=T["north"][r, c], east=T["east"][r, c], tpi2=T["tpi2"][r, c], tpi10=T["tpi10"][r, c], wf=u * T["zxf"][r, c] + v * T["zyf"][r, c], ws=u * T["zxs"][r, c] + v * T["zys"][r, c], barr=up[k, r, c] - z)
    return [np.array(list(d.values()), np.float32).T for d in (A, B, C, D)], [list(d) for d in (A, B, C, D)]


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier as G
    from sklearn.metrics import roc_auc_score as auc
    rng = np.random.default_rng(0); Z = [np.load(f) for f in sorted(glob.glob("h/**/h_*.npz", recursive=True))]; z = Z[0]["z"]; a = np.concatenate([q["a"] for q in Z]); hi = np.unpackbits(np.concatenate([q["h"] for q in Z]), axis=1)[:, :z.size].reshape(-1, *z.shape).astype(bool)
    t = pd.to_datetime(np.concatenate([q["t"] for q in Z]), format="ISO8601").tz_convert(None); Y = cube(a, hi, np.asarray(t.hour), np.asarray(t.month)); del a, hi
    E = [np.load(f) for f in sorted(glob.glob("e/**/e_*.npz", recursive=True))]; la, lo = E[0]["la"], E[0]["lo"]; P = np.concatenate([q["P"] for q in E]); Q = np.concatenate([q["Q"] for q in E]); te = {pd.Timestamp(str(x)): i for i, x in enumerate(np.concatenate([q["t"] for q in E]))}
    T, up = terrain(z); reg = np.full(z.shape, -1)
    for k, (w, e, s, no) in enumerate(hm.REG.values()): reg[(hm.LON > w) & (hm.LON < e) & (hm.LAT > s) & (hm.LAT < no) & (z >= 200)] = k
    pts = []
    for k in range(5): i = np.argwhere(reg == k); pts.append(i[rng.permutation(len(i))[:1500]])
    pts = np.concatenate(pts); px = (pts[:, 0], pts[:, 1]); rg = reg[px]; X, y, ti, pi = [], [], [], []
    for i, x in enumerate(t):
        w = [te.get(x.floor("h")), te.get(x.ceil("h"))]
        if None in w: continue
        T["hour"], T["month"] = x.hour + x.minute / 60, x.month; ff, names = feats((P[w[0]] + P[w[1]]) / 2, (Q[w[0]] + Q[w[1]]) / 2, la, lo, px, T, up, i); o = Y[i][px]; k = o < 255
        X.append(np.hstack(ff)[k]); y.append(o[k]); ti.append(np.full(k.sum(), i)); pi.append(np.flatnonzero(k))
    X, y, ti, pi = map(np.concatenate, (X, y, ti, pi)); R = rg[pi]; c = np.cumsum([len(n) for n in names]); print("OUT rows", X.shape, "low cloud", y.mean(), names)
    S = {}
    for m, nc in zip("ABCD", c):
        p = np.zeros(len(y), np.float32)
        for k in range(5): tr = np.flatnonzero(R != k); tr = tr[rng.permutation(len(tr))[:1_500_000]]; p[R == k] = G(max_iter=250, learning_rate=.08, max_leaf_nodes=48, min_samples_leaf=300, l2_regularization=1., random_state=0).fit(X[tr, :nc], y[tr]).predict_proba(X[R == k, :nc])[:, 1]
        S[m] = p; print("OUT fitted", m, flush=True)
    day = np.asarray((t - pd.Timestamp("2023-08-01")).days // 10); o = np.argsort(ti * 5 + R, kind="stable"); key = (ti * 5 + R)[o]; sp = np.split(o, np.flatnonzero(np.diff(key)) + 1); IM = [q for q in sp if .05 < y[q].mean() < .95 and len(q) > 200]; I = {m: np.array([auc(y[q], S[m][q]) for q in IM]) for m in S}; ir = np.array([R[q[0]] for q in IM]); idd = np.array([day[ti[q[0]]] for q in IM]); ud = np.unique(idd); by = [np.flatnonzero(idd == u) for u in ud]
    def dif(m, n): d = I[m] - I[n]; bs = [d[np.concatenate([by[j] for j in rng.integers(0, len(ud), len(ud))])].mean() for _ in range(1000)]; return d.mean(), *np.quantile(bs, [.025, .975])
    md = ["# 気象＋地形で山の雲を推定する：抜いた範囲での検証", "", "手順：docs/SLOPE_MODEL_PLAN.md", "", f"標本 {len(y):,}（低い雲 {100 * y.mean():.0f}%）、画像内の比較に使った画像 {len(IM)}", "", "|モデル|AUC（全体）|AUC（1枚の画像の中）|" + "|".join(hm.REG) + "|", "|---|---:|---:|" + "---:|" * 5]
    for m, n in zip("ABCD", ("A 標高・時刻・月", "B ＋ERA5", "C ＋標高に合わせた気象", "D ＋地形・風×地形")): md.append(f"|{n}|{auc(y, S[m]):.3f}|{I[m].mean():.3f}|" + "|".join(f"{I[m][ir == k].mean():.3f}" for k in range(5)) + "|")
    d = [dif("D", "A"), dif("C", "B"), dif("D", "C")]; md += [""] + [f"- {n}：{v[0]:+.3f}（{v[1]:+.3f}〜{v[2]:+.3f}）" for n, v in zip(("D−A", "C−B", "D−C"), d)] + ["", "|範囲|" + "|".join(f"{m}：同じ標高での差の相関" for m in "ABCD") + "|平均の頻度 観測→D|", "|---|" + "---:|" * 5]; ok = 0
    for k, n in enumerate(hm.REG):
        u = np.flatnonzero(rg == k); fr = lambda v: np.bincount(pi, v, len(rg))[u] / np.maximum(np.bincount(pi, minlength=len(rg))[u], 1); zz = z[px][u]; b = np.floor(zz / 100)  # noqa: E731
        def res(f): q = pd.DataFrame(dict(f=f, z=zz, b=b)).groupby("b").filter(lambda g: len(g) >= 15); g = q.groupby("b").mean(); return pd.Series(q.f - np.interp(q.z, g.z, g.f), q.index)
        ob = fr(y.astype(float)); ro = res(ob); cs = [float(np.corrcoef(ro, res(fr(S[m])))[0, 1]) for m in "ABCD"]; ok += cs[3] >= .3; md.append(f"|{n}|" + "|".join(f"{q:.2f}" for q in cs) + f"|{100 * ob.mean():.0f}%→{100 * fr(S['D']).mean():.0f}%|")
    g = d[0][0] >= .03 and d[0][1] > 0; md += ["", "## 判定", "", f"画像内AUC：{'満たす' if g else '満たさない'}。同じ標高での差：{ok}/5範囲で相関0.3以上 → {'満たす' if ok >= 3 else '満たさない'}。"]
    from sklearn.inspection import permutation_importance as pim
    k = rng.permutation(len(y))[:400_000]; M = G(max_iter=250, learning_rate=.08, max_leaf_nodes=48, min_samples_leaf=300, l2_regularization=1., random_state=0).fit(X[k], y[k]); q = rng.permutation(len(y))[:60_000]; im = pim(M, X[q], y[q], scoring="roc_auc", n_repeats=3, random_state=0).importances_mean; nm = sum(names, []); md += ["", "効いた入力（混ぜたときのAUCの低下）：" + "、".join(f"{nm[j]} {im[j]:.3f}" for j in np.argsort(-im)[:12])]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": fit() if sys.argv[1] == "fit" else era5(sys.argv[2])
