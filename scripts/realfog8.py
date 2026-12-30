"""Real fog, eighth stage: does the level correction of Japan belong on mountains surrounded by sea (docs/REALFOG8_PLAN.md)?"""
import glob, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
SEA = ("桜島", "中之島", "諏訪之瀬島", "薩摩硫黄島", "口永良部島"); lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def sea(la, lo_, km=15):
    """Share of sea within km of the points (500 m land grid; water not joined to the open sea counts as land)."""
    from scipy.ndimage import label
    A = pd.read_pickle(G1("land/**/jp.pkl")); L = np.zeros((4400, 5000), bool); L[A.i.astype(int), A.j.astype(int)] = True; w, _ = label(~L); L = w == w[0, -1]; o = []                     # L: open sea
    for a, b in zip(la, lo_):
        i, j = (46 - a) * 200, (b - 122) * 200; r = int(km / .4) + 2; y, x = np.mgrid[max(int(i) - r, 0):min(int(i) + r, 4400), max(int(j) - r, 0):min(int(j) + r, 5000)]; d = np.hypot((y + .5 - i) * .556, (x + .5 - j) * .556 * np.cos(np.radians(a))) <= km; o.append(float(L[y[d], x[d]].mean()))
    return np.array(o)


def weight(s): return 1 - np.clip((np.asarray(s) - .1) / .3, 0, 1)


def hourly(g, T, M):
    """Third-stage probability (no level correction) at the points g for the UTC times T."""
    import realfog as r, realfog_fit2 as r2, xarray as xr
    ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); stop = pd.Timestamp(ds.attrs.get("valid_time_stop_era5t", "2026-12-24")) + pd.Timedelta("23h"); print("OUT ERA5 until", str(stop)[:10], "times", len(T), "usable", sum(t <= stop for t in T)); T = [t for t in T if t <= stop]; la, lon = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= g.lat.min() - .6) & (la <= g.lat.max() + .6)), np.flatnonzero((lon >= g.lon.min() - .6) & (lon <= g.lon.max() + .6)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lon = la[bi], lon[bj]; y, x = (la[0] - g.lat.to_numpy()) * 4, (g.lon.to_numpy() - lon[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; nc = len(lon); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = g.e.to_numpy(float); sec, gx, gy = r.sector(g); V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); O = []
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    for t in T:
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None or not np.isfinite(q[0]).any() for q in R[:1]) or any(q is None for q in R): continue
        Y = {}
        for (k, _, _), q in zip(V, R): q = np.nan_to_num(q, nan=9e3 if k == "cbh" else 0); q = q.reshape(-1, q.shape[-2] * q.shape[-1]); o = sum(q[:, a] * w for a, w in zip(ix, W)); Y["e_" + k] = o.T if o.shape[0] > 1 else o[0]
        f = r2.era(Y, z); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["elev"], D["above"], D["pos"] = z / 1000, (g.e - g.zm).to_numpy() / 1000, ((g.e - g.zlo) / (g.zhi - g.zlo)).to_numpy(); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), sec, gx, gy, z); O.append(pd.DataFrame(dict(t=t, m=g.name.to_numpy(), p0=r2.ens(M, D))))
    return pd.concat(O, ignore_index=True)


def cameras(first="21", last="31"):
    """The thirteen summits of the JMA volcano cameras, days first-last of December 2026: level with and without the correction."""
    import joblib, camera as cm
    from realfog6 import ramp
    from sklearn.metrics import roc_auc_score as auc
    g = pd.read_pickle(G1("cs/**/st.pkl")).reset_index(drop=True); g["sea"] = sea(g.lat, g.lon); g["w"] = weight(g.sea); print("OUT sea share", {n: (round(a, 2), round(b, 2)) for n, a, b in zip(g.name, g.sea, g.w)}); K = cm.table(); K = K[(K.state < 9) & K.day.between(int(first), int(last))].copy(); K["t"] = pd.to_datetime([f"2026-12-{d:02d}" for d in K.day]) + pd.to_timedelta(K.hour - 9, unit="h"); P = hourly(g, sorted(K.t.unique().tolist()) and [pd.Timestamp(v) for v in sorted(K.t.unique())], joblib.load(G1("frozen/models.joblib"))); W = K.merge(P, on=["m", "t"]).merge(g[["name", "e", "sea", "w"]].rename(columns={"name": "m"}), on="m"); r = ramp(W.e.to_numpy(float), "c"); W["v11"], W["rule"] = si(lo(W.p0) + r), si(lo(W.p0) + r * W.w); W["full"], W["any"] = (W.state == 2).astype(float), (W.state > 0).astype(float); W["obs"] = (W.full + W["any"]) / 2; h = W.groupby("m").agg(n=("obs", "size"), days=("day", "nunique"), e=("e", "first"), sea=("sea", "first"), full=("full", "mean"), any=("any", "mean"), obs=("obs", "mean"), p0=("p0", "mean"), v11=("v11", "mean"), rule=("rule", "mean")); print("OUT hours", len(W), "days", sorted(W.day.unique().tolist())); print((h.assign(**{k: 100 * h[k] for k in ("full", "any", "obs", "p0", "v11", "rule")})).round(1).sort_values("sea").to_string())
    for nm, k in (("sea, five mountains", h.index.isin(SEA)), ("Unzen", h.index.str.contains("雲仙")), ("inland, seven", h.sea < .1)):
        q = h[k]; print("OUT", nm, "n", int(q.n.sum()), {c: ("mean abs %.1f" % (100 * abs(q[c] - q.obs).mean()), "signed %.1f" % (100 * (q[c] - q.obs).mean())) for c in ("p0", "v11", "rule")})
    y = W["any"].astype(int); print("OUT AUC", {c: round(float(auc(y, W[c])), 3) for c in ("p0", "v11", "rule")}, "sea", {c: round(float(auc(y[W.m.isin(SEA)], W[c][W.m.isin(SEA)])), 3) for c in ("p0", "v11", "rule")}); Path("r8").mkdir(exist_ok=True); W.to_pickle("r8/cameras.pkl")



def honshu():
    """S2-S4 at Daisen (automatic reading), and the photographs read by eye at Daisen, Bandai, Hotaka and Rausu for reference."""
    import cloudline as c
    from realfog6 import ramp
    from sklearn.metrics import roc_auc_score as auc
    H = {68: 540, 80: 540, 93: 540, 74: 720}; NM = {68: "Daisen", 80: "Bandai", 93: "Hotaka", 74: "Rausu"}; X = [dict(np.load(f)) for f in sorted(glob.glob("cm/**/m_*.npz", recursive=True))]; t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])) + pd.Timedelta("9h"); fog, met = (np.concatenate([x[k] for x in X]) for k in ("fog", "met")); no, z, la, lo_ = (X[0][k] for k in ("no", "z", "la", "lo")); R = [c.ratio("47821099999", range(2005, 2015)), c.ratio("47818099999", range(2013, 2023)), c.ratio("47690099999", range(2013, 2023))]; r3 = lambda d: np.mean([f(np.asarray(d, float), True) for f in R], 0)  # noqa: E731
    S = {k: float(sea(la[no == k][::7], lo_[no == k][::7]).mean()) for k in H}; print("OUT sea share within 15 km", {NM[k]: (round(v, 2), round(float(weight(v)), 2)) for k, v in S.items()}); dist = {}
    for k in H: L, _ = c.patches(k, 960, H[k]); d = c.elevation(k, 960, H[k])[1]; dist[k] = {u: float(np.median(d[L == u])) / 1000 for u in np.unique(L[L > 0])}
    def at(k, h):
        q = np.flatnonzero(no == k); w = np.exp(-.5 * ((z[q] - h) / 50) ** 2); w /= w.sum(); P = fog[:, q]; L0 = lo(P) - ramp(z[q], "c")[None]; return pd.DataFrame(dict(h=h, t0=t, v11=P @ w, p0=si(L0) @ w, rule=si(L0 + (ramp(z[q], "c") * weight(S[k]))[None]) @ w, rain=np.expm1(met[:, q, 0].mean(1)) / 10, zm=float(z[q] @ w)))
    D = pd.read_pickle(G1("cb/**/patches.pkl")); D["t0"] = D.t.dt.floor("h")
    M = D[(D.cam == 68) & D.p.notna()]; M = M.merge(pd.concat([at(68, h) for h in np.sort(M.h.unique())]), on=["h", "t0"]); M["hid"] = (M.p > .5).astype(float); M["d"] = M.pid.map(dist[68]); M["seen"] = M.hid * r3(M.d); print("OUT Daisen photographs", M.t.nunique(), str(M.t.min())[:10], str(M.t.max())[:10], "distance %.1f-%.1f km" % (M.d.min(), M.d.max()), "pixel elevation minus band %.0f to %.0f m" % ((M.zm - M.h).min(), (M.zm - M.h).max()))
    a, u = c.shape(M.assign(hid=M.seen, fog=M.v11)), c.shape(M.assign(fog=M.v11)); e = np.mean([abs(a["fog_top"] - a["hid_top"]), abs(a["fog_mid"] - a["hid_mid"])]); ra = a["fog_slope"] / a["hid_slope"]; A = auc(M.hid, M.v11); print("OUT S2 Daisen: top seen %.1f (not corrected %.1f) RealFog %.1f | middle %.1f (%.1f) RealFog %.1f -> mean difference %.1f" % (a["hid_top"], u["hid_top"], a["fog_top"], a["hid_mid"], u["hid_mid"], a["fog_mid"], e), bool(e <= 10)); print("OUT S3 slope per 100 m seen %.2f RealFog %.2f ratio %.2f" % (a["hid_slope"], a["fog_slope"], ra), bool(.67 <= ra <= 1.5)); print("OUT S4 AUC %.3f" % A, bool(A >= .8)); q = 100 * M.groupby("h")[["seen", "hid", "v11", "p0"]].mean(); print("OUT profile Daisen (seen, not corrected, v1.1, without level correction)", {int(h): tuple(v) for h, v in zip(q.index, q.round(1).to_numpy().tolist())}); q = 100 * M.groupby([M.t0.dt.month, M.t0.dt.hour])[["seen", "v11"]].mean(); print("OUT by hour", (100 * M.groupby(M.t0.dt.hour)[["seen", "v11"]].mean()).round(1).to_dict("index"), "by month", (100 * M.groupby(M.t0.dt.month)[["seen", "v11"]].mean()).round(1).to_dict("index")); rng = np.random.default_rng(3); day = M.t0.dt.normalize(); G = {k: g for k, g in M.groupby(day)}; K = list(G); B = [c.shape(pd.concat([G[K[i]] for i in rng.integers(0, len(K), len(K))]).assign(hid=lambda v: v.seen, fog=lambda v: v.v11)) for _ in range(200)]; print("OUT 95%% of the difference top %.1f to %.1f, middle %.1f to %.1f" % (*np.quantile([b["fog_top"] - b["hid_top"] for b in B], [.025, .975]), *np.quantile([b["fog_mid"] - b["hid_mid"] for b in B], [.025, .975])))
    Y = c.truth(); Y = Y[Y.cam.isin(H)]
    for k in H:
        y = Y[Y.cam == k]; o = []
        for sec, g in y.groupby("sec"):
            for h in sorted({(u % 100) * 50 + 25 for u in dist[k] if u // 100 == sec}): o.append(g.assign(h=h, d=dist[k][sec * 100 + (h - 25) // 50], eye=np.where(g.base == 0, 1., np.where(g.base == 9999, 0., (h > g.base).astype(float)))))
        E = pd.concat(o); E["t0"] = E.t.dt.floor("h"); E = E.merge(pd.concat([at(k, h) for h in np.sort(E.h.unique())]), on=["h", "t0"]); E["seen"] = E.eye * r3(E.d); hs = np.sort(E.h.unique()); T = np.array_split(hs, 3); print("OUT eye", NM[k], "photographs", E.t.nunique(), "| lower, middle, upper third of the elevations", [(int(x[0]), int(x[-1])) for x in T], *["%s %s" % (n, [round(100 * float(E[n][E.h.isin(x)].mean()), 1) for x in T]) for n in ("seen", "eye", "v11", "rule", "p0")], "AUC v1.1 %.3f" % auc(E.eye, E.v11)); ed = E.groupby("t").eye.mean(); w = E[E.t.isin(ed[ed < 1].index)]; print("OUT eye, photographs with some slope visible only", NM[k], w.t.nunique(), *["%s %s" % (n, [round(100 * float(w[n][w.h.isin(x)].mean()), 1) for x in T]) for n in ("eye", "v11", "rule", "p0")])
    Path("r8").mkdir(exist_ok=True); M.to_pickle("r8/daisen.pkl")

if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
