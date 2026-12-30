"""Kyushu above 600 m in 2026: share of the time with the slope inside the cloud, from the low cloud of Himawari and the upper air of the 5 km model of JMA (docs/REALFOG20_PLAN.md). sat YEAR | maps"""
import glob, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import realfog10 as r10, realfog17 as r17
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
BOX = (29.3, 34.0, 129.3, 132.2); LV = r17.LEV


def windows():
    """Land pixels of Kyushu within 8 pixels of ground above 600 m; `slope` marks the pixels above 600 m."""
    import slope_japan as sj
    from scipy.ndimage import maximum_filter
    q = np.load(G1("p/**/px.npz")); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); m = np.flatnonzero((la > BOX[0]) & (la < BOX[1]) & (lo > BOX[2]) & (lo < BOX[3]) & ~((la > 33.85) & (lo > 131.0)) & ~((la > 32.5) & (lo > 132.05))); i, j = q["i"][m].astype(int), q["j"][m].astype(int); r, c, z = i - i.min() + 8, j - j.min() + 8, q["z"][m].astype(float); H = np.zeros((r.max() + 9, c.max() + 9), bool); H[r, c] = z >= 600; k = maximum_filter(H, 17)[r, c]
    return pd.DataFrame(dict(px=m, no=1, r=r, c=c, z=z, la=la[m], lo=lo[m], slope=z >= 600))[k].reset_index(drop=True), len(q["z"])


def sat(year): r10.windows = windows; r10.sat(year)


def upper(g, t):
    """Profiles of the 5 km model at the pixels g for the UTC times t (all multiples of 3 h), as the eight variables of the formula."""
    import msm
    ny, nx, n = 253, 241, 80; k = (np.array([v.timestamp() for v in t]) // 10800).astype(int); y, x = (g.la.to_numpy() - 22.4) / .1, (g.lo.to_numpy() - 120) / .125; i0, i1, j0, j1 = int(y.min()), int(y.max()) + 2, int(x.min()), int(x.max()) + 2; Q = {}
    def rd(a):
        v, p, c = a; q = r17.om(f"{r17.UP}{v}_{p}hPa/chunk_{c}.om"); return a, None if q is None else q.reshape(ny, nx, -1)[i0:i1, j0:j1].copy()
    ch = sorted(set(k // n)); V = ("relative_humidity", "geopotential_height", "vertical_velocity")
    with ThreadPoolExecutor(10) as ex: R = dict(ex.map(rd, [(v, p, c) for v in V for p in LV for c in ch]))
    i, j = np.floor(y).astype(int) - i0, np.floor(x).astype(int) - j0; fy, fx = (y - i0 - i), (x - j0 - j); bil = lambda a: a[i, j] * (1 - fy) * (1 - fx) + a[i, j + 1] * (1 - fy) * fx + a[i + 1, j] * fy * (1 - fx) + a[i + 1, j + 1] * fy * fx  # noqa: E731
    a, b = np.round((g.la.to_numpy() - 22.4) / .05).astype(int), np.round((g.lo.to_numpy() - 120) / .0625).astype(int); zs = msm.chunk("static/HSURF.om", None)[a, b]; h = k * 3; sc = sorted(set(h // 114))
    def sf(c):
        try: return c, {v: msm.chunk(v, c)[a, b] for v in r17.SURF}
        except Exception as e: print("OUT no surface chunk", c, str(e)[:60]); return c, None
    with ThreadPoolExecutor(4) as ex: S = dict(ex.map(sf, sc))
    z = g.z.to_numpy(); O = {}
    for u, kk, hh in zip(t, k, h):
        c, m = kk // n, kk % n; L = {v: [R[v, p, c] for p in LV] for v in V}; s = S[hh // 114]
        if s is None or any(q is None or q.shape[2] <= m for v in V for q in L[v]): continue
        P = {v: np.stack([bil(q[:, :, m]) for q in L[v]]) for v in V}; Z = P["geopotential_height"] * 10
        if not np.isfinite(Z).all(): continue
        def at(A, w):
            e = np.clip((Z <= w).sum(0) - 1, 0, len(LV) - 2); r = np.arange(len(w)); f = np.clip((w - Z[e, r]) / (Z[e + 1, r] - Z[e, r]), 0, 1); return A[e, r] * (1 - f) + A[e + 1, r] * f
        q = {v: s[v][:, hh % 114] for v in r17.SURF}; T, H = q["temperature_2m"], np.clip(q["relative_humidity_2m"], 1, 100); G = np.log(H / 100) + 17.625 * T / (243.04 + T); Td = 243.04 * G / (17.625 - G); RH = P["relative_humidity"]
        O[u] = np.stack([at(RH, z), at(RH, z - 300), at(RH, z + 500), at(P["vertical_velocity"], z), np.clip((zs + 125 * (T - Td) - z) / 1000, -3, 3), q["cloud_cover_low"] / 100, np.log1p(np.nan_to_num(q["precipitation"])), np.hypot(q["wind_u_component_10m"], q["wind_v_component_10m"])], 1).astype(np.float32)
    return O


def maps():
    import joblib
    from scipy.ndimage import uniform_filter
    M = joblib.load(G1("m19/**/model.joblib")); F = sorted(glob.glob("s10/**/s_*.npz", recursive=True)); X = [np.load(f) for f in F]; W = pd.read_pickle(G1("s10/**/win.pkl")); t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])); s = np.concatenate([x["s"] for x in X]); A = np.concatenate([x["a"] for x in X]); hod = t.hour * 60 + t.minute; J = t + pd.Timedelta("9h"); mon = J.month; g = W[W.slope].reset_index(drop=True); print("OUT images", len(t), "pixels", len(W), "above 600 m", len(g), "elevation", g.z.describe().round(0).to_dict()); ht = pd.DatetimeIndex(np.concatenate([X[-2]["ht"], X[-1]["ht"]])); H = np.concatenate([X[-2]["h"], X[-1]["h"]]); hx = pd.Series(np.arange(len(ht)), index=ht); hx = hx[~hx.index.duplicated()]
    r, c, p = W.r.to_numpy(), W.c.to_numpy(), np.flatnonzero(W.slope); y, x = r[p], c[p]; shp = (r.max() + 9, c.max() + 9); box = lambda v, k: uniform_filter(v, k, mode="constant")[y, x]  # noqa: E731
    land = np.zeros(shp, np.float32); land[r, c] = 1; L3 = box(land, 3); z = g.z.to_numpy(); C = {}
    for hm in (1380, 90, 180, 360):
        for m in range(1, 13):
            w = np.flatnonzero((s == 9) & (hod == hm) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1])); q = A[w].copy(); q[q >= 251] = 255; n = (q < 255).sum(0); q = np.sort(q, 0); C[hm, m] = np.where(n >= 25, q[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), np.arange(A.shape[1])], 255).astype(np.float32)
    def look(k):
        a, cl = A[k].astype(np.float32), C[hod[k], mon[k]]; ok = (a < 251) & (cl < 255); G, V, SN, MI = (np.zeros(shp, np.float32) for _ in range(4)); G[r, c] = np.where(ok, (a - cl) * .005, 0); V[r, c] = ok; SN[r, c] = a == 253; MI[r, c] = a == 255; ice, bad = box(SN, 3) / L3 >= .5, box(MI, 3) / L3 >= .5; e3, e15 = (np.where(ice, 0, box(G, w) / np.maximum(box(V, w), 1e-6)) for w in (3, 15)); u = hx.get(t[k]); top = H[int(u)][p] if u is not None else np.full(len(p), np.nan); low = np.where(ok, a > cl + 16, False)[p] & ~ice; o = np.stack([e3, e15, ice, np.clip(np.nan_to_num((top - z) / 1000, nan=-1.5), -1.5, 8), np.isnan(top)], 1).astype(np.float32); o[bad] = np.nan; return o, np.where(bad, np.nan, low)
    k9 = {v: i for i, v in enumerate(t)}; D = pd.date_range("2025-12-10", "2026-11-30"); B = pd.read_pickle(G1("m19/**/rows.pkl")); ML = {0: M, **{n: r17.learner(B[B.cam != n], r17.MF + r17.SF) for n in (60, 58, 59)}}; LO, LN = np.zeros((4, 2, 3, len(p))), np.zeros((2, 3, len(p))); need = [d + pd.Timedelta(hours=h - 9) for d in D for h in (9, 12, 15)]; E = upper(g, need); print("OUT hours of the model", len(E), "of", len(need)); acc = {}
    for d in D:
        for h in (9, 12, 15):
            u = d + pd.Timedelta(hours=h - 9)
            if u not in E: continue
            if h == 9:
                q = [(look(k9[v]) if v in k9 else None) for v in (d - pd.Timedelta("1h"), d + pd.Timedelta("90min"))]
                if q[0] is None and q[1] is None: continue
                q = [v if v is not None else q[1 - i] for i, v in enumerate(q)]; (a, la), (b, lb) = q; a, la, b, lb = np.where(np.isnan(a), b, a), np.where(np.isnan(la), lb, la), np.where(np.isnan(b), a, b), np.where(np.isnan(lb), la, lb); S_, low = .6 * a + .4 * b, .6 * la + .4 * lb
            elif u in k9: S_, low = look(k9[u])
            else: continue
            X_ = np.hstack([E[u], S_]); ok = np.isfinite(X_).all(1); f = np.full(len(p), np.nan); f[ok] = M.predict_proba(X_[ok])[:, 1]; w = np.isfinite(f); a_, b_ = int(5 <= d.month <= 10), (9, 12, 15).index(h); LN[a_, b_] += w
            for v, m_ in enumerate(ML.values()): LO[v, a_, b_][ok] += m_.predict_proba(X_[ok])[:, 1]
            ice = S_[:, 2]; q = acc.setdefault((d.month, h), np.zeros((8, len(p)))); f0, l0, i0 = np.nan_to_num(f), np.where(w, np.nan_to_num(low), 0), np.where(w, np.nan_to_num(ice), 0); clr = np.where(w, np.clip(1 - l0 - i0, 0, 1), 0); q += np.stack([w, f0, l0, f0 * l0, i0, f0 * i0, clr, f0 * clr])
    K = sorted(acc); Q = np.stack([acc[k] for k in K]); Path("k20").mkdir(exist_ok=True); np.savez_compressed("k20/loo.npz", f=LO / LN[None], n=LN, model=list(ML), la=g.la, lo=g.lo, z=g.z); np.savez_compressed("k20/kyushu2026.npz", q=Q.astype(np.float32), month=[k[0] for k in K], hour=[k[1] for k in K], la=g.la, lo=g.lo, z=g.z, i=g.px); print("OUT months x hours", len(K), "hours per pixel", Q[:, 0].sum(0).min(), Q[:, 0].sum(0).max())
    mo, hr = np.array([k[0] for k in K]), np.array([k[1] for k in K])
    def share(m, a=None):
        q = Q[m] if a is None else Q[m][:, :, a]; n = q.sum(0); return n[1] / n[0], n[2] / n[0], n[3] / np.maximum(n[2], 1e-6), n[4] / n[0]
    REG = {"Yakushima": (30.1, 30.5, 130.3, 130.7), "Aso": (32.7, 33.0, 130.9, 131.2), "Kirishima": (31.8, 32.05, 130.7, 131.0), "Kuju": (33.0, 33.2, 131.1, 131.4), "Unzen": (32.65, 32.85, 130.2, 130.4), "central mountains": (32.05, 32.7, 130.8, 131.5), "Osumi": (31.2, 31.6, 130.7, 131.1)}
    for tag, m in (("May-Oct", (mo >= 5) & (mo <= 10)), ("Nov-Apr", (mo < 5) | (mo > 10))):
        f, l, fl, i_ = share(m); T = []
        for n_, (a0, a1, o0, o1) in REG.items():
            for z0, z1 in ((600, 900), (900, 1200), (1200, 1500), (1500, 2000)):
                k = ((g.la > a0) & (g.la < a1) & (g.lo > o0) & (g.lo < o1) & (g.z >= z0) & (g.z < z1)).to_numpy()
                if k.sum() >= 8: T.append(dict(place=n_, band=f"{z0}-{z1}", n=k.sum(), fog=100 * f[k].mean(), low=100 * l[k].mean(), inside=100 * Q[m][:, 3][:, k].sum() / Q[m][:, 2][:, k].sum(), hidden=100 * i_[k].mean(), **{f"fog{h}": 100 * (Q[m & (hr == h)][:, 1][:, k].sum() / Q[m & (hr == h)][:, 0][:, k].sum()) for h in (9, 12, 15)}))
        print("OUT", tag); print(pd.DataFrame(T).round(0).to_string(index=False))
    import cloudline as cl
    for n_ in (60, 58, 59):
        a, d, R = cl.VIEW[n_]; pa, po = cl.POS[n_]; yy, xx = pa + d * np.cos(np.radians(a)) / 111200, po + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(pa))); k = (np.hypot((g.la - yy) * 111200, (g.lo - xx) * 111320 * np.cos(np.radians(pa))) <= R).to_numpy(); f = share(np.ones(len(K), bool))[0]; print("OUT photographed slope", n_, "pixels", int(k.sum()), "elevation %.0f-%.0f" % (g.z[k].min(), g.z[k].max()), "share in fog by elevation", {int(b): round(100 * float(f[k & (g.z // 200 * 200 == b).to_numpy()].mean())) for b in np.unique(g.z[k] // 200 * 200)})
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(11, 11.5)); m1, m2 = (mo >= 5) & (mo <= 10), (mo < 5) | (mo > 10)
    for a, (m, lab) in zip(ax, ((m1, "May-Oct"), (m2, "Nov-Apr"))):
        f, l, fl, _ = share(m)
        for b, v, t_ in zip(a, (l, fl, f), ("low cloud seen (%)", "of these, slope inside the cloud (%)", "slope inside the cloud, all hours (%)")): q = b.scatter(g.lo, g.la, c=100 * v, s=1.1, marker="s", cmap="Blues" if t_[0] == "l" else "viridis", vmin=0, vmax=80 if t_[0] != "s" else 60, linewidths=0); b.set_title(f"{lab}: {t_}", fontsize=9); b.set_aspect(1.17); b.tick_params(labelsize=7); fig.colorbar(q, ax=b, shrink=.6)
    fig.tight_layout(); fig.savefig("k20/kyushu2026.png", dpi=95)


REG = {"屋久島": (30.1, 30.5, 130.3, 130.7), "阿蘇": (32.7, 33.0, 130.9, 131.2), "霧島": (31.8, 32.05, 130.7, 131.0), "九重": (33.0, 33.2, 131.1, 131.4), "九州山地": (32.05, 32.7, 130.8, 131.5), "大隅": (31.2, 31.6, 130.7, 131.1)}


def v11(part, n):
    """RealFog v1.1 at the same pixels and hours (docs/REALFOG21_PLAN.md B), with the steps of the published map (realfog6.natmap)."""
    import realfog6 as r6, shutil
    f = G1("land/**/jp.pkl"); G = pd.read_pickle(f); G = G[(G.la > BOX[0]) & (G.la < BOX[1]) & (G.lo > BOX[2]) & (G.lo < BOX[3]) & (G.z >= 600)].reset_index(drop=True); shutil.rmtree("land"); Path("land").mkdir(); G.to_pickle("land/jp.pkl"); print("OUT pixels", len(G)); r6.mapslots = lambda per=1: [d + pd.Timedelta(hours=h - 9) for d in pd.date_range("2025-12-10", "2026-11-30") for h in (9, 12, 15)]; r6.natmap(part, n, "c")


def improve():
    """B1-B3: the climatology of v1.1 moved by the difference of 2026, at the photographed slopes (each left out of the formula) and at the two stations."""
    import rasterio, cloudline as cl
    from scipy.spatial import cKDTree
    lo_ = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))); si = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    K = np.load(G1("k21/**/loo.npz")); la, lo, z = K["la"], K["lo"], K["z"]; N = K["f"]; mod = K["model"].tolist(); G = pd.read_pickle(G1("landk/**/jp.pkl")); G = G[(G.la > BOX[0]) & (G.la < BOX[1]) & (G.lo > BOX[2]) & (G.lo < BOX[3]) & (G.z >= 600)].reset_index(drop=True); L = [np.load(f) for f in sorted(glob.glob("nm/**/nm_*.npz", recursive=True))]; nh = sum(x["nh"] for x in L); import realfog6 as r6; hi = [r6.H8.index(v) for v in (0, 3, 6)]; U = (sum(x["U_fog"].astype(np.float64) for x in L)[:, hi] / nh[:, hi][..., None]); print("OUT v1.1 of 2026: hours by half-year and hour", nh[:, hi].tolist()); d, i = cKDTree(np.c_[G.la, G.lo]).query(np.c_[la, lo]); print("OUT pixels matched", int((d < 1e-4).sum()), "of", len(la), "elevation difference", round(float(abs(G.z.to_numpy()[i] - z).max()), 1)); ok = d < 1e-4; V = np.where(ok, U[:, :, i], np.nan)
    C = np.full((2, 3, len(la)), np.nan)
    for a, f in ((1, "may-oct"), (0, "nov-apr")):
        with rasterio.open(G1(f"rf/**/*_fog_by_hour_{f}.tif")) as src: r, c = rasterio.transform.rowcol(src.transform, lo, la); q = src.read([4, 5, 6])[:, r, c].astype(float); q[q == src.nodata] = np.nan; C[a] = q * 1e-4
    ok &= np.isfinite(C).all((0, 1)) & np.isfinite(V).all((0, 1)); print("OUT usable pixels", int(ok.sum()), "| means %: climatology v1.1", (100 * C[:, :, ok].mean(2)).round(1).tolist(), "v1.1 of 2026", (100 * V[:, :, ok].mean(2)).round(1).tolist(), "new 2026", (100 * N[0][:, :, ok].mean(2)).round(1).tolist())
    xy = np.c_[la * 111.2, lo * 111.32 * np.cos(np.radians(32))]; T = cKDTree(xy[ok]); zi = z[ok]; nb = T.query_ball_point(xy, 7.5); D = lo_(N) - lo_(V)[None]; Do = D[:, :, :, ok]; S = np.full_like(D, np.nan)
    for p, k in enumerate(nb):
        if len(k): k = np.array(k); w = np.exp(-.5 * (((xy[ok][k] - xy[p]) ** 2).sum(1) / 2.5 ** 2 + ((zi[k] - z[p]) / 100) ** 2)); S[:, :, :, p] = Do[:, :, :, k] @ w / max(w.sum(), 1e-9)
    I = si(lo_(C)[None] + S); print("OUT shift in log-odds, full formula, by half-year (Nov-Apr, May-Oct) and hour", np.nanmean(S[0][:, :, ok], 2).round(2).tolist()); P = pd.read_pickle(G1("r14/**/ten.pkl")); P = P[P.t0.dt.hour.isin([9, 12, 15])]; R = []
    for n, nm, m in ((60, "Yakushima", 60), (58, "Aso", 58), (59, "Kirishima", 59), (101, "Kuju", 0)):
        a, dist, rad = cl.VIEW[n]; pa, po = cl.POS[n]; yy, xx = pa + dist * np.cos(np.radians(a)) / 111200, po + dist * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(pa))); k = np.flatnonzero((np.hypot((la - yy) * 111200, (lo - xx) * 111320 * np.cos(np.radians(pa))) <= rad) & ok); g = P[P.cam == n].copy(); g["half"], g["hh"] = g.t0.dt.month.between(5, 10).astype(int), g.t0.dt.hour.map({9: 0, 12: 1, 15: 2}); hs = np.sort(g.h.unique()); hs = hs[(hs >= z[k].min() - 50) & (hs <= z[k].max() + 50)]; top, mid = hs[-2:], np.array_split(hs, 3)[1]; o = g.groupby(["half", "hh", "h"]).seen.agg(["mean", "size"]); e = {}
        for (ha, hh) in sorted(set(zip(g.half, g.hh))):
            for tag, bb in (("top", top), ("mid", mid)):
                y = o.loc[(ha, hh)].reindex(bb); 
                if y["size"].min() < 10: continue
                w = np.exp(-.5 * ((z[k][None] - bb[:, None]) / 50) ** 2); w /= w.sum(1, keepdims=True); f = lambda v: float((w @ v[ha, hh][k]).mean()); R.append(dict(slope=nm, half=("Nov-Apr", "May-Oct")[ha], hour=(9, 12, 15)[hh], part=tag, n=int(y["size"].mean()), photo=100 * y["mean"].mean(), v11=100 * f(C), new=100 * f(I[mod.index(m)]), v26=100 * f(V), new26=100 * f(N[mod.index(m)])))  # noqa: B023, E731
        print("OUT slope", nm, "pixels", len(k), "bands", hs.astype(int).tolist())
    R = pd.DataFrame(R); print(R.round(0).to_string(index=False)); E = R.assign(e_v11=(R.v11 - R.photo).abs(), e_new=(R.new - R.photo).abs(), s_v11=R.v11 - R.photo, s_new=R.new - R.photo).groupby("slope")[["e_v11", "e_new", "s_v11", "s_new"]].mean(); print("OUT error by slope"); print(E.round(1).to_string()); print("OUT mean", E.mean().round(2).to_dict())
    st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); ob = pd.concat([pd.read_pickle(G1("t5/**/new.pkl"))[["s", "t", "any"]], pd.read_pickle(G1("f6/**/any_pred.pkl"))[["s", "t", "any"]]]).drop_duplicates(["s", "t"]); j = ob.t + pd.Timedelta("9h"); ob["half"], ob["h"] = j.dt.month.between(5, 10).astype(int), j.dt.hour; Q = []
    for s in ("47821099999", "47818099999"):
        v = st[st.s == s].iloc[0]; d_ = np.hypot((la - v.lat) * 111.2, (lo - v.lon) * 94); k = np.flatnonzero((d_ <= 2.5) & ok); k = k[np.argmin(abs(z[k] - v.e) + 60 * d_[k])]
        for ha in (0, 1):
            for hh, h in enumerate((9, 12, 15)):
                y = ob[(ob.s == s) & (ob.half == ha) & (ob.h == h)]["any"]
                if len(y) >= 50: Q.append(dict(station=v["name"], half=("Nov-Apr", "May-Oct")[ha], hour=h, n=len(y), obs=100 * y.mean(), v11=100 * C[ha, hh, k], new=100 * I[0][ha, hh, k]))
    Q = pd.DataFrame(Q); print(Q.round(1).to_string(index=False)); q = Q.assign(e1=(Q.v11 - Q.obs).abs(), e2=(Q.new - Q.obs).abs()).groupby("station")[["e1", "e2"]].mean(); print("OUT stations", q.round(2).to_dict("index")); print("OUT B1", bool(E.e_new.mean() < E.e_v11.mean()), "B2", bool((q.e2 <= q.e1 + 1).all()), "B3", bool(E.e_new["Kuju"] <= E.e_v11["Kuju"] + 1)); Path("k21o").mkdir(exist_ok=True); np.savez_compressed("k21o/improved.npz", new=I.astype(np.float32), clim=C, shift=S.astype(np.float32), v26=V, n26=N.astype(np.float32), la=la, lo=lo, z=z, ok=ok); R.to_csv("k21o/slopes.csv", index=False); Q.to_csv("k21o/stations.csv", index=False)


YB = (30.1, 30.5, 130.3, 130.72)


def ycheck():
    """Y1, Y2 (docs/REALFOG22_PLAN.md): the formula of the 5 km model alone, all hours of the photographs, Yakushima left out."""
    import joblib
    from sklearn.metrics import roc_auc_score as auc
    A = (60, 58, 59, 68, 80); P = pd.read_pickle(G1("r14/**/ten.pkl")); P = P[P.cam.isin(A) & (P.t0 >= "2025-12-10")].copy(); P = P[[v for v in P if not v.startswith("m_")]]; P["t"] = (P.t0 - pd.Timedelta("9h")).astype("datetime64[ns]"); q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]).astype("datetime64[ns]"); nm = list(q["name"]); O = []
    for (n, h), g in P.groupby(["cam", "h"]): d = r17.profile(q, nm.index(str(n)), h); d["t"] = t; O.append(g.merge(d, on="t"))
    B = pd.concat(O, ignore_index=True); B = B[B[r17.MF].notna().all(axis=1)].reset_index(drop=True); B["hr"] = B.t0.dt.hour; print("OUT photographs by hour", B.groupby(["cam", "hr"]).t.nunique().unstack().to_dict("index")); B["new"] = np.nan
    for n in A: k = (B.cam == n).to_numpy(); B.loc[k, "new"] = r17.learner(B[~k], r17.MF).predict_proba(B.loc[k, r17.MF].to_numpy(float))[:, 1]
    R = []
    for (n, hr), g in B.groupby(["cam", "hr"]):
        hs = np.sort(g.h.unique()); r = dict(cam=n, hour=hr, n=g.t.nunique())
        for tag, b in (("top", hs[-2:]), ("mid", np.array_split(hs, 3)[1])): v = 100 * g[g.h.isin(b)][["seen", "v11", "new"]].mean(); r.update({tag: v.seen, tag + "_v11": v.v11, tag + "_new": v.new})
        r["e_v11"], r["e_new"] = (np.mean([abs(r["top_" + k] - r["top"]), abs(r["mid_" + k] - r["mid"])]) for k in ("v11", "new")); r["auc_v11"], r["auc_new"] = (auc(g.hid, g[k]) if g.hid.nunique() == 2 else np.nan for k in ("v11", "new")); R.append(r)
    R = pd.DataFrame(R); print(R.round(2).to_string(index=False)); y = R[(R.cam == 60) & R.hour.isin([6, 9, 12, 15, 18])].set_index("hour"); a, b = y.e_v11.mean(), y.e_new.mean(); two = y.loc[[6, 18]]; print("OUT Yakushima, five hours: v1.1 %.1f new %.1f" % (a, b)); print("OUT Y1", bool(b <= a / 2), "Y2", bool(((two.e_new < two.e_v11) & (two.e_new <= 10)).all())); Path("k22").mkdir(exist_ok=True); joblib.dump({0: r17.learner(B, r17.MF), 60: r17.learner(B[B.cam != 60], r17.MF)}, "k22/noon_free.joblib"); R.to_csv("k22/hours.csv", index=False)


def v11y(part, n):
    """RealFog v1.1 on Yakushima at 18, 21, 0, 3 and 6 h of the same year."""
    import realfog6 as r6, shutil
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[(G.la > YB[0]) & (G.la < YB[1]) & (G.lo > YB[2]) & (G.lo < YB[3]) & (G.z >= 600)].reset_index(drop=True); shutil.rmtree("land"); Path("land").mkdir(); G.to_pickle("land/jp.pkl"); print("OUT pixels", len(G)); r6.mapslots = lambda per=1: [d + pd.Timedelta(hours=h - 9) for d in pd.date_range("2025-12-10", "2026-11-30") for h in (0, 3, 6, 18, 21)]; r6.natmap(part, n, "c")


def yaku():
    """The climatology of Yakushima at the eight hours, moved by the difference of 2026; check with Yakushima left out; files of the candidate."""
    import joblib, rasterio, realfog6 as r6, cloudline as cl
    from scipy.spatial import cKDTree
    lo_ = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))); si = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    H = (0, 3, 6, 9, 12, 15, 18, 21); K = np.load(G1("k21/**/loo.npz")); k = np.flatnonzero((K["la"] > YB[0]) & (K["la"] < YB[1]) & (K["lo"] > YB[2]) & (K["lo"] < YB[3])); g = pd.DataFrame(dict(la=K["la"][k], lo=K["lo"][k], z=K["z"][k])); mod = K["model"].tolist(); n = len(g); print("OUT pixels of Yakushima", n); N = np.full((2, 2, 8, n), np.nan)                  # full formula / Yakushima left out, half-year, hour
    for a, m in enumerate((0, 60)):
        for b, h in enumerate((9, 12, 15)): N[a, :, H.index(h)] = K["f"][mod.index(m)][:, b][:, k]
    M = joblib.load(G1("k22/**/noon_free.joblib")); D = pd.date_range("2025-12-10", "2026-11-30"); need = [d + pd.Timedelta(hours=h - 9) for d in D for h in (0, 3, 6, 18, 21)]; E = upper(g, need); print("OUT hours of the model", len(E), "of", len(need)); S, C_ = np.zeros((2, 2, 8, n)), np.zeros((2, 8, n))
    for t, x in E.items():
        j = t + pd.Timedelta("9h"); ha, hh = int(5 <= j.month <= 10), H.index(j.hour); ok = np.isfinite(x).all(1); C_[ha, hh] += ok
        for a, m in enumerate((0, 60)): S[a, ha, hh][ok] += M[m].predict_proba(x[ok])[:, 1]
    for h in (0, 3, 6, 18, 21): i = H.index(h); N[:, :, i] = S[:, :, i] / C_[None, :, i]
    V = np.full((2, 8, n), np.nan)
    for pat, box, hs in (("nm/**/nm_*.npz", BOX, (9, 12, 15)), ("nmy/**/nm_*.npz", YB, (0, 3, 6, 18, 21))):
        G = pd.read_pickle(G1("landk/**/jp.pkl")); G = G[(G.la > box[0]) & (G.la < box[1]) & (G.lo > box[2]) & (G.lo < box[3]) & (G.z >= 600)].reset_index(drop=True); L = [np.load(f) for f in sorted(glob.glob(pat, recursive=True))]; nh = sum(x["nh"] for x in L); U = sum(x["U_fog"].astype(np.float64) for x in L); d, i = cKDTree(np.c_[G.la, G.lo]).query(np.c_[g.la, g.lo]); assert d.max() < 1e-4
        for h in hs: u = r6.H8.index((h - 9) % 24); V[:, H.index(h)] = U[:, u][:, i] / nh[:, u][:, None]; print("OUT v1.1 of 2026 at", h, "h: hours", nh[:, u].tolist())
    src_ = lambda pat: rasterio.open(G1(f"rf/**/*{pat}.tif")); Q = {}  # noqa: E731
    for nm in ("fog_by_hour_nov-apr", "fog_by_hour_may-oct", "fog_without_rain_by_hour_nov-apr", "fog_without_rain_by_hour_may-oct", "fog_by_month", "fog_without_rain_by_month"):
        with src_(nm) as f: r, c = rasterio.transform.rowcol(f.transform, g.lo.to_numpy(), g.la.to_numpy()); q = f.read()[:, r, c].astype(float); q[q == f.nodata] = np.nan; Q[nm] = q * 1e-4; prof, tr = f.profile, f.transform
    C = np.stack([Q["fog_by_hour_nov-apr"], Q["fog_by_hour_may-oct"]]); print("OUT means % by hour 0-21: climatology v1.1", (100 * C.mean(2)).round(1).tolist()); print("OUT v1.1 of 2026", (100 * V.mean(2)).round(1).tolist()); print("OUT new of 2026", (100 * N[0].mean(2)).round(1).tolist())
    xy = np.c_[g.la * 111.2, g.lo * 111.32 * np.cos(np.radians(30.3))]; z = g.z.to_numpy(); D2 = ((xy[:, None] - xy[None]) ** 2).sum(2); w = np.exp(-.5 * (D2 / 2.5 ** 2 + ((z[:, None] - z[None]) / 100) ** 2)); w /= w.sum(1, keepdims=True); sh = np.einsum("pq,abhq->abhp", w, lo_(N) - lo_(V)[None]); I = si(lo_(C)[None] + sh); print("OUT shift in log-odds by half-year and hour", sh[0].mean(2).round(2).tolist())
    P = pd.read_pickle(G1("r14/**/ten.pkl")); P = P[P.cam == 60].copy(); P["ha"], P["hr"] = P.t0.dt.month.between(5, 10).astype(int), P.t0.dt.hour; a, dist, rad = cl.VIEW[60]; pa, po = cl.POS[60]; yy, xx = pa + dist * np.cos(np.radians(a)) / 111200, po + dist * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(pa))); s_ = np.flatnonzero(np.hypot((g.la - yy) * 111200, (g.lo - xx) * 111320 * np.cos(np.radians(pa))) <= rad); hs = np.sort(P.h.unique()); hs = hs[(hs >= z[s_].min() - 50) & (hs <= z[s_].max() + 50)]; R = []
    for (ha, hr), q in P.groupby(["ha", "hr"]):
        if q.t.nunique() < 10: continue
        for tag, bb in (("top", hs[-2:]), ("mid", np.array_split(hs, 3)[1])):
            u = np.exp(-.5 * ((z[s_][None] - bb[:, None]) / 50) ** 2); u /= u.sum(1, keepdims=True); f = lambda v: 100 * float((u @ v[ha, H.index(hr)][s_]).mean()); R.append(dict(half=("Nov-Apr", "May-Oct")[ha], hour=hr, part=tag, n=q.t.nunique(), photo=100 * q[q.h.isin(bb)].groupby("h").seen.mean().mean(), v11=f(C), left_out=f(I[1]), final=f(I[0])))  # noqa: B023, E731
    R = pd.DataFrame(R); print(R.round(1).to_string(index=False)); print("OUT mean difference at the photographed slope: v1.1 %.1f, Yakushima left out %.1f, final %.1f" % tuple((R[c] - R.photo).abs().mean() for c in ("v11", "left_out", "final")))
    fog = I[0]; half = lambda A, ha: A[ha].mean(0); dl = [lo_(half(fog, h)) - lo_(half(C, h)) for h in (0, 1)]; mon = np.stack([si(lo_(Q["fog_by_month"][m]) + dl[int(4 <= m <= 9)]) for m in range(12)]); ratio = lambda d, f: np.where(f > 0, np.clip(d / np.maximum(f, 1e-6), 0, 1), 0); dryh = np.stack([fog[a] * ratio(Q[n_], C[a]) for a, n_ in enumerate(("fog_without_rain_by_hour_nov-apr", "fog_without_rain_by_hour_may-oct"))]); drym = mon * ratio(Q["fog_without_rain_by_month"], Q["fog_by_month"]); b = pd.cut(z, [599, 900, 1200, 1500, 2000], labels=["600-900", "900-1200", "1200-1500", "1500-"]); w_, c_ = np.arange(4, 10), np.r_[0:4, 10:12]; T = pd.DataFrame(dict(band=b, warm_old=100 * Q["fog_by_month"][w_].mean(0), warm_new=100 * mon[w_].mean(0), cold_old=100 * Q["fog_by_month"][c_].mean(0), cold_new=100 * mon[c_].mean(0), year_old=100 * Q["fog_by_month"].mean(0), year_new=100 * mon.mean(0), dry_old=100 * Q["fog_without_rain_by_month"].mean(0), dry_new=100 * drym.mean(0))); print("OUT all hours, by elevation"); print(T.groupby("band", observed=True).mean().round(1).assign(n=T.groupby("band", observed=True).size()).to_string()); print("OUT by month old", (100 * Q["fog_by_month"].mean(1)).round(1).tolist(), "new", (100 * mon.mean(1)).round(1).tolist()); print("OUT order of the pixels kept: correlation old and new, year %.3f" % np.corrcoef(Q["fog_by_month"].mean(0), mon.mean(0))[0, 1])
    out = Path("yk"); out.mkdir(exist_ok=True); r0, r1, c0, c1 = r.min() - 2, r.max() + 3, c.min() - 2, c.max() + 3; pr = dict(driver="GTiff", width=c1 - c0, height=r1 - r0, dtype="uint16", crs="EPSG:4326", nodata=65535, compress="deflate", transform=rasterio.windows.transform(rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0), tr)); r, c = np.array(r) - r0, np.array(c) - c0
    def save(nm, A, bands):
        with rasterio.open(out / f"RealFog_Yakushima_v1.2-candidate_{nm}.tif", "w", count=len(A), **pr) as f:
            for i, (v, t) in enumerate(zip(A, bands), 1): o = np.full((r1 - r0, c1 - c0), 65535, np.uint16); o[r, c] = np.round(np.clip(v, 0, 1) * 10000).astype(np.uint16); f.write(o, i); f.set_band_description(i, t)
            f.scales = [1e-4] * len(A)
    HN = [f"{h:02d} JST" for h in H]; MN = [f"{m:02d}" for m in range(1, 13)]; save("fog_by_hour_nov-apr", fog[0], HN); save("fog_by_hour_may-oct", fog[1], HN); save("fog_without_rain_by_hour_nov-apr", dryh[0], HN); save("fog_without_rain_by_hour_may-oct", dryh[1], HN); save("fog_by_month", mon, MN); save("fog_without_rain_by_month", drym, MN); save("fog", [mon[w_].mean(0), mon[c_].mean(0), mon.mean(0)], ["May-Oct", "Nov-Apr", "Year"]); save("fog_without_rain", [drym[w_].mean(0), drym[c_].mean(0), drym.mean(0)], ["May-Oct", "Nov-Apr", "Year"]); np.savez_compressed(out / "arrays.npz", la=g.la, lo=g.lo, z=z, new=fog, old=C, month_new=mon, month_old=Q["fog_by_month"], v26=V, n26=N, shift=sh); R.to_csv(out / "check.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]; fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.9))
    for x, v, t_ in zip(ax, (Q["fog_by_month"].mean(0), mon.mean(0)), ("公開中の v1.1", "直した候補")): q = x.scatter(g.lo, g.la, c=100 * v, s=17, marker="s", cmap="viridis", vmin=0, vmax=60, linewidths=0); x.set_title(t_, loc="left", fontsize=12); x.set_aspect(1.16); x.tick_params(labelsize=8); x.set_xlim(130.37, 130.68); x.set_ylim(30.22, 30.46)
    cb = fig.colorbar(q, ax=ax, shrink=.8, pad=.02); cb.set_label("霧の中にある時間の割合（%、1年平均）", fontsize=10); fig.suptitle("屋久島の霧（標高600 m以上、1991〜2020年、視程1 km未満）", x=.06, ha="left", fontsize=13); fig.savefig(out / "yakushima_ja.png", dpi=140, bbox_inches="tight")


def top():
    """B (docs/REALFOG27_PLAN.md): humidity of the 5 km model at 1,360 and 1,800 m on Yakushima against the loggers of 2000, and fog by elevation in v1.1, v1.2 and the formula of 2026."""
    g = pd.DataFrame(dict(la=[30.2989, 30.3172, 30.336], lo=[130.5337, 130.5107, 130.504], z=[1360., 1800., 1900.])); t = [d + pd.Timedelta(hours=h) for d in pd.date_range("2025-12-10", "2026-11-30") for h in range(0, 24, 3)]; E = upper(g, t); T = pd.DatetimeIndex(list(E)); H = np.array([v[:, 0] for v in E.values()]); D = pd.DataFrame(H, index=T + pd.Timedelta("9h"), columns=["m1360", "m1800", "m1900"]); d = D.resample("1D").mean().dropna(); q = d[d.index.month >= 10]; print("OUT upper-air humidity, October-December: days", len(q), "mean 1,360 m %.0f, 1,800 m %.0f" % (q.m1360.mean(), q.m1800.mean()), "days with the daily mean below 50 %%: 1,360 m %d, 1,800 m %d (%.0f %%)" % ((q.m1360 < 50).sum(), (q.m1800 < 50).sum(), 100 * (q.m1800 < 50).mean())); m = d.groupby(d.index.month).agg(["mean", lambda v: 100 * (v < 50).mean()]); print("OUT by month: mean humidity, share of days below 50 %"); print(m.round(0).to_string()); w = (D > 95).groupby([D.index.month.isin(range(5, 11)), D.index.hour]).mean() * 100; print("OUT share above 95 % by half-year (True: May-Oct) and hour"); print(w.round(0).to_string())
    a = np.load(G1("yk/**/arrays.npz")); z = a["z"]; b = np.digitize(z, np.arange(600, 1900, 100)); R = pd.DataFrame(dict(z=600 + 100 * (b - 1), n=1, old_warm=100 * a["old"][1].mean(0), new_warm=100 * a["new"][1].mean(0), old_cold=100 * a["old"][0].mean(0), new_cold=100 * a["new"][0].mean(0), f26_warm=100 * a["n26"][1, 1].mean(0), f26_cold=100 * a["n26"][1, 0].mean(0))); print("OUT Yakushima by elevation (%): v1.1, corrected climatology, formula of 2026"); print(R.groupby("z").agg({**{k: "mean" for k in R if k not in ("z", "n")}, "n": "sum"}).round(1).to_string()); print("OUT highest pixel", z.max())


def autumn(part, n):
    """B, added: RealFog v1.1 on Yakushima every 3 h in October-December 2000, the months of the published humidity loggers, with the humidity of ERA5 at 1,360 and 1,800 m."""
    import realfog6 as r6, realfog_fit2 as r2, shutil
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[(G.la > YB[0]) & (G.la < YB[1]) & (G.lo > YB[2]) & (G.lo < YB[3]) & (G.z >= 600)].reset_index(drop=True); shutil.rmtree("land"); Path("land").mkdir(); G.to_pickle("land/jp.pkl"); era, L = r2.era, []
    T = [t for t in pd.date_range("2000-09-30 15:00", "2000-12-31 14:00", freq="3h")]; r6.mapslots = lambda per=1: T; z = G.z.to_numpy(float); a, b = int(abs(z - 1360).argmin()), int(z.argmax()); print("OUT pixels", len(G), "logger heights at pixels", z[a], z[b])
    def log(Y, zz):
        c = zz.copy(); c[a], c[b] = 1360., 1800.; f = era(Y, zz); h = era(Y, c); L.append((h["rh"][a], h["rh"][b])); return f
    r2.era = log; r6.natmap(part, n, "c"); q = T[int(part)::int(n)]; print("OUT logged", len(L), "of", len(q)); np.savez(f"nm/rh_{int(part):02d}.npz", rh=np.array(L, float), t=np.array([v.value for v in q]) if len(q) == len(L) else np.array([]))


def autumn_table():
    import requests
    from bs4 import BeautifulSoup
    r = requests.get("https://www.data.jma.go.jp/stats/etrn/view/monthly_s1.php", params=dict(prec_no=88, block_no=47836, year=2000, month="", day="", view=""), timeout=60); r.encoding = r.apparent_encoding; print("OUT JMA", r.status_code, len(r.text)); tb = BeautifulSoup(r.text, "html.parser").find("table", id="tablefix1"); rows = [[c.get_text(" ", strip=True) for c in x.find_all(["th", "td"])] for x in tb.find_all("tr")]
    for x in rows[:4]: print("OUT head", x)
    for x in rows[-3:]: print("OUT row", x[:16])
    R = [np.load(f) for f in sorted(glob.glob("nmz/**/rh_*.npz", recursive=True))]; H = pd.DataFrame(np.concatenate([x["rh"] for x in R]), columns=["m1360", "m1800"], index=pd.to_datetime(np.concatenate([x["t"] for x in R])) + pd.Timedelta("9h")).sort_index(); d = H.resample("1D").mean(); print("OUT ERA5 hours", len(H), "monthly means"); print(H.groupby(H.index.month).mean().round(0).to_string()); print("OUT days with the daily mean below 50 %:", (d < 50).sum().to_dict(), "of", len(d)); m = {k: H[k][H[k] < 95].groupby(H.index[H[k] < 95].month).mean().round(1).to_dict() for k in H}; print("OUT mean outside cloud (<95 %)", m, "share of hours >= 95 %", (H >= 95).groupby(H.index.month).mean().round(3).to_dict())
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[(G.la > YB[0]) & (G.la < YB[1]) & (G.lo > YB[2]) & (G.lo < YB[3]) & (G.z >= 600)].reset_index(drop=True); L = [np.load(f) for f in sorted(glob.glob("nmz/**/nm_*.npz", recursive=True))]; nm, nh = sum(x["nm"] for x in L), sum(x["nh"] for x in L); S = sum(x["S_fog"].astype(float) for x in L)[9:] / nm[9:, None]; U = sum(x["U_fog"].astype(float) for x in L)
    import realfog6 as r6
    from scipy.spatial import cKDTree
    A = np.load(G1("yk/**/arrays.npz")); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); si = lambda v: 1 / (1 + np.exp(-v)); e, i = cKDTree(np.c_[A["la"], A["lo"]]).query(np.c_[G.la, G.lo]); print("OUT pixels", len(G), "matched", int((e < 1e-4).sum()), "months", nm.tolist()); W = np.zeros((2, len(G)))  # noqa: E731
    for ha in (0, 1):
        for k, h in enumerate((0, 3, 6, 9, 12, 15, 18, 21)):
            u = r6.H8.index((h - 9) % 24)
            if nh[ha, u]: W[ha] += nh[ha, u] * si(lg(U[ha, u] / nh[ha, u]) + (lg(A["new"][ha, k]) - lg(A["old"][ha, k]))[i])
    W = W.sum(0) / nh.sum(); b = 600 + 100 * np.floor((G.z - 600) / 100); T = pd.DataFrame(dict(z=b, oct=100 * S[0], nov=100 * S[1], dec=100 * S[2], v11=100 * (S * nm[9:, None]).sum(0) / nm[9:].sum(), v12=100 * W))[e < 1e-4]; print("OUT fog share in October-December 2000 by elevation"); print(T.groupby("z").mean().round(1).assign(n=T.groupby("z").size()).to_string())


def agree():
    """C: v1.1 and the formula of the nineteenth stage in the same hours of 2026, by group of mountains in Kyushu."""
    a = np.load(G1("k21o/**/improved.npz")); la, lo, z = a["la"], a["lo"], a["z"]; V, N = a["v26"], a["n26"][0]; lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
    B = {"屋久島": (30.1, 30.5, 130.3, 130.72), "霧島": (31.8, 32.02, 130.72, 131.0), "阿蘇": (32.7, 33.0, 130.9, 131.22), "九重": (33.0, 33.18, 131.12, 131.4), "雲仙": (32.68, 32.85, 130.2, 130.4), "九州山地 北（国見岳・市房山）": (32.25, 32.68, 130.75, 131.25), "九州山地 南（尾鈴・石堂山）": (32.0, 32.4, 131.1, 131.55), "祖母・傾・大崩": (32.6, 32.95, 131.28, 131.7), "大隅（高隈・肝属）": (31.1, 31.62, 130.7, 131.15), "鰐塚": (31.6, 31.95, 131.1, 131.45), "脊振": (33.3, 33.55, 130.15, 130.55), "多良": (32.9, 33.1, 130.0, 130.2), "英彦山・釈迦岳": (33.15, 33.6, 130.75, 131.05), "由布・鶴見": (33.2, 33.4, 131.32, 131.55), "紫尾・出水": (31.9, 32.2, 130.2, 130.5)}; R = []
    for n, (p, q, r, s) in B.items():
        for t, (z0, z1) in (("600-1,000 m", (600, 1000)), ("1,000 m-", (1000, 2000))):
            k = (la > p) & (la < q) & (lo > r) & (lo < s) & (z >= z0) & (z < z1)
            if k.sum() < 10: continue
            x, y = V[1][:, k].mean(), N[1][:, k].mean(); u, v = V[0][:, k].mean(), N[0][:, k].mean(); R.append(dict(place=n, band=t, n=int(k.sum()), warm_v11=100 * x, warm_new=100 * y, warm_diff=100 * (x - y), cold_v11=100 * u, cold_new=100 * v, cold_diff=100 * (u - v), logodds=(lg(x) - lg(y) + lg(u) - lg(v)) / 2))
    print("OUT v1.1 and the new formula, same hours of 2026 (9, 12, 15 h)"); print(pd.DataFrame(R).round(2).to_string(index=False))


def picture():
    """The candidate of 2026 against the published climatology of RealFog Japan v1.1 at the same hours, and the picture."""
    import rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]; k = np.load(G1("k20/**/kyushu2026.npz")); Q, mo, hr, la, lo, z = (k[v] for v in ("q", "month", "hour", "la", "lo", "z")); V = {}
    for tag, m, f in (("5〜10月", (mo >= 5) & (mo <= 10), "may-oct"), ("11〜4月", (mo < 5) | (mo > 10), "nov-apr")):
        with rasterio.open(G1(f"rf/**/*_fog_by_hour_{f}.tif")) as src: b = [i + 1 for i, d in enumerate(src.descriptions) if d and any(h in d for h in ("09", "12", "15"))] or [4, 5, 6]; print("OUT bands", src.descriptions, "used", b, "scale", src.scales[:1]); r, c = rasterio.transform.rowcol(src.transform, lo, la); a = src.read(b)[:, r, c].astype(float); a[a == src.nodata] = np.nan; v1 = a.mean(0) * (src.scales[0] if src.scales[0] != 1 else 1e-4 if np.nanmax(a) > 1.5 else 1)
        n = Q[m].sum(0); fog, low, ins = n[1] / n[0], n[2] / n[0], n[3] / np.maximum(n[2], 1e-6); V[tag] = (low, fog, ins, v1); T = []
        for nm, (a0, a1, o0, o1) in REG.items():
            for z0, z1 in ((600, 900), (900, 1200), (1200, 1500), (1500, 2000)):
                w = (la > a0) & (la < a1) & (lo > o0) & (lo < o1) & (z >= z0) & (z < z1) & np.isfinite(v1)
                if w.sum() >= 8: T.append(dict(place=nm, band=f"{z0}-{z1}", n=w.sum(), low=100 * low[w].mean(), inside=100 * n[3][w].sum() / n[2][w].sum(), new2026=100 * fog[w].mean(), v11=100 * v1[w].mean()))
        print("OUT", tag); print(pd.DataFrame(T).round(0).to_string(index=False)); w = np.isfinite(v1); print("OUT all pixels: new %.1f v1.1 %.1f, correlation %.3f" % (100 * fog[w].mean(), 100 * v1[w].mean(), np.corrcoef(fog[w], v1[w])[0, 1]))
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 6.2)); low, fog, ins, _ = V["5〜10月"]
    for b, v, t_, cm, mx in zip(ax, (low, ins, fog), ("① 低い雲が見えた時刻", "② ①のうち、斜面が雲の中", "③ 斜面が雲の中（全部の時刻）"), ("Blues", "viridis", "viridis"), (80, 60, 50)): q = b.scatter(lo, la, c=100 * v, s=1.6, marker="s", cmap=cm, vmin=0, vmax=mx, linewidths=0); b.set_title(t_, fontsize=11, loc="left"); b.set_xlim(129.9, 131.9); b.set_ylim(30.05, 33.75); b.set_aspect(1.17); b.tick_params(labelsize=8); cb = fig.colorbar(q, ax=b, shrink=.55, pad=.03); cb.set_label("%", fontsize=9); cb.ax.tick_params(labelsize=8)
    ax[0].text(130.75, 30.3, "屋久島", fontsize=9); fig.suptitle("九州の標高600 m以上、2026年5〜10月の9・12・15時（候補。公開前）", fontsize=12, x=.02, ha="left"); fig.text(.02, .015, "ひまわり9号（NOAA Open Data）、気象庁MSM（Open-Meteo、CC BY 4.0）から計算。写真の斜面3つで量のずれ平均2.3ポイント。", fontsize=8); fig.tight_layout(rect=(0, .03, 1, .97)); fig.savefig("k20/kyushu2026_ja.png", dpi=130)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
