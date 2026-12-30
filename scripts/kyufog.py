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
    k9 = {v: i for i, v in enumerate(t)}; D = pd.date_range("2025-12-10", "2026-11-30"); need = [d + pd.Timedelta(hours=h - 9) for d in D for h in (9, 12, 15)]; E = upper(g, need); print("OUT hours of the model", len(E), "of", len(need)); acc = {}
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
            X_ = np.hstack([E[u], S_]); ok = np.isfinite(X_).all(1); f = np.full(len(p), np.nan); f[ok] = M.predict_proba(X_[ok])[:, 1]; w = np.isfinite(f); ice = S_[:, 2]; q = acc.setdefault((d.month, h), np.zeros((8, len(p)))); f0, l0, i0 = np.nan_to_num(f), np.where(w, np.nan_to_num(low), 0), np.where(w, np.nan_to_num(ice), 0); clr = np.where(w, np.clip(1 - l0 - i0, 0, 1), 0); q += np.stack([w, f0, l0, f0 * l0, i0, f0 * i0, clr, f0 * clr])
    K = sorted(acc); Q = np.stack([acc[k] for k in K]); Path("k20").mkdir(exist_ok=True); np.savez_compressed("k20/kyushu2026.npz", q=Q.astype(np.float32), month=[k[0] for k in K], hour=[k[1] for k in K], la=g.la, lo=g.lo, z=g.z, i=g.px); print("OUT months x hours", len(K), "hours per pixel", Q[:, 0].sum(0).min(), Q[:, 0].sum(0).max())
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
