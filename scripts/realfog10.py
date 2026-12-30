"""Real fog, tenth stage: the cloud the satellite saw at the hour of the photographs (docs/REALFOG10_PLAN.md). photosat YEAR | look | quick | sat YEAR | satfeat | final"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
NAME = {60: "Yakushima", 58: "Aso", 59: "Kirishima"}


def photosat(year):
    """The frozen daytime formulas of the fourth stage (without and with the satellite) at the 500 m pixels of the three photographed slopes, noon and 3 p.m., every day of the year. Same steps as realfog4.daymap."""
    import joblib, slope_japan as sj, cloudline as c, realfog4 as r4, realfog_fit2 as r2
    from scipy.ndimage import uniform_filter
    SAT, ns = r4.SAT, r4.ns; G = pd.read_pickle(G1("k2/**/pix.pkl")); Q = dict(np.load(G1("k2/**/sec.npz"))); M = joblib.load(G1("f5/**/day.joblib")); i, j, la, lo, _, _ = r4.pix(); C = np.load(G1("ck/**/clear.npz"))["c"]; no = np.zeros(len(G), int)
    for n in NAME: a, d, R = c.VIEW[n]; pa, po = c.POS[n]; y, x = pa + d * np.cos(np.radians(a)) / 111200, po + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(pa))); no[np.hypot((G.la - y) * 111200, (G.lo - x) * 111320 * np.cos(np.radians(pa))) <= R] = n
    ix = pd.Series(np.arange(len(i)), index=i * 10000 + j).reindex(G.i.to_numpy().astype(int) * 10000 + G.j.to_numpy().astype(int)); k = ix.notna().to_numpy() & (no > 0); print("OUT pixels", {NAME[n]: int((k & (no == n)).sum()) for n in NAME}); G = G[k].reset_index(drop=True); Q = {v: q[k] for v, q in Q.items()}; no = no[k]; ix = ix[k].to_numpy().astype(int); r0, c0 = i.min() - 8, j.min() - 8; shp = (i.max() - r0 + 9, j.max() - c0 + 9); ri, ci = i - r0, j - c0; gi, gj = ri[ix], ci[ix]; z = G.z.to_numpy()
    x = np.load(G1(f"kb/**/kb_{year}.npz")); t = ns(x["t"]); sel = np.flatnonzero(np.isin(t.hour, (3, 6))); A, sat = x["a"], x["s"]; R, CC = sj.nav(G.la.to_numpy(), G.lo.to_numpy(), z); ht, H = r4.tops(year, R, CC); hx = pd.Series(np.arange(len(ht)), index=ht); hx = hx[~hx.index.duplicated()]; E = [dict(np.load(f)) for f in sorted(glob.glob("ed/**/box_*.npz", recursive=True))]; et = {np.datetime64(v, "ns"): (a, b) for a, e in enumerate(E) for b, v in enumerate(e["t"])}; la1, lo1 = E[0]["la"], E[0]["lo"]; y, xx = (la1[0] - G.la.to_numpy()) / .25, (G.lo.to_numpy() - lo1[0]) / .25; y0, x0 = np.floor(y).astype(int), np.floor(xx).astype(int); fy, fx = y - y0, xx - x0; K = [(y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx), (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)]; O = []
    box = lambda v, w: uniform_filter(v, w, mode="constant")  # noqa: E731
    land = np.zeros(shp, np.float32); land[ri, ci] = 1; L3 = box(land, 3)[gi, gj]
    for q in sel:
        key = np.datetime64(t[q], "ns")
        if key not in et: continue
        a = A[q].astype(np.float32); s = 0 if sat[q] == 8 else 1; h = 0 if t[q].hour == 3 else 1; jst = t[q] + pd.Timedelta("9h"); cl = C[s, h, jst.month - 1].astype(np.float32); ok = (a < 251) & (cl < 255); g, w, snow, miss = (np.zeros(shp, np.float32) for _ in range(4)); g[ri[ok], ci[ok]] = (a - cl)[ok] * .005; w[ri[ok], ci[ok]] = 1; snow[ri, ci] = a == 253; miss[ri, ci] = a == 255; ice = box(snow, 3)[gi, gj] / L3 >= .5; bad = box(miss, 3)[gi, gj] / L3 >= .5
        mean = lambda v: box(g, v)[gi, gj] / np.maximum(box(w, v)[gi, gj], 1e-6)  # noqa: E731, B023
        m7 = mean(7); f = {"e3": mean(3), "e15": mean(15), "sd": np.sqrt(np.maximum(box(g * g, 7)[gi, gj] / np.maximum(box(w, 7)[gi, gj], 1e-6) - m7 ** 2, 0))}; e = E[et[key][0]]; b = et[key][1]; era = {}
        for aa, bb, ww in K:
            for v, u in r2.era({v: (e[v][b][:, aa, bb].T if e[v][b].ndim == 3 else e[v][b][aa, bb]) for v in e if v.startswith("e_")}, z).items(): era[v] = era.get(v, 0) + ww * u
        D = pd.DataFrame(era); D[["elev", "above", "pos"]] = G[["elev", "above", "pos"]].to_numpy(); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), Q["sec"], Q["gx"], Q["gy"], z); hq = hx.get(t[q]); top = H[int(hq)] if hq is not None else np.full(len(G), np.nan)
        for v in ("e3", "e15", "sd"): D[v] = np.where(ice, 0, np.nan_to_num(f[v]))
        D["ice"] = ice.astype(float); D["notop"] = np.isnan(top).astype(float); D["top"] = np.clip(np.nan_to_num((top - z) / 1000, nan=-1.5), -1.5, 8); good = ~bad & D.notna().all(axis=1).to_numpy()
        if not good.any(): continue
        X = D[good]; O.append(pd.DataFrame(dict(no=no[good], z=z[good], t0=jst, ET=r4.ensS(M["ET"], X, []), ETS=r4.ensS(M["ETS"], X, SAT), **{v: X[v].to_numpy(np.float32) for v in SAT})))
    O = pd.concat(O, ignore_index=True); Path("ps10").mkdir(exist_ok=True); O.to_pickle(f"ps10/ps_{year}.pkl"); print("OUT", year, "hours", O.t0.nunique(), "rows", len(O), O.groupby("no")[["ET", "ETS", "e3", "ice"]].mean().round(3).to_dict("index"))


def look():
    """Step 1 of the plan: level and hour by hour at noon and 3 p.m., the same photographs for every formula."""
    import cloudline as c, realfog9 as r9
    from sklearn.metrics import roc_auc_score as auc
    M = r9.table(); M = M[M.cam.isin(NAME) & M.t0.dt.hour.isin([12, 15])].copy(); P = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("ps10/**/ps_*.pkl", recursive=True))]); V = ["ET", "ETS", *["e3", "e15", "sd", "ice", "top", "notop"]]; o = []
    for (n, h), g in M.groupby(["cam", "h"]):
        q = P[P.no == n]; w = np.exp(-.5 * ((q.z - h) / 50) ** 2); a = q[V].mul(w, axis=0).assign(w=w).groupby(q.t0).sum(); a = a[a.w > .5 * a.w.max()]; o.append(g.merge(a[V].div(a.w, axis=0), left_on="t0", right_index=True))
    M = pd.concat(o); print("OUT photographs with a satellite image", M.groupby("cam").t.nunique().to_dict(), str(M.t0.min())[:10], str(M.t0.max())[:10]); R = {}
    for k in ("v11", "p0", "ET", "ETS"):
        T = {}
        for n, g in M.groupby("cam"): s = c.shape(g.assign(hid=g.seen, fog=g[k])); q = g[g.t0.dt.month.between(5, 10)].groupby(g.t0.dt.hour)[["seen", k]].mean() * 100; T[NAME[n]] = dict(top=s["hid_top"], topM=s["fog_top"], mid=s["hid_mid"], midM=s["fog_mid"], noon=q.seen[12], noonM=q[k][12], pm3=q.seen[15], pm3M=q[k][15], ratio=s["fog_slope"] / s["hid_slope"], auc=auc(g.hid, g[k]))
        T = pd.DataFrame(T).T; e = ((T.topM - T.top) + (T.midM - T.mid)) / 2; R[k] = dict(auc=T.auc.mean(), extra=e["Yakushima"] - e[["Aso", "Kirishima"]].mean()); print("OUT", k, "mean AUC %.3f, Yakushima beyond the others %.1f points" % (R[k]["auc"], R[k]["extra"]), "level error %.1f" % np.mean(np.r_[abs(T.topM - T.top), abs(T.midM - T.mid)])); print(T.round(2).to_string())
    print("OUT STEP 1:", "AUC gain %.3f" % (R["ETS"]["auc"] - R["ET"]["auc"]), bool(R["ETS"]["auc"] - R["ET"]["auc"] >= .02), "| Yakushima's extra %.1f -> %.1f" % (R["ET"]["extra"], R["ETS"]["extra"]), bool(abs(R["ETS"]["extra"]) <= .5 * abs(R["ET"]["extra"])))
    M["b"] = pd.cut(M.e3, [-1, .05, .15, .3, .45, .6, 2]); print("OUT hidden share by brightness"); print((100 * M[M.ice < .5].groupby(["cam", "b"], observed=True)[["seen", "hid", "ET", "ETS", "v11"]].mean()).round(0).assign(n=M[M.ice < .5].groupby(["cam", "b"], observed=True).size()).to_string()); print("OUT ice cloud above", (100 * M[M.ice >= .5].groupby("cam")[["seen", "ET", "ETS", "v11"]].mean()).round(0).assign(share=100 * (M.ice >= .5).groupby(M.cam).mean()).round(0).to_dict("index")); Path("r10").mkdir(exist_ok=True); M.to_pickle("r10/look.pkl")



BASE, SATF = ["L0", "z"], ["L0", "z", "e3", "e3b", "e15", "sd", "ice", "top", "notop"]


def feats(M): q = M.p0.clip(1e-5, 1 - 1e-5); M["L0"], M["z"], M["e3b"] = np.log(q / (1 - q)), M.h / 1000, np.minimum(M.e3, .2); return M


def fit(M, X):
    """The learner D of the ninth stage: mean of a logistic regression and small boosting; hidden photographs count as fog with r(d); equal weight for every mountain."""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    w = (1 / M.groupby("cam").h.transform("size")).to_numpy(); w = w / w.mean(); r = M.seen.to_numpy(float); A = pd.concat([M, M]); y = np.r_[np.ones(len(M)), np.zeros(len(M))]; w = np.r_[w * r, w * (1 - r)]; k = w > 0; A, y, w = A[k], y[k], w[k]; a = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(A[X], y, logisticregression__sample_weight=w); b = H(max_depth=3, max_iter=200, learning_rate=.05, min_samples_leaf=500, random_state=1).fit(A[X], y, w); f = lambda D: (a.predict_proba(D[X])[:, 1] + b.predict_proba(D[X])[:, 1]) / 2; f.coef = dict(zip(X, a[-1].coef_[0].round(2).tolist())); f.models = (a, b); return f  # noqa: E731


def table(M, k):
    import cloudline as c
    from sklearn.metrics import roc_auc_score as auc
    T = {}
    for n, g in M.groupby("cam"):
        s = c.shape(g.assign(hid=g.seen, fog=g[k])); q = g[g.t0.dt.month.between(5, 10)].groupby(g.t0.dt.hour)[["seen", k]].mean() * 100; T[NM.get(n, n)] = dict(top=s["hid_top"], topM=s["fog_top"], mid=s["hid_mid"], midM=s["fog_mid"], **{f"h{h}{x}": q[v][h] for h in q.index for x, v in (("", "seen"), ("M", k))}, ratio=s["fog_slope"] / s["hid_slope"], auc=auc(g.hid, g[k]))
    return pd.DataFrame(T).T


NM = {60: "Yakushima", 58: "Aso", 59: "Kirishima", 101: "Kuju", 68: "Daisen", 93: "Hotaka", 80: "Bandai", 74: "Rausu"}


def quick():
    """Step 2a: leave one of the three mountains out, noon and 3 p.m., with and without the satellite."""
    M = feats(pd.read_pickle(G1("r10/**/look.pkl")))
    for k, X in (("base", BASE), ("sat", SATF)):
        M[k] = 0.
        for n in M.cam.unique(): M.loc[M.cam == n, k] = fit(M[M.cam != n], X)(M[M.cam == n])
        T = table(M, k); e = np.r_[abs(T.topM - T.top), abs(T.midM - T.mid)]; print("OUT", k, "level error %.1f Yakushima %.1f %.1f AUC %.3f" % (e.mean(), (T.topM - T.top)["Yakushima"], (T.midM - T.mid)["Yakushima"], T.auc.mean())); print(T.round(2).to_string())
    print("OUT weights, all three", fit(M, SATF).coef)



# ---------------------------------------------------------------- step 2b
CAMS = (60, 58, 59, 68, 93, 80, 74); HOD = ((23, 0), (1, 30), (3, 0), (6, 0))


def windows():
    """Stored national land pixels around the seven slopes: index, camera, row and column in a local window, and the slope pixels themselves."""
    import cloudline as c, slope_japan as sj
    q = np.load(G1("p/**/px.npz")); la, lo_ = sj.latc(q["i"]), sj.lonc(q["j"]); L = []
    for n in CAMS:
        a, d, R = c.VIEW[n]; pa, po = c.POS[n]; y, x = pa + d * np.cos(np.radians(a)) / 111200, po + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(pa))); m = np.flatnonzero((abs(la - y) < .14) & (abs(lo_ - x) < .14)); i, j = q["i"][m].astype(int), q["j"][m].astype(int); L.append(pd.DataFrame(dict(px=m, no=n, r=i - i.min() + 8, c=j - j.min() + 8, z=q["z"][m].astype(float), la=la[m], lo=lo_[m], slope=np.hypot((la[m] - y) * 111200, (lo_[m] - x) * 111320 * np.cos(np.radians(pa))) <= R)))
    return pd.concat(L, ignore_index=True), len(q["z"])


def sat(year):
    """Stored brightness codes and cloud tops at these pixels, every image of the year."""
    import shutil, subprocess, slope_v1 as sv, slope_v12_full as v12, slope_v13 as v13
    from realfog4 import ns
    W, P = windows(); C = np.array_split(np.arange(P), sv.NCH); g = v12.geo(); r0, _, c0, _ = v13.window(g); r, k = np.round(g["R"][W.px]).astype(int) - r0, np.round(g["C"][W.px]).astype(int) - c0; A, T, S, HT, HH = [], [], [], [], []
    for m in range(1, 13):
        shutil.rmtree("dl", ignore_errors=True); q = subprocess.run(["gh", "run", "download", "51806351919", "-n", f"pp0-{year}-{m:02d}", "-D", "dl"], capture_output=True, text=True); mo = f"{year}-{m:02d}"
        if q.returncode: print("OUT none", mo, q.stderr[:80].replace("\n", " ")); continue
        x = np.load(next(Path("dl").rglob(f"m_{mo}.npz"))); o = np.full((len(x["t"]), len(W)), 255, np.uint8)
        for c, ix in enumerate(C):
            w = np.flatnonzero((W.px >= ix[0]) & (W.px <= ix[-1]))
            if len(w): o[:, w] = np.load(next(Path("dl").rglob(f"c{c}_{mo}.npz")))["a"][:, W.px.to_numpy()[w] - ix[0]]
        A.append(o); T.append(ns(x["t"])); S.append(x["s"])
    for f in sorted(glob.glob(f"hh/**/hh_{year}-*.npz", recursive=True)):
        x = np.load(f); w = np.flatnonzero(x["ok"]); h = x["h"][w]; o = np.stack([h[:, r + a, k + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]).astype(np.float32); o[o == 0] = np.nan; HH.append((np.nanmedian(o, 0) * 50).astype(np.float32)); HT.append(ns(x["t"])[w])
    t, ht = T[0].append(T[1:]), HT[0].append(HT[1:]); Path("s10").mkdir(exist_ok=True); np.savez_compressed(f"s10/s_{year}.npz", a=np.concatenate(A), t=t.to_numpy(), s=np.concatenate(S), ht=ht.to_numpy(), h=np.concatenate(HH)); W.to_pickle("s10/win.pkl"); print("OUT", year, "images", len(t), "with cloud top", len(ht), "pixels", W.groupby("no").agg(n=("px", "size"), slope=("slope", "sum")).to_dict("index"), "missing %.3f" % (np.concatenate(A) == 255).mean())


def satfeat():
    """Clear-sky codes and the six satellite materials at the slope pixels, all images (same steps as realfog4.clear and realfog4.daymap)."""
    from scipy.ndimage import uniform_filter
    F = sorted(glob.glob("s10/**/s_*.npz", recursive=True)); X = [np.load(f) for f in F]; W = pd.read_pickle(G1("s10/**/win.pkl")); A = np.concatenate([x["a"] for x in X]); t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])); s = np.concatenate([x["s"] for x in X]); ht = pd.DatetimeIndex(np.concatenate([x["ht"] for x in X])); H = np.concatenate([x["h"] for x in X]); hx = pd.Series(np.arange(len(ht)), index=ht); hx = hx[~hx.index.duplicated()]; hod = t.hour * 60 + t.minute; mon = (t + pd.Timedelta("9h")).month; C = np.full(A.shape, 255, np.uint8)
    for sv_ in (8, 9):
        for h, mi in HOD:
            for m in range(1, 13):
                w = np.flatnonzero((s == sv_) & (hod == h * 60 + mi) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1])); u = np.flatnonzero((s == sv_) & (hod == h * 60 + mi) & (mon == m))
                if len(w) < 25 or not len(u): continue
                q = A[w].copy(); q[q >= 251] = 255; n = (q < 255).sum(0); q = np.sort(q, 0); C[u] = np.where(n >= 25, q[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), np.arange(A.shape[1])], 255)[None]
    O = []; box = lambda v, k: uniform_filter(v, (0, k, k), mode="constant") if k else v  # noqa: E731
    for no, g in W.groupby("no"):
        ix, r, c = g.index.to_numpy(), g.r.to_numpy(), g.c.to_numpy(); shp = (len(t), r.max() + 9, c.max() + 9); a, cl = A[:, ix].astype(np.float32), C[:, ix].astype(np.float32); ok = (a < 251) & (cl < 255); G, V, SN, MI = (np.zeros(shp, np.float32) for _ in range(4)); land = np.zeros((1, *shp[1:]), np.float32); land[0, r, c] = 1; G[:, r, c] = np.where(ok, (a - cl) * .005, 0); V[:, r, c] = ok; SN[:, r, c] = a == 253; MI[:, r, c] = a == 255; p = g.slope.to_numpy(); y, x = r[p], c[p]; bx = lambda v, k: uniform_filter(v, (1, k, k), mode="constant")[:, y, x]  # noqa: E731, B023
        L3 = bx(land, 3); ice, bad = bx(SN, 3) / L3 >= .5, bx(MI, 3) / L3 >= .5; mean = lambda k: bx(G, k) / np.maximum(bx(V, k), 1e-6); m7 = mean(7); f = dict(e3=mean(3), e15=mean(15), sd=np.sqrt(np.maximum(bx(G * G, 7) / np.maximum(bx(V, 7), 1e-6) - m7 ** 2, 0))); z = g.z.to_numpy()[p]; k = hx.reindex(t).to_numpy(); top = np.full(ice.shape, np.nan, np.float32); q = np.isfinite(k); top[q] = H[k[q].astype(int)][:, ix[p]]; D = {v: np.where(ice, 0, np.nan_to_num(u)) for v, u in f.items()}; D["ice"], D["notop"], D["top"] = ice.astype(float), np.isnan(top).astype(float), np.clip(np.nan_to_num((top - z) / 1000, nan=-1.5), -1.5, 8); n = p.sum(); d = pd.DataFrame({v: np.asarray(u, np.float32).ravel() for v, u in D.items()}); d["t0"], d["z"], d["no"] = np.repeat((t + pd.Timedelta("9h")).to_numpy(), n), np.tile(z, len(t)), no; d["px"] = np.tile(ix[p], len(t)); O.append(d[~bad.ravel()])
    D = pd.concat(O, ignore_index=True); V = ["e3", "e15", "sd", "ice", "top", "notop"]; m = D.t0.dt.hour * 60 + D.t0.dt.minute; a, b = (D[m == v].assign(day=lambda q: q.t0.dt.normalize()).set_index(["no", "px", "day"]) for v in (480, 630)); q = a[V].join(b[V], how="outer", rsuffix="_b"); nine = pd.DataFrame({v: np.where(q[v].isna(), q[v + "_b"], np.where(q[v + "_b"].isna(), q[v], .6 * q[v] + .4 * q[v + "_b"])) for v in V}, index=q.index).reset_index(); nine["z"] = nine.px.map(D.drop_duplicates("px").set_index("px").z); nine["t0"] = nine.day + pd.Timedelta("9h"); D = pd.concat([D[m.isin([720, 900])], nine.drop(columns="day")], ignore_index=True); Path("sf").mkdir(exist_ok=True); D.to_pickle("sf/sat.pkl"); print("OUT rows", len(D)); print((D.groupby(["no", D.t0.dt.hour])[V].mean()).round(3).to_string())


def eye():
    """The photographs read by eye at Hotaka, Bandai and Rausu (docs/REALFOG8_PLAN.md) by elevation band, with v1.1 and p0."""
    import cloudline as c
    from realfog6 import ramp, lo, si
    H = {80: 540, 93: 540, 74: 720}; X = [dict(np.load(f)) for f in sorted(glob.glob("cm/**/m_*.npz", recursive=True))]; t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])) + pd.Timedelta("9h"); fog = np.concatenate([x["fog"] for x in X]); no, z = X[0]["no"], X[0]["z"]; R = [c.ratio("47821099999", range(2005, 2015)), c.ratio("47818099999", range(2013, 2023)), c.ratio("47690099999", range(2013, 2023))]; Y = c.truth(); O = []
    for k, hh in H.items():
        L, _ = c.patches(k, 960, hh); d = c.elevation(k, 960, hh)[1]; dist = {u: float(np.median(d[L == u])) / 1000 for u in np.unique(L[L > 0])}; q = np.flatnonzero(no == k); y = Y[Y.cam == k]; o = []
        for sec, g in y.groupby("sec"):
            for h in sorted({(u % 100) * 50 + 25 for u in dist if u // 100 == sec}): o.append(g.assign(h=h, d=dist[sec * 100 + (h - 25) // 50], hid=np.where(g.base == 0, 1., np.where(g.base == 9999, 0., (h > g.base).astype(float)))))
        E = pd.concat(o); E["t0"] = E.t.dt.floor("h"); a = []
        for h in np.sort(E.h.unique()): w = np.exp(-.5 * ((z[q] - h) / 50) ** 2); w /= w.sum(); P = fog[:, q]; a.append(pd.DataFrame(dict(h=h, t0=t, v11=P @ w, p0=si(lo(P) - ramp(z[q], "c")[None]) @ w)))
        E = E.merge(pd.concat(a), on=["h", "t0"]); E["seen"] = E.hid * np.mean([f(E.d.to_numpy(float), np.ones(len(E), bool)) for f in R], 0); O.append(E.assign(cam=k))
    return pd.concat(O, ignore_index=True)


def attach(M, P):
    """Satellite materials by elevation band (same weights as the model values)."""
    V = ["e3", "e15", "sd", "ice", "top", "notop"]; o = []
    for (n, h), g in M.groupby(["cam", "h"]):
        q = P[P.no == n]; w = np.exp(-.5 * ((q.z - h) / 50) ** 2); a = q[V].mul(w, axis=0).assign(w=w).groupby(q.t0).sum(); a = a[a.w > .5 * a.w.max()]; o.append(g.merge(a[V].div(a.w, axis=0), left_on="t0", right_index=True))
    return feats(pd.concat(o, ignore_index=True))


def final():
    """Step 2b: H1-H4 with one mountain left out, then the three mountains read by eye, once."""
    import joblib, realfog9 as r9
    from sklearn.metrics import roc_auc_score as auc
    P = pd.read_pickle(G1("sf/**/sat.pkl")); M = r9.table(); M = attach(M[M.cam.isin([60, 58, 59, 68]) & M.t0.dt.hour.isin([9, 12, 15])], P); print("OUT photographs with a satellite image", M.groupby(["cam", M.t0.dt.hour]).t.nunique().unstack().to_dict("index")); R = {}
    for k, X in (("v11", None), ("base", BASE), ("sat", SATF)):
        if X:
            M[k] = 0.
            for n in M.cam.unique(): M.loc[M.cam == n, k] = fit(M[M.cam != n], X)(M[M.cam == n])
        T = table(M, k); e = np.r_[abs(T.topM - T.top), abs(T.midM - T.mid)]; dp = (T.h15M - T.h9M) - (T.h15 - T.h9); R[k] = dict(level=e.mean(), yaku=max(abs(T.topM - T.top)["Yakushima"], abs(T.midM - T.mid)["Yakushima"]), pm=abs(dp).mean(), n=int(T.ratio.between(.67, 1.5).sum()), daisen=T.ratio["Daisen"], auc=T.auc.mean()); print("OUT", k, {a: round(float(b), 3) for a, b in R[k].items()}, "afternoon change minus seen", dp.round(1).to_dict()); print(T.round(2).to_string())
    q = R["sat"]; g = dict(H1=q["level"] <= 5 and q["yaku"] <= 10, H2=q["pm"] <= 3.5, H3=q["n"] >= 3 and abs(np.log(q["daisen"])) < abs(np.log(.56)), H4=q["auc"] >= R["v11"]["auc"]); print("OUT GATES", {a: bool(b) for a, b in g.items()})
    f, b = fit(M, SATF), fit(M, BASE); print("OUT weights, four mountains", f.coef); E = eye(); E = attach(E[E.t0.dt.hour.isin([9, 12, 15])], P); E["sat"], E["base"] = f(E), b(E); o = []
    for n, x in E.groupby("cam"): top = np.array_split(np.sort(x.h.unique()), 3)[2]; u = x[x.h.isin(top)]; o.append(dict(m=NM[n], photos=x.t.nunique(), seen=100 * u.seen.mean(), hidden=100 * u.hid.mean(), **{k: 100 * u[k].mean() for k in ("v11", "base", "sat")}, **{"auc_" + k: auc(x.hid, x[k]) for k in ("v11", "base", "sat")}))
    o = pd.DataFrame(o).set_index("m"); print("OUT eye readings, upper third"); print(o.round(3).to_string()); print("OUT INDEPENDENT: AUC v1.1 %.3f satellite %.3f" % (o.auc_v11.mean(), o.auc_sat.mean()), bool(o.auc_sat.mean() >= o.auc_v11.mean()), "| level difference v1.1 %.1f satellite %.1f" % (abs(o.v11 - o.seen).mean(), abs(o.sat - o.seen).mean()), bool(abs(o.sat - o.seen).mean() < abs(o.v11 - o.seen).mean())); Path("r10b").mkdir(exist_ok=True); M.to_pickle("r10b/four.pkl"); E.to_pickle("r10b/eye.pkl"); joblib.dump(dict(models=f.models, X=SATF), "r10b/satphoto.joblib")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
