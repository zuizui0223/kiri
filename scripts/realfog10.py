"""Real fog, tenth stage: the cloud the satellite saw at the hour of the photographs (docs/REALFOG10_PLAN.md). photosat YEAR | look"""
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


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
