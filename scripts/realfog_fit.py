"""Real fog from Himawari and ERA5: leave-one-mountain-out over the stations of East Asia, and the moisture test W (docs/REALFOG_PLAN.md). fit"""
import sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
LV = np.array((500, 550, 600, 650, 700, 750, 800, 850, 875, 900, 925, 950, 975, 1000), float)
SAT = ["e3", "e15", "sd", "r16", "dT", "b1315", "b0713", "top", "notop", "ice", "liq", "mu"]; ERA = ["rh", "rh_lo", "rh_hi", "cc", "lw", "lclz", "lcc", "mcc", "hcc", "cbz", "rain", "ws"]; TER = ["above", "pos", "elev"]
SETS = {"S1": ["e3"], "E": ERA, "M1": SAT, "M2": SAT + ERA, "M3": SAT + ERA + TER}; POST = {"ET": ERA + TER, "MT": SAT + TER}


def es(t): return 6.112 * np.exp(17.67 * t / (t + 243.5))                                    # hPa, t in C


def clear(a, t, q):
    """Per station (and pixel), hour and month: the q-quantile over the same hour of the months m-1..m+1 of all years."""
    t = pd.DatetimeIndex(t); o = np.full(a.shape, np.nan, np.float32)
    for h in np.unique(t.hour):
        for m in range(1, 13):
            k = (t.hour == h) & (t.month == m); w = (t.hour == h) & np.isin((t.month - m) % 12, (0, 1, 11))
            if k.any(): o[k] = np.nanquantile(a[w], q, axis=0)
    return o


def features(X, g):
    """One row per time and station. X: arrays (time, station, ...); g: station table in the same order."""
    t = pd.DatetimeIndex(X["t"]); mu = np.maximum(X["mu"], .1); r = X["B03"] / 100 / mu[..., None, None]; ex = r - clear(r, t, .12); c = slice(6, 9); f = {}; f["e3"] = np.nanmean(ex[:, :, c, c], (2, 3)); f["e15"] = np.nanmean(ex, (2, 3)); f["sd"] = np.nanstd(r[:, :, 4:11, 4:11], (2, 3)); d = slice(1, 4)
    r5 = X["B05"] / 100 / mu[..., None, None]; f["r16"] = r5[:, :, 2, 2]; b13, b15, b7 = (np.nanmean(X[b][:, :, d, d], (2, 3)) for b in ("B13", "B15", "B07")); f["dT"] = b13 - clear(b13, t, .88); f["b1315"], f["b0713"] = b13 - b15, b7 - b13; f["mu"] = mu
    z = g.e.to_numpy()[None]; H = X["CldTopHght"][:, :, d, d]; H = np.where((H > 0) & (H < 25000), H, np.nan); top = np.nanmedian(H, (2, 3)); f["notop"] = np.isnan(top).astype(float); f["top"] = np.clip(np.nan_to_num((top - z) / 1000, nan=-1.5), -1.5, 8); p = X["CloudPhase"][:, :, 2, 2]; f["ice"] = (p == 4).astype(float); f["liq"] = np.isin(p, (1, 2)).astype(float); f["ph"] = p
    Z = X["e_z"] / 9.80665; T, Q, CC, LW = (X["e_" + k] for k in ("t", "q", "cc", "lw"))
    def at(A, zz):                                                                         # linear in height; levels go upward in the atmosphere from the last to the first
        o = np.full(Z.shape[:2], np.nan)
        for k in range(len(LV) - 1): a, b = Z[..., k + 1], Z[..., k]; m = (zz >= a) & (zz < b) | ((k == len(LV) - 2) & (zz < a)); w = np.clip((zz - a) / np.maximum(b - a, 1), 0, 1); o = np.where(m, A[..., k + 1] * (1 - w) + A[..., k] * w, o)
        return o
    e = Q * LV / (.622 + .378 * Q); RH = 100 * e / es(T - 273.15); zz = np.broadcast_to(z, Z.shape[:2]).astype(float); f["rh"], f["rh_lo"], f["rh_hi"] = at(RH, zz), at(RH, zz - 300), at(RH, zz + 500); f["cc"], f["lw"] = at(CC, zz), at(LW, zz) * 1e4; lp = np.broadcast_to(LV, Z.shape); sp = X["e_sp"] / 100; zs = np.zeros(Z.shape[:2])
    for k in range(len(LV) - 1): m = (sp <= LV[k + 1]) & (sp > LV[k]); w = (LV[k + 1] - sp) / (LV[k + 1] - LV[k]); zs = np.where(m, Z[..., k + 1] * (1 - w) + Z[..., k] * w, zs)
    zs = np.where(sp > LV[-1], Z[..., -1] - (sp - LV[-1]) * 8.3, zs); f["lclz"] = np.clip((zs + 125 * (X["e_t2m"] - X["e_d2m"]) - z) / 1000, -3, 3); f["cbz"] = np.clip(np.nan_to_num((zs + X["e_cbh"] - z) / 1000, nan=8), -3, 8)
    for k in ("lcc", "mcc", "hcc"): f[k] = X["e_" + k]
    f["rain"] = np.log1p(X["e_tp"] * 1e4); f["ws"] = np.hypot(X["e_u10"], X["e_v10"]); tz = X["e_t2m"] - 273.15 - .006 * (z - zs); ez = np.minimum(es(X["e_d2m"] - 273.15), es(tz)); f["era_vpd"] = (es(tz) - ez) / 10; f["era_hum"] = (ez / es(tz) >= .95).astype(float); f["zs"] = zs
    n, m = f["e3"].shape; D = pd.DataFrame({k: np.asarray(v, float).ravel() for k, v in f.items()}); D["t"] = np.repeat(t, m); D["s"] = np.tile(g.s.to_numpy().astype(str), n); return D


def load(pat="rx/**/x_*.npz"):
    g = pd.read_pickle(glob.glob("ps/**/st.pkl", recursive=True)[0]); g["s"] = g.s.astype(str); F = sorted(glob.glob(pat, recursive=True)); L = [dict(np.load(f)) for f in F]; K = [k for k in L[0] if k != "s"]; print("OUT files", len(F), "slots", sum(len(x["t"]) for x in L)); X = {k: np.concatenate([x[k] for x in L]) for k in K}; D = features(X, g); o = pd.read_pickle(glob.glob("ps/**/obs.pkl", recursive=True)[0]); o["s"] = o.s.astype(str); D = D.merge(o[["s", "t", "vis", "rh", "tt", "td", "ww"]].rename(columns={"rh": "orh"}), on=["s", "t"]); g["elev"] = g.e / 1000; g["above"] = (g.e - g.zm) / 1000; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo); D = D.merge(g[["s", "name", "CTRY", "elev", "above", "pos", "e"]], on="s"); D["fog"] = (D.vis < 1000).astype(int); D["warm"] = D.t.dt.month.between(5, 10); D["cloud"] = (D.e3 >= .12).astype(float); D["low"] = ((D.e3 >= .12) & (D.top <= 3)).astype(float); D["S0"] = D.low; return D, g


def mk(kind):
    from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingClassifier
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)) if kind == "log" else HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=150, l2_regularization=5, random_state=0)


def fitp(kind, A, w, y, B):
    m = mk(kind); m.fit(A, y, **({"logisticregression__sample_weight": w} if kind == "log" else {"sample_weight": w})); return m, m.predict_proba(B)[:, 1]


def score(D, p, F):
    """Macro AUC over foggy stations, loss per station, and station x half-year shares."""
    from sklearn.metrics import roc_auc_score as auc
    D = D.assign(p=np.clip(p, 1e-4, 1 - 1e-4)); D["ll"] = -(D.fog * np.log(D.p) + (1 - D.fog) * np.log(1 - D.p)); A = {s: auc(x.fog, x.p) for s, x in D[D.s.isin(F)].groupby("s")}; q = D.groupby(["s", "warm"]).agg(o=("fog", "mean"), p=("p", "mean"), n=("fog", "size")); q = q[q.n >= 150]; h = q[q.index.get_level_values(0).isin(F)]; e = abs(h.p - h.o); ok = (e <= .03) | ((h.p / h.o.clip(lower=1e-6)).between(1 / 1.5, 1.5)); return dict(auc=np.mean(list(A.values())), ll=D.groupby("s").ll.mean().mean(), r_all=q.corr().o.p, r_fog=h.corr().o.p, mae=e.mean(), bias=(h.p - h.o).mean(), within=ok.mean(), n=len(h), mae_rest=abs(q.p - q.o)[~q.index.get_level_values(0).isin(F)].mean()), A, q


def fit():
    import joblib
    D, g = load(); need = sorted({c for v in SETS.values() for c in v}); ok = D[need].notna().all(axis=1); print("OUT hours", len(D), "usable", int(ok.sum()), "fog share usable %.3f all %.3f" % (D.fog[ok].mean(), D.fog.mean()), "missing by column", D[need].isna().mean()[lambda x: x > .002].round(3).to_dict()); D = D[ok].reset_index(drop=True); J = D.name.eq("UNZENDAKE").to_numpy(); fs = D[~J].groupby("s").fog.mean(); F = list(fs.index[fs >= .03]); print("OUT development stations", len(fs), "with fog >= 3 %:", len(F)); w = 1 / D.groupby("s").fog.transform("size").to_numpy(); w *= len(D) / w.sum(); y = D.fog.to_numpy(); P = {}; R = {}
    M = D.s.to_numpy(); near = {"TW466930": "TW466910"}; grp = np.array([dict([("466930", "466910")]).get(s, s) for s in M])
    for n, c in SETS.items():
        A = D[c].to_numpy(float)
        for k in ("log", "gbm"):
            p = np.full(len(D), np.nan)
            for s in np.unique(grp[~J]): te = grp == s; tr = ~te & ~J; p[te] = fitp(k, A[tr], w[tr], y[tr], A[te])[1]
            _, p[J] = fitp(k, A[~J], w[~J], y[~J], A[J]); P[n, k] = p; r, a, q = score(D[~J], p[~J], F); R[n, k] = r; u = D[J].assign(p=p[J]).groupby("warm")[["fog", "p"]].mean(); print("OUT", n, k, {i: round(float(v), 3) for i, v in r.items()}, "| Unzendake cold/warm obs", u.fog.round(3).tolist(), "pred", u.p.round(3).tolist(), "AUC %.3f" % __import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(y[J], p[J]), flush=True)
    r, a, q = score(D[~J], np.where(D.S0[~J] > 0, .5, .01), F); print("OUT S0 AUC %.3f" % r["auc"], "share of low cloud hours that are fog", D[~J & (D.S0 > 0)].query("s in @F").groupby("name").fog.mean().round(2).to_dict()); q0 = D[~J].groupby(["s", "warm"]).agg(o=("fog", "mean"), p=("S0", "mean")); q0 = q0[q0.index.get_level_values(0).isin(F)]; print("OUT S0 share vs fog share at foggy stations: r %.2f, mean difference %+.3f" % (q0.corr().o.p, (q0.p - q0.o).mean()))
    b = min(R, key=lambda k: R[k]["ll"]); print("OUT CHOSEN", b); r, a, q = score(D[~J], P[b][~J], F); nm = g.set_index("s").name; print("OUT AUC by mountain", {nm[s]: round(v, 3) for s, v in a.items()}); q = q.reset_index(); q["name"] = q.s.map(nm); print(q[q.s.isin(F)].round(3).to_string()); print("OUT largest false share at stations with little fog"); print(q[~q.s.isin(F)].assign(d=lambda x: x.p - x.o).sort_values("d", ascending=False).head(8).round(3).to_string()); print("OUT G1", r["auc"] >= .85, "G2", r["r_fog"] >= .8 and r["mae"] <= .08 and r["within"] >= .75, "r_fog %.3f mae %.3f within %.2f" % (r["r_fog"], r["mae"], r["within"])); u = D[J].assign(p=P[b][J]).groupby("warm")[["fog", "p"]].mean(); print("OUT G3a Unzendake within 5 points", bool((abs(u.p - u.fog) <= .05).all()))
    Path("fo").mkdir(exist_ok=True); O = D[["s", "t", "name", "fog", "warm", "low", "S0", "e3", "top"]].copy()
    for k, p in P.items(): O["_".join(k)] = p
    O.to_pickle("fo/pred.pkl"); joblib.dump({k: fitp(k[1], D.loc[~J, SETS[k[0]]].to_numpy(float), w[~J], y[~J], D.loc[J, SETS[k[0]]].to_numpy(float))[0] for k in P}, "fo/models.joblib"); D.to_pickle("fo/table.pkl"); moisture(D, g)


def moisture(D, g):
    """Test W: does the amount of low cloud describe how moist the place is, or do real fog and the position in the terrain add to it?"""
    from sklearn.linear_model import RidgeCV; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
    D = D.copy(); D["vpd"] = (es(D.tt) - es(np.minimum(D.td, D.tt))) / 10; D["RH"] = D.orh.where(D.orh.notna(), 100 * es(np.minimum(D.td, D.tt)) / es(D.tt)); D["hum"] = (D.RH >= 95).astype(float).where(D.RH.notna()); print("OUT W hours with vpd", int(D.vpd.notna().sum()), "with humidity", int(D.RH.notna().sum())); F = D.groupby("s").fog.mean(); F = F.index[F >= .03]; x = D[D.s.isin(F) & D.RH.notna()]
    x = x.assign(cls=np.select([x.fog == 1, x.low == 1, x.cloud == 1], ["in fog", "low cloud, not in fog", "higher cloud, not in fog"], "clear, not in fog")); print("OUT W hours at foggy stations"); print(x.groupby("cls").agg(n=("RH", "size"), RH=("RH", "median"), hum=("hum", "mean"), vpd=("vpd", "median")).round(2).to_string()); xm = x.groupby(["s", "cls"]).agg(RH=("RH", "median"), vpd=("vpd", "median")).groupby("cls").median(); print("OUT W median of station medians"); print(xm.round(2).to_string())
    for tgt, base in (("vpd", "era_vpd"), ("hum", "era_hum")):
        q = D[D[tgt].notna()].groupby(["s", "warm"]).agg(y=(tgt, "mean"), b=(base, "mean"), low=("low", "mean"), fog=("fog", "mean"), above=("above", "first"), pos=("pos", "first"), elev=("elev", "first"), n=("fog", "size")).reset_index(); q = q[q.n >= 150]; q["w"] = q.warm.astype(float); V = {"B0": ["b", "elev", "w"], "B1": ["b", "elev", "w", "low"], "B2": ["b", "elev", "w", "fog"], "B3": ["b", "elev", "w", "low", "fog"], "B4": ["b", "elev", "w", "low", "fog", "above", "pos"], "B1t": ["b", "elev", "w", "low", "above", "pos"]}; E = {}
        for n, c in V.items():
            p = np.zeros(len(q))
            for s in q.s.unique(): te = (q.s == s).to_numpy(); m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 2, 9))).fit(q.loc[~te, c], q.y[~te]); p[te] = m.predict(q.loc[te, c])
            E[n] = (p - q.y.to_numpy()) ** 2
        U = q.s.unique(); I = {s: np.flatnonzero(q.s == s) for s in U}; rng = np.random.default_rng(1); B = [np.concatenate([I[s] for s in rng.choice(U, len(U))]) for _ in range(2000)]; rm = lambda e, i=slice(None): float(np.sqrt(e[i].mean())); print("OUT W", tgt, "stations", len(U), "RMSE", {n: round(rm(e), 4) for n, e in E.items()}, "sd", round(float(q.y.std()), 3))
        for a, b in (("B1", "B0"), ("B2", "B0"), ("B2", "B1"), ("B3", "B1"), ("B4", "B3"), ("B1t", "B1")): d = [rm(E[a], i) - rm(E[b], i) for i in B]; print("OUT W", tgt, a, "minus", b, "%+.4f (%+.4f to %+.4f)" % (rm(E[a]) - rm(E[b]), *np.quantile(d, [.025, .975])))
        h = q[q.s.isin(F)]; print("OUT W", tgt, "correlation with low cloud share %.2f, with fog share %.2f (all); at foggy stations %.2f, %.2f" % (q.y.corr(q.low), q.y.corr(q.fog), h.y.corr(h.low), h.y.corr(h.fog)))



def cams():
    """The models of `fit` on the summits seen by the cameras of Kyushu, 21-28 December 2026 (never used in the fit)."""
    import joblib, camera as cm, contact_camera as cc
    from sklearn.metrics import roc_auc_score as auc
    g = pd.read_pickle(glob.glob("cs/**/st.pkl", recursive=True)[0]); g["s"] = g.s.astype(str); F = sorted(glob.glob("rc/**/x_*.npz", recursive=True)); L = [dict(np.load(f)) for f in F]; X = {k: np.concatenate([x[k] for x in L]) for k in L[0] if k != "s"}; D = features(X, g); g["elev"] = g.e / 1000; g["above"] = (g.e - g.zm) / 1000; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo); D = D.merge(g[["s", "name", "elev", "above", "pos"]], on="s"); K = cm.table(); K["t"] = (pd.to_datetime([f"2026-12-{q:02d}" for q in K.day]) + pd.to_timedelta(K.hour - 9, unit="h")).astype("datetime64[ns]"); D["t"] = D.t.astype("datetime64[ns]"); W = K[K.state < 9].merge(D.rename(columns={"name": "m", "low": "lowx"}), on=["m", "t"], how="left", suffixes=("_c", "")); y = (W.state > 0).astype(int).to_numpy(); print("OUT camera hours", len(W), "mountains", W.m.nunique(), "in cloud %.3f" % y.mean(), "slots", len(X["t"]), "with satellite", int(W.e3.notna().sum()), "with ERA5", int(W.rh.notna().sum())); M = joblib.load(glob.glob("fo/**/models.joblib", recursive=True)[0]); rng = np.random.default_rng(0); dy = W.day.to_numpy(); ix = {d: np.flatnonzero(dy == d) for d in np.unique(dy)}; bs = [np.concatenate([ix[d] for d in rng.choice(list(ix), len(ix))]) for _ in range(2000)]; R = {}
    def rep(n, p, w):
        yy = y[w]; q = np.full(len(W), np.nan); q[w] = p; b = [auc(y[i][np.isfinite(q[i])], q[i][np.isfinite(q[i])]) for i in bs if 0 < y[i][np.isfinite(q[i])].mean() < 1]; h = pd.DataFrame(dict(m=W.m[w], y=yy, p=p)).groupby("m").agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean")); late = w & (W.hour.to_numpy() >= 11); print("OUT cams", n, "n", int(w.sum()), "AUC %.3f (%.3f to %.3f)" % (auc(yy, p), *np.quantile(b, [.025, .975])), "11-15 h %.3f" % auc(y[late], q[late]), "mean %.3f against %.3f (fully hidden %.3f)" % (p.mean(), yy.mean(), (W.state[w] == 2).mean()), "mountains: rank r %.2f, r %.2f, mean abs difference %.3f" % (h.y.corr(h.p, method="spearman"), h.y.corr(h.p), abs(h.y - h.p).mean()), "kappa at .3 %.2f at .5 %.2f" % (cc.kap(yy, p >= .3), cc.kap(yy, p >= .5))); return h
    for (n, k), m in M.items():
        c = SETS[n]; w = W[c].notna().all(axis=1).to_numpy()
        if w.sum() > 50: R[n, k] = rep(f"{n} {k}", m.predict_proba(W.loc[w, c].to_numpy(float))[:, 1], w)
    w = W.e3.notna().to_numpy(); rep("kiri low cloud class", (W.sat[w] == 1).astype(float).to_numpy(), w)
    for q in R: print("OUT by mountain", q); print(R[q].round(2).to_string())



def post():
    """After seeing the result of `fit`: is the satellite needed once ERA5 and the terrain are known? (labelled post hoc in docs/REALFOG_RESULTS.md)"""
    import joblib
    D = pd.read_pickle(glob.glob("fo/**/table.pkl", recursive=True)[0]); O = pd.read_pickle(glob.glob("fo/**/pred.pkl", recursive=True)[0]); J = D.name.eq("UNZENDAKE").to_numpy(); fs = D[~J].groupby("s").fog.mean(); F = list(fs.index[fs >= .03]); w = 1 / D.groupby("s").fog.transform("size").to_numpy(); w *= len(D) / w.sum(); y = D.fog.to_numpy(); grp = D.s.replace("466930", "466910").to_numpy(); P = {tuple(c.split("_")): O[c].to_numpy() for c in O if "_" in c and c.split("_")[0] in SETS}; N = {}
    for n, c in POST.items():
        A = D[c].to_numpy(float)
        for k in ("log", "gbm"):
            p = np.full(len(D), np.nan)
            for s in np.unique(grp[~J]): te = grp == s; tr = ~te & ~J; p[te] = fitp(k, A[tr], w[tr], y[tr], A[te])[1]
            N[n, k], p[J] = fitp(k, A[~J], w[~J], y[~J], A[J]); P[n, k] = p
    for k in ("log", "gbm"): P["mean of M3 and ET", k] = (P["M3", k] + P["ET", k]) / 2
    ll = lambda p: -(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))  # noqa: E731
    for (n, k), p in P.items():
        if n in ("M2", "M3", "ET", "MT", "E") or "mean" in n: r = score(D[~J], p[~J], F)[0]; u = D[J].assign(p=p[J]).groupby("warm").p.mean(); print("OUT post", n, k, {i: round(float(v), 3) for i, v in r.items()}, "| Unzendake cold/warm", u.round(3).tolist())
    U = np.unique(D.s[~J]); rng = np.random.default_rng(2); L = {k: pd.Series(ll(p)).groupby(D.s.to_numpy()).mean() for k, p in P.items()}
    for a_, b_ in ((("M3", "gbm"), ("ET", "gbm")), (("M3", "log"), ("ET", "log")), (("M3", "gbm"), ("MT", "gbm")), (("M3", "gbm"), ("M2", "gbm"))): d = (L[a_] - L[b_])[U].to_numpy(); q = np.quantile([rng.choice(d, len(d)).mean() for _ in range(4000)], [.025, .975]); f = (L[a_] - L[b_])[F]; print("OUT post loss", a_, "minus", b_, "%+.4f (%+.4f to %+.4f)" % (d.mean(), *q), "foggy stations %+.4f, better at %d of %d" % (f.mean(), int((f < 0).sum()), len(f)))
    from scipy.stats import spearmanr
    for (n, k) in (("M3", "gbm"), ("ET", "gbm"), ("MT", "gbm")):                                # inside one mountain and month: does it pick the right days?
        x = D[["s", "fog"]].assign(p=P[n, k], ym=D.t.dt.to_period("M"))[D.s.isin(F).to_numpy() & ~J]; m = x.groupby(["s", "ym"]).agg(o=("fog", "mean"), p=("p", "mean"), n=("fog", "size")); m = m[m.n >= 40]; z = m - m.groupby("s").transform("mean"); print("OUT post months within a station", n, "r %.2f" % z.o.corr(z.p), "n", len(m))
    joblib.dump(N, "fo/models_post.joblib")


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; dict(fit=fit, cams=cams, post=post)[c](*a)
