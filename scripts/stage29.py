"""Stage 29 (docs/REALFOG29_PLAN.md): the formula of the 5 km upper air learned with thirteen slopes, 2011-2026. test"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import msmdap as md, stage25 as s5, realfog10 as r10
G1, lo, si = s5.G1, s5.lo, s5.si; F7 = ["m_rh", "m_rh_lo", "m_rh_hi", "m_lclz", "m_low", "m_rain", "m_wind"]; NEAR = (60, 58, 59, 101, 68, 100, 99, 93, 97, 92, 83); KYU = ["Yakushima", "Aso", "Kirishima", "Kuju"]


def surface():
    """Ground height of the 5 km model, rows from north to south as in the archive."""
    import msm
    return msm.chunk("static/HSURF.om", None)


def columns(files):
    """Humidity and height profiles and surface values above the photographed slopes, one row per day and hour."""
    Z = surface(); print("OUT ground", Z.shape); P = {n: s5.centre(n)[:2] for n in md.WHERE if n != 1058}; O = {n: [] for n in P}
    for f in files:
        a = np.load(f); d = pd.Timestamp(Path(f).stem)
        for n, (la, ln) in P.items():
            b = md.WHERE[n]
            if b + "_rh" not in a: continue
            _, la1, lo0, _ = md.BOX[b]; y, x = (round((47.6 - la1) / .1) * -.1 + 47.6 - la) / .1, (ln - 120) / .125 - round((lo0 - 120) / .125); i, j = int(y), int(x); fy, fx = y - i, x - j; bil = lambda v: v[..., i, j] * (1 - fy) * (1 - fx) + v[..., i, j + 1] * (1 - fy) * fx + v[..., i + 1, j] * fy * (1 - fx) + v[..., i + 1, j + 1] * fy * fx  # noqa: E731
            r, c = int(round((47.6 - la) / .05)) - int(round((47.6 - la1) / .05)), int(round((ln - 120) / .0625)) - int(round((lo0 - 120) / .0625)); s = {k: a[f"{b}_{k}"][:, r, c] for k in ("t", "h", "u", "v", "low", "r")}; zs = float(Z[int(round((la - 22.4) / .05)), int(round((ln - 120) / .0625))]); R, H = bil(a[b + "_rh"]), bil(a[b + "_z"])
            for k, hr in enumerate((9, 12, 15)): O[n].append(dict(t0=d + pd.Timedelta(hours=hr), rh=R[k], z=H[k], zs=zs, **{q: float(v[k]) for q, v in s.items()}))
    return O


def vary(R, h):
    """The seven variables at elevation h."""
    at = lambda v: np.array([np.interp(v, r["z"], r["rh"]) for r in R]); g = lambda k: np.array([r[k] for r in R]); T, H = g("t") - 273.15, np.clip(g("h"), 1, 100); q = np.log(H / 100) + 17.625 * T / (243.04 + T); Td = 243.04 * q / (17.625 - q)  # noqa: E731
    return pd.DataFrame(dict(t0=[r["t0"] for r in R], m_rh=at(h), m_rh_lo=at(h - 300), m_rh_hi=at(h + 500), m_lclz=np.clip((g("zs") + 125 * (T - Td) - h) / 1000, -3, 3), m_low=g("low") / 100, m_rain=np.log1p(np.maximum(g("r"), 0)), m_wind=np.hypot(g("u"), g("v"))))


def learner(A, C, kind="log"):
    from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingClassifier
    w = 1 / A.groupby("cam").h.transform("size").to_numpy(); r = A.seen.to_numpy(); X = pd.concat([A, A])[C].to_numpy(float); y = np.r_[np.ones(len(A)), np.zeros(len(A))]; W = np.r_[w * r, w * (1 - r)]; W = W * len(W) / W.sum(); k = W > 0
    if kind == "log": return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(X[k], y[k], logisticregression__sample_weight=W[k])
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=150, l2_regularization=5, random_state=0).fit(X[k], y[k], sample_weight=W[k])


def one(d, k):
    T = r10.table(d, k); T["error"] = (abs(T.topM - T["top"]) + abs(T.midM - T["mid"])) / 2; T["rise_error"] = abs((T.h15M - T.h9M) - (T.h15 - T.h9)); return T


def rows():
    """Photographs with v1.1 and the seven variables; the old camera of Aso apart (cam 1058)."""
    import realfog14 as r14
    A = pd.concat([pd.read_pickle(G1(f)) for f in ("r14/**/ten.pkl", "r25/**/new.pkl", "r27/**/new.pkl")], ignore_index=True); O = r14.rows(1058, pd.read_pickle(G1("dr2/**/patches.pkl")), r14.npz("cu/**/m_*.npz"), r14.ratios()); O["cam"] = 1058; A = pd.concat([A, O], ignore_index=True)[["cam", "h", "pid", "t", "t0", "hid", "seen", "v11"]]; A["t0"] = A.t0.astype("datetime64[ns]"); A = A[A.t0.dt.hour.isin([9, 12, 15])]; C = columns(sorted(glob.glob("ma/**/*.npz", recursive=True))); o = []
    for (n, h), g in A.groupby(["cam", "h"]):
        R = C[58 if n == 1058 else n]
        if R: v = vary(R, h); v["t0"] = v.t0.astype("datetime64[ns]"); o.append(g.merge(v, on="t0"))
    B = pd.concat(o, ignore_index=True); k = B[F7].notna().all(axis=1); print("OUT photographs", A.groupby("cam").t.nunique().to_dict(), "with the 5 km model", B[k].groupby("cam").t.nunique().to_dict()); return B[k].reset_index(drop=True)


def shift(g, k):
    from scipy.optimize import brentq
    return brentq(lambda a: float((si(lo(g[k]) + a) - g.seen).mean()), -5, 5)


def test():
    B = rows(); Path("m9").mkdir(exist_ok=True); W = B[B.t0.dt.month.between(5, 10)]; print("OUT means at the slope, May-October: seen, v1.1, humidity, low cloud, rain"); print(W.groupby("cam")[["seen", "v11", "m_rh", "m_lclz", "m_low", "m_rain", "m_wind"]].mean().round(2).to_string()); print("OUT by year group: humidity and low cloud at Aso (58, 1058) and Kuju"); print(W[W.cam.isin([58, 1058, 101])].groupby(["cam", W.t0.dt.year])[["seen", "v11", "m_rh", "m_low"]].mean().round(2).to_string()); T_ = B[B.cam != 1058]; grp = lambda n: {68: 68, 100: 68, 1058: 58}.get(n, n)  # noqa: E731
    for k in ("new", "gbm"): B[k] = np.nan
    for g in sorted({grp(n) for n in B.cam.unique()}):
        te = B.cam.map(grp) == g; tr = T_[T_.cam.map(grp) != g]
        for k, kd in (("new", "log"), ("gbm", "gbm")): B.loc[te, k] = learner(tr, F7, kd).predict_proba(B.loc[te, F7].to_numpy(float))[:, 1]
    B["mix"] = (B.new + B.gbm) / 2; B.to_pickle("m9/rows.pkl"); D = B[B.t0.dt.month.between(5, 10) & B.cam.isin(NEAR)]; R = {}
    for k in ("v11", "new", "gbm", "mix"): T = one(D, k); R[k] = T; print("OUT", k, "| Kyushu error %.2f, eleven slopes %.2f, afternoon %.2f, AUC %.3f" % (T.error[KYU].mean(), T.error.mean(), T.rise_error.mean(), T.auc.mean())); print(T.round(2).to_string())
    a, b = R["v11"], R["new"]; O, N = (B[(B.cam == n) & B.t0.dt.month.between(5, 10)] for n in (1058, 58)); hs = sorted(set(O.h) & set(N.h)); O, N = O[O.h.isin(hs)], N[N.h.isin(hs)]; s = {k: (shift(O, k), shift(N, k)) for k in ("v11", "new", "gbm")}; print("OUT Aso, shift 2011-2014 and 2023-2026", {k: [round(x, 2) for x in v] + [round(v[0] - v[1], 2)] for k, v in s.items()}); J = dict(T1=bool(b.error[KYU].mean() <= .8 * a.error[KYU].mean()), T2=bool(b.error.mean() <= a.error.mean()), T3=bool(b.auc.mean() >= a.auc.mean() - .005), T4=bool(b.rise_error.mean() <= a.rise_error.mean()), T5=bool(abs(s["new"][0] - s["new"][1]) < .27)); print("OUT", J)
    r = np.random.default_rng(3); G = {k: v for k, v in D.groupby(D.t0.dt.normalize())}; K = list(G); Q = []
    for _ in range(200): d = pd.concat([G[K[i]] for i in r.integers(0, len(K), len(K))]); x, y = one(d, "v11"), one(d, "new"); Q.append((y.error[KYU].mean() - x.error[KYU].mean(), y.error.mean() - x.error.mean(), y.rise_error.mean() - x.rise_error.mean(), y.auc.mean() - x.auc.mean()))
    print("OUT difference new - v1.1, 95 % (days drawn): Kyushu, eleven, afternoon, AUC", np.quantile(np.array(Q), [.025, .5, .975], axis=0).round(3).T.tolist()); print("OUT without Yakushima: Kyushu %.2f -> %.2f" % (a.error[KYU[1:]].mean(), b.error[KYU[1:]].mean())); M = learner(T_, F7); print("OUT weights", dict(zip(F7, M[-1].coef_[0].round(2).tolist()))); import joblib; joblib.dump(M, "m9/upper13.joblib")
    for tag, x, y in (("learned to 2018, tested from 2023", T_.t0.dt.year <= 2018, T_.t0.dt.year >= 2023), ("learned from 2023, tested to 2018", T_.t0.dt.year >= 2023, T_.t0.dt.year <= 2018)):
        o = []
        for g in sorted({grp(n) for n in T_[y].cam.unique()} & {grp(n) for n in NEAR}): te = T_[y & (T_.cam.map(grp) == g)].copy(); te["new"] = learner(T_[x & (T_.cam.map(grp) != g)], F7).predict_proba(te[F7].to_numpy(float))[:, 1]; o.append(te)
        d = pd.concat(o); d = d[d.t0.dt.month.between(5, 10) & d.cam.isin(NEAR)]; print("OUT", tag, "| error v1.1 %.2f new %.2f" % (one(d, "v11").error.mean(), one(d, "new").error.mean()), "| signed", (100 * (d.groupby("cam").new.mean() - d.groupby("cam").seen.mean())).round(1).to_dict())


def grid(a, G, Z):
    """The seven variables at every pixel of Kyushu for the three hours of one day."""
    _, la1, lo0, _ = md.BOX["K"]; y, x = (round((47.6 - la1) / .1) * -.1 + 47.6 - G.la.to_numpy()) / .1, (G.lo.to_numpy() - 120) / .125 - round((lo0 - 120) / .125); i, j = y.astype(int), x.astype(int); fy, fx = y - i, x - j; b = lambda v: v[..., i, j] * (1 - fy) * (1 - fx) + v[..., i, j + 1] * (1 - fy) * fx + v[..., i + 1, j] * fy * (1 - fx) + v[..., i + 1, j + 1] * fy * fx; r, c = np.round((47.6 - G.la.to_numpy()) / .05).astype(int) - int(round((47.6 - la1) / .05)), np.round((G.lo.to_numpy() - 120) / .0625).astype(int) - int(round((lo0 - 120) / .0625)); zs = Z[np.round((G.la.to_numpy() - 22.4) / .05).astype(int), np.round((G.lo.to_numpy() - 120) / .0625).astype(int)]; z = G.z.to_numpy(float); H, R = b(a["K_z"]), b(a["K_rh"]); f = {k: a["K_" + k][:, r, c] for k in ("t", "h", "u", "v", "low", "r")}  # noqa: E731
    def at(v):
        o = np.empty((3, len(z)))
        for t in range(3): k = np.clip((H[t] <= v[None]).sum(0) - 1, 0, H.shape[1] - 2); q = np.arange(len(z)); h0, h1 = H[t][k, q], H[t][k + 1, q]; w = np.clip((v - h0) / (h1 - h0), 0, 1); o[t] = R[t][k, q] * (1 - w) + R[t][k + 1, q] * w
        return o
    T, h = f["t"] - 273.15, np.clip(f["h"], 1, 100); q = np.log(h / 100) + 17.625 * T / (243.04 + T); Td = 243.04 * q / (17.625 - q); return np.stack([at(z), at(z - 300), at(z + 500), np.clip((zs + 125 * (T - Td) - z) / 1000, -3, 3), f["low"] / 100, np.log1p(np.maximum(f["r"], 0)), np.hypot(f["u"], f["v"])], -1)


def pixels():
    import kyufog as kf
    G = pd.read_pickle(G1("land*/**/jp.pkl")); b, B = kf.BOX, md.BOX["K"]; return G[(G.la > max(b[0], B[0])) & (G.la < min(b[1], B[1] - .05)) & (G.lo > max(b[2], B[2])) & (G.lo < min(b[3], B[3] - .1)) & (G.z >= 600)].reset_index(drop=True)


def maps():
    """Share of hours in cloud on the days of the photographs, full formula and each Kyushu slope left out; and the formula hour by hour at the two stations."""
    B = pd.read_pickle(G1("m9/**/rows.pkl")); T_ = B[B.cam != 1058]; ML = {0: learner(T_, F7), **{n: learner(T_[T_.cam != n], F7) for n in (60, 58, 59, 101)}}; G, Z = pixels(), surface(); print("OUT pixels", len(G)); F = sorted(glob.glob("ma/**/*.npz", recursive=True)); S, N = np.zeros((5, 2, 3, len(G))), np.zeros((2, 3), int); st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); st = st[st.s.isin(["47821099999", "47818099999"])].reset_index(drop=True); g2 = pd.DataFrame(dict(la=st.lat, lo=st.lon, z=st.e)); Q = []
    for f in F:
        d = pd.Timestamp(Path(f).stem); a = np.load(f); h = int(5 <= d.month <= 10); X = grid(a, G, Z).reshape(-1, 7); N[h] += 1
        for m, M in enumerate(ML.values()): S[m, h] += M.predict_proba(X)[:, 1].reshape(3, -1)
        p = ML[0].predict_proba(grid(a, g2, Z).reshape(-1, 7))[:, 1].reshape(3, -1); Q += [dict(s=st.s[k], t=d + pd.Timedelta(hours=hr - 9), hr=hr, half=h, new=p[t, k]) for t, hr in enumerate((9, 12, 15)) for k in range(len(st))]
    Path("k29").mkdir(exist_ok=True); np.savez_compressed("k29/loo.npz", f=S / N[None, :, :, None], n=N, model=list(ML), la=G.la, lo=G.lo, z=G.z); print("OUT days by half-year", N[:, 0].tolist(), "mean of the formula (%)", (100 * S[0].mean(-1) / N).round(1).tolist())
    from sklearn.metrics import roc_auc_score as auc
    ob = pd.concat([pd.read_pickle(G1("t5/**/new.pkl"))[["s", "t", "any"]], pd.read_pickle(G1("f6/**/any_pred.pkl"))[["s", "t", "any"]]]).drop_duplicates(["s", "t"]); Q = pd.DataFrame(Q); Q["t"] = Q.t.astype("datetime64[ns]"); ob["t"] = pd.to_datetime(ob.t).astype("datetime64[ns]"); q = Q.merge(ob, on=["s", "t"]).merge(st[["s", "name", "e"]], on="s"); print("OUT stations at the same hours", len(q)); q.to_pickle("k29/stations.pkl")
    if len(q): print(q.groupby(["name", "half"]).apply(lambda g: pd.Series(dict(n=len(g), obs=100 * g["any"].mean(), new=100 * g.new.mean(), auc=auc(g["any"], g.new) if g["any"].nunique() > 1 else np.nan))).round(2).to_string())


def v11(part, n):
    """RealFog v1.1 at the same pixels, days and hours."""
    import realfog6 as r6, shutil
    G = pixels(); shutil.rmtree("land"); Path("land").mkdir(); G.to_pickle("land/jp.pkl"); print("OUT pixels", len(G)); D = list(md.photodays()); r6.mapslots = lambda per=1: [d + pd.Timedelta(hours=h - 9) for d in D for h in (9, 12, 15)]; r6.natmap(part, n, "c")


def subset():
    """The pixels of v11() for kyufog.improve."""
    import shutil
    G = pixels(); [shutil.rmtree(d) for d in glob.glob("land*")]; Path("landk").mkdir(); G.to_pickle("landk/jp.pkl"); print("OUT pixels", len(G))


def drift():
    """After the fact: the difference between photographs and formula by year, and the formula with a mark for the new model of 28 February 2017."""
    B = pd.read_pickle(G1("m9/**/rows.pkl")); W = B[B.t0.dt.month.between(5, 10)]; o = {(int(n), int(y)): dict(n=g.t.nunique(), v11=shift(g, "v11"), new=shift(g, "new")) for (n, y), g in W[W.cam.isin([*NEAR, 1058])].groupby(["cam", W.t0.dt.year]) if g.t.nunique() >= 60}; print("OUT shift that brings the mean to the photographs, by camera and year"); print(pd.DataFrame(o).T.round(2).to_string())
    B["era"] = (B.t0 >= "2017-03-01").astype(float); T_ = B[B.cam != 1058]; grp = lambda n: {68: 68, 100: 68, 1058: 58}.get(n, n)  # noqa: E731
    for tag, tr_ in (("mark of the new model", T_), ("mark, with the old camera of Aso in the learning", B)):
        B["e"] = np.nan
        for g in sorted({grp(n) for n in B.cam.unique()}): te = B.cam.map(grp) == g; B.loc[te, "e"] = learner(tr_[tr_.cam.map(grp) != g], [*F7, "era"]).predict_proba(B.loc[te, [*F7, "era"]].to_numpy(float))[:, 1]
        T = one(B[B.t0.dt.month.between(5, 10) & B.cam.isin(NEAR)], "e"); print("OUT after the fact,", tag, "| Kyushu %.2f, without Yakushima %.2f, eleven %.2f, afternoon %.2f, AUC %.3f" % (T.error[KYU].mean(), T.error[KYU[1:]].mean(), T.error.mean(), T.rise_error.mean(), T.auc.mean()), T.error.round(1).to_dict()); a, b = (B[(B.cam == n) & B.t0.dt.month.between(5, 10)] for n in (1058, 58)); hs = sorted(set(a.h) & set(b.h)); print("OUT   Aso, two periods", [round(shift(x[x.h.isin(hs)], "e"), 2) for x in (a, b)])


def yaku():
    """The correction of Yakushima from all days against the published one of 2026."""
    a = np.load(G1("k21o/**/improved.npz")); p = np.load(G1("yk/**/arrays.npz")); from scipy.spatial import cKDTree
    d, i = cKDTree(np.c_[a["la"], a["lo"]]).query(np.c_[p["la"], p["lo"]]); k = d < 1e-4; mod = 0; new = a["shift"][:, :, :, i[k]]; old = p["shift"][:, :, 3:6][..., k]; z = p["z"][k]; print("OUT Yakushima pixels", int(k.sum())); print("OUT mean shift (Nov-Apr / May-Oct; 9, 12, 15 h): all days, full formula", np.nanmean(new[0], -1).round(2).tolist(), "Yakushima left out", np.nanmean(new[1], -1).round(2).tolist()); print("OUT published: full", np.nanmean(old[0], -1).round(2).tolist(), "left out", np.nanmean(old[1], -1).round(2).tolist()); print("OUT mean of the six: new %.2f / left out %.2f, published %.2f / %.2f" % (np.nanmean(new[0]), np.nanmean(new[1]), np.nanmean(old[0]), np.nanmean(old[1])))
    for lo_, hi_ in ((600, 900), (900, 1200), (1200, 1500), (1500, 2000)): m = (z >= lo_) & (z < hi_); print("OUT ", lo_, hi_, int(m.sum()), "new %.2f published %.2f" % (np.nanmean(new[1][..., m]), np.nanmean(old[1][..., m])))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
