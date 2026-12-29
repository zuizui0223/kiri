"""Real fog, seventh stage: basins and lowlands of Japan (docs/REALFOG7_PLAN.md). terr | obs PART N | columns PART N | fit"""
import sys, glob, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
G1 = lambda p: glob.glob(p, recursive=True)[0]; H8 = (0, 3, 6, 9, 12, 15, 18, 21)  # noqa: E731
TERR = ["d15", "hi15", "enc_min", "enc_mean", "sea10", "coast"]; MET = ["rh2", "dpd", "skin", "dt6", "dt12", "dd6", "dd12", "rain12", "blh", "inv", "sstd", "sun", "sun6", "doy_c", "doy_s"]
EXTRA = {"skt": ("skin_temperature", 0), "sst": ("sea_surface_temperature", 0), "t2m6": ("2m_temperature", 6), "d2m6": ("2m_dewpoint_temperature", 6), "t2m12": ("2m_temperature", 12), "d2m12": ("2m_dewpoint_temperature", 12), "tp3": ("total_precipitation", 3), "tp6": ("total_precipitation", 6), "tp9": ("total_precipitation", 9), "tp12": ("total_precipitation", 12)}


def times(): return [d + pd.Timedelta(hours=h) for d in pd.date_range("1991-01-02", "2022-12-31", freq="6D") for h in H8]


def terr():
    """Basin shape and sea around every land pixel of Japan (500 m), and the station table of Japan with the same numbers."""
    from scipy.ndimage import distance_transform_edt, maximum_filter1d
    from scipy.signal import fftconvolve
    from scipy.spatial import cKDTree
    G = pd.read_pickle(G1("land/**/jp.pkl")).reset_index(drop=True); i, j = G.i.to_numpy().astype(int), G.j.to_numpy().astype(int); Z = np.zeros((4400, 5000), np.float32); Z[i, j] = G.z; land = np.zeros_like(Z, bool); land[i, j] = True; o = {k: np.zeros(len(G), np.float32) for k in ("m15", "h15", "sea10", "coast")}
    for b in np.unique(i // 400):
        w = np.flatnonzero(i // 400 == b); a0, a1 = max(b * 400 - 60, 0), min(b * 400 + 460, 4400); lat = 46 - (b * 400 + 200) * .005; k = np.cos(np.radians(lat)); y, x = np.mgrid[-28:29, -40:41]; d = np.hypot(y * .556, x * .556 * k); D15, D10 = (d <= 15).astype(np.float32), (d <= 10).astype(np.float32); z, s = Z[a0:a1], (~land[a0:a1]).astype(np.float32); o["m15"][w] = (fftconvolve(z, D15 / D15.sum(), mode="same"))[i[w] - a0, j[w]]; o["sea10"][w] = np.clip(fftconvolve(s, D10 / D10.sum(), mode="same"), 0, 1)[i[w] - a0, j[w]]; h = np.zeros_like(z)
        for r in range(-27, 28): m = int(np.sqrt(max(15 ** 2 - (r * .556) ** 2, 0)) / (.556 * k)); q = maximum_filter1d(z, 2 * m + 1, axis=1); h = np.maximum(h, np.roll(q, -r, 0))
        o["h15"][w] = h[i[w] - a0, j[w]]; pad = distance_transform_edt(land[a0:a1], sampling=(.556, .556 * k)); o["coast"][w] = pad[i[w] - a0, j[w]]
    K = G[[f"k{v}" for v in range(16)]].to_numpy(np.float32); T = pd.DataFrame(dict(m15=o["m15"], h15=o["h15"], smin=K.min(1), smean=K.mean(1), sea10=o["sea10"], coast=np.minimum(o["coast"], 60))); Path("t7").mkdir(exist_ok=True); T.astype(np.float32).to_pickle("t7/land7.pkl"); print("OUT pixels", len(G), T.describe().loc[["mean", "min", "max"]].round(1).to_dict("index")); st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); st = st[(st.CTRY == "JA") & st.s.str.startswith("47") & (st.s.str.len() > 6)].reset_index(drop=True); q = np.load(G1("p5/**/sec.npz")); d, n = cKDTree(np.c_[G.la * 111.2, G.lo * 91]).query(np.c_[st.lat * 111.2, st.lon * 91], k=20); n = n[np.arange(len(st)), np.argmin(abs(G.z.to_numpy()[n] - st.e.to_numpy()[:, None]) + 40 * d, 1)]
    for v in range(18): st[f"k{v}"] = st[f"k{v}"].where(st[f"k{v}"].notna(), G[f"k{v}"].to_numpy()[n]) if f"k{v}" in st else G[f"k{v}"].to_numpy()[n]
    st = pd.concat([st, T.iloc[n].reset_index(drop=True)], axis=1); st.to_pickle("t7/st.pkl"); print("OUT stations", len(st), "below 200 m", int((st.e < 200).sum()), "200-600", int(st.e.between(200, 600).sum()), "above", int((st.e > 600).sum())); x = st[st.name.str.contains("HITOYOSHI|TSUYAMA|SHINJO|KUSHIRO|NEMURO|KARUIZAWA|TOKYO$", regex=True)]; print(x[["name", "e", "m15", "h15", "smin", "smean", "sea10", "coast"]].round(1).to_string())


def obs(part, n):
    """Visibility at the sampled times for one share of the stations."""
    import realfog as r
    from realfog5 import codes
    S = pd.read_pickle(G1("t7/**/st.pkl")).s.tolist()[int(part)::int(n)]; W = set(times())
    def one(a): x = r.isd(a); x = None if x is None or not len(x) else x[x.t.isin(W) & x.vis.notna()]; return None if x is None or not len(x) else codes(x)[["s", "t", "vis", "snow", "wet"]]
    with ThreadPoolExecutor(20) as ex: D = [x for x in ex.map(one, [(y, s) for s in S for y in range(1991, 2023)]) if x is not None and len(x)]
    D = pd.concat(D, ignore_index=True); k = D.groupby(["s", "t"])[["snow", "wet"]].any().reset_index(); D = D.drop_duplicates(["s", "t"])[["s", "t", "vis"]].merge(k, on=["s", "t"]); Path("o7").mkdir(exist_ok=True); D.to_pickle(f"o7/obs_{int(part)}.pkl"); print("OUT part", part, "stations", len(S), "reports", len(D), "fog %.4f" % (D.vis < 1000).mean())


def columns(part, n):
    """ERA5 at the stations: the variables of the earlier stages and the hours before."""
    import realfog as r, xarray as xr
    g = pd.read_pickle(G1("t7/**/st.pkl")); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; ei, ej = np.array([abs(la - y).argmin() for y in g.lat]), np.array([abs(lo - x).argmin() for x in g.lon]); lv = [list(ds.level.values).index(v) for v in r.LV]; V = [*((k, v, 0, 0) for k, v in r.SL.items()), *((k, v, 1, 0) for k, v in r.PL.items()), *((k, v, 0, h) for k, (v, h) in EXTRA.items())]; T = times()[int(part)::int(n)]; pool = ThreadPoolExecutor(10); K, S, t0 = [], {k: [] for k, *_ in V}, time.time()
    def one(a):
        t, (k, v, pl, h) = a
        for u in range(4):
            try:
                x = np.asarray(ds[v].sel(time=np.datetime64(t - pd.Timedelta(hours=h))).values, np.float32)
                if k == "sst":                                                             # nearest sea cell within 3 cells, else missing
                    q = np.full(len(ei), np.nan, np.float32)
                    for a_ in range(4):
                        for y in range(-a_, a_ + 1):
                            for z in range(-a_, a_ + 1): m = ~np.isfinite(q); q[m] = x[ei[m] + y, ej[m] + z]
                    return q
                return x[lv][:, ei, ej].T.copy() if pl else x[ei, ej].copy()
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60], flush=True); return None
    for c in range(0, len(T), 2):
        U = T[c:c + 2]; R = list(pool.map(one, [(t, v) for t in U for v in V]))
        for i, t in enumerate(U):
            q = R[i * len(V):(i + 1) * len(V)]
            if any(x is None for x in q): continue
            K.append(np.datetime64(t, "s")); [S[v[0]].append(x) for v, x in zip(V, q)]
        if c % 100 == 0: print("TIME", c, "of", len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("e7").mkdir(exist_ok=True); np.savez_compressed(f"e7/st_{int(part):02d}.npz", t=np.array(K), s=g.s.to_numpy().astype(str), **{"e_" + k: np.stack(v) for k, v in S.items()}); print("OUT part", part, "times", len(K), "of", len(T), "%.0f s" % (time.time() - t0))


def met(X, f, z, la, lo, t):
    """The new weather variables; X: raw ERA5 (time x place), f: result of realfog_fit2.era, z: elevation, t: UTC times."""
    from realfog_fit import es
    o = {}; T2, D2 = X["e_t2m"] - 273.15, X["e_d2m"] - 273.15; o["dpd"] = T2 - D2; o["rh2"] = 100 * es(D2) / es(T2); o["skin"] = X["e_skt"] - X["e_t2m"]
    for h in (6, 12): o[f"dt{h}"] = X["e_t2m"] - X[f"e_t2m{h}"]; o[f"dd{h}"] = (X["e_t2m"] - X["e_d2m"]) - (X[f"e_t2m{h}"] - X[f"e_d2m{h}"])
    o["rain12"] = np.log1p(1e4 * (X["e_tp"] + X["e_tp3"] + X["e_tp6"] + X["e_tp9"] + X["e_tp12"]) / 5); o["blh"] = np.log(np.maximum(X["e_blh"], 10)); Z = X["e_z"] / 9.80665; T = X["e_t"]; a = np.full(Z.shape[:-1], np.nan); zz = f["zs"] + 300
    for k in range(Z.shape[-1] - 1): lo_, hi = Z[..., k + 1], Z[..., k]; m = (zz >= lo_) & (zz < hi) | ((k == Z.shape[-1] - 2) & (zz < lo_)); w = np.clip((zz - lo_) / np.maximum(hi - lo_, 1), 0, 1); a = np.where(m, T[..., k + 1] * (1 - w) + T[..., k] * w, a)
    o["inv"] = a - X["e_t2m"]; o["sstd"] = np.nan_to_num(X["e_sst"] - X["e_t2m"], nan=0.)
    def sun(q): dy = q.dayofyear.to_numpy() - 1 + (q.hour.to_numpy() - 12) / 24; g = 2 * np.pi / 365 * dy; de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g); eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)); ha = np.radians(((q.hour.to_numpy() * 60 + eq)[:, None] + 4 * lo[None]) / 4 - 180); p = np.radians(la)[None]; return np.sin(p) * np.sin(de)[:, None] + np.cos(p) * np.cos(de)[:, None] * np.cos(ha)
    t = pd.DatetimeIndex(t); s = np.broadcast_shapes(o["dpd"].shape); o["sun"], o["sun6"] = np.broadcast_to(sun(t), s), np.broadcast_to(sun(t - pd.Timedelta("6h")), s); y = 2 * np.pi * t.dayofyear.to_numpy() / 365.25; o["doy_c"], o["doy_s"] = (np.broadcast_to(v[:, None], s) for v in (np.cos(y), np.sin(y))); return o


def shape(g, z):
    """Terrain variables of this stage from the raw numbers of `terr`."""
    return dict(d15=(g.m15 - z) / 1000, hi15=(g.h15 - z) / 1000, enc_min=(g.smin - z) / 1000, enc_mean=(g.smean - z) / 1000, sea10=g.sea10, coast=np.log1p(g.coast))


def table():
    import realfog_fit2 as r2
    g = pd.read_pickle(G1("t7/**/st.pkl")); g["elev"] = g.e / 1000; g["above"] = (g.e - g.zm) / 1000; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo).clip(lower=1)
    for k, v in shape(g, g.e).items(): g[k] = v
    O = pd.concat([pd.read_pickle(f) for f in glob.glob("o7/**/obs_*.pkl", recursive=True)]); O["t"] = O.t.astype("datetime64[ns]"); O = O[~O.snow]; K = g[[f"k{i}" for i in range(18)]].to_numpy(float); R = []
    for f in sorted(glob.glob("e7/**/st_*.npz", recursive=True)):
        X = dict(np.load(f)); assert (X["s"] == g.s.to_numpy()).all(); e = r2.era(X, g.e.to_numpy()[None]); zs = zsurf(X); e["zs"] = zs; m = met(X, e, g.e.to_numpy(), g.lat.to_numpy(float), g.lon.to_numpy(float), X["t"]); n = len(X["t"]); D = pd.DataFrame({k: np.broadcast_to(v, (n, len(g))).ravel().astype(np.float32) for k, v in {**{k: v for k, v in e.items() if k != "zs"}, **m}.items()}); D["t"] = np.repeat(X["t"].astype("datetime64[ns]"), len(g)); D["s"] = np.tile(g.s, n); ix = np.tile(np.arange(len(g)), n); D["lift"], D["rise"] = (v.astype(np.float32) for v in r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[ix][:, :16], K[ix][:, 16], K[ix][:, 17], np.tile(g.e.to_numpy(float), n))); R.append(D.merge(O, on=["s", "t"]))
    D = pd.concat(R, ignore_index=True).merge(g[["s", "name", "e", "lat", "lon", "elev", "above", "pos", *TERR]], on="s"); D["fog"] = (D.vis < 1000).astype(np.int8); D["dry"] = ((D.vis < 1000) & ~D.wet).astype(np.int8); j = D.t + pd.Timedelta("9h"); D["jst"], D["mon"] = j.dt.hour, j.dt.month; n = D.groupby("s").fog.transform("size"); return D[n >= 1000].reset_index(drop=True), g


def zsurf(X):
    """Height of the ERA5 surface (m) from the surface pressure, as in realfog_fit2.era."""
    from realfog_fit import LV
    Z = X["e_z"] / 9.80665; sp = X["e_sp"] / 100; zs = np.zeros(Z.shape[:-1])
    for k in range(len(LV) - 1): m = (sp <= LV[k + 1]) & (sp > LV[k]); w = (LV[k + 1] - sp) / (LV[k + 1] - LV[k]); zs = np.where(m, Z[..., k + 1] * (1 - w) + Z[..., k] * w, zs)
    return np.where(sp > LV[-1], Z[..., -1] - (sp - LV[-1]) * 8.3, zs)


def cols(): import realfog_fit2 as r2; return [c for c in r2.COL["ET"] if c not in ("lift", "rise")] + ["lift", "rise"] + TERR + MET


def train(A, y="fog"):
    """One specification, fixed before any score: logistic regression and boosted trees, averaged."""
    from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingClassifier
    w = 1 / A.groupby(["s", "jst"]).fog.transform("size").to_numpy() / A.groupby("s").jst.transform("nunique").to_numpy(); w *= len(A) / w.sum(); X = A[cols()].to_numpy(np.float32); a = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=1000)).fit(X, A[y], logisticregression__sample_weight=w); b = HistGradientBoostingClassifier(max_iter=400, learning_rate=.04, max_leaf_nodes=12, min_samples_leaf=400, l2_regularization=10, random_state=0).fit(X, A[y], sample_weight=w); return a, b


def prob(M, A): X = A[cols()].to_numpy(np.float32); return (M[0].predict_proba(X)[:, 1] + M[1].predict_proba(X)[:, 1]) / 2


def shares(D, cs):
    """Station means with every hour of the day at the same weight."""
    h = D.groupby(["s", "name", "e", "pos", "jst"])[cs].agg("mean").reset_index(); return h.groupby(["s", "name", "e", "pos"])[cs].mean().reset_index()


def fit():
    import joblib, realfog_fit2 as r2
    from realfog6 import ramp, si, lo
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score as auc
    D, g = table(); D = D[D[cols()].notna().all(axis=1)].reset_index(drop=True); print("OUT rows", len(D), "stations", D.s.nunique(), "fog reports", int(D.fog.sum()), flush=True); D["v11"] = si(lo(r2.ens(joblib.load("frozen/models.joblib"), D)) + ramp(1000 * D.elev.to_numpy(float), "c")); st = D.drop_duplicates("s")[["s", "lat", "lon"]]; st["b"] = (st.lat * 111.2 // 100).astype(int) * 1000 + (st.lon * 91 // 100).astype(int); B = np.sort(st.b.unique()); rng = np.random.default_rng(2026); hold = set(rng.choice(B, round(.2 * len(B)), replace=False)); rest = rng.permutation([b for b in B if b not in hold]); fold = {b: k % 5 for k, b in enumerate(rest)}; D["b"] = D.s.map(st.set_index("s").b); H = D.b.isin(hold).to_numpy(); print("OUT blocks", len(B), "held out", len(hold), "stations held out", D.s[H].nunique(), flush=True); D["p"] = np.nan; f = D.b.map(fold).to_numpy()
    for k in range(5): te = (f == k) & ~H; M = train(D[~te & ~H]); D.loc[te, "p"] = prob(M, D[te]); print("OUT fold", k, "stations", D.s[te].nunique(), flush=True)
    def rep(E, tag):
        S = shares(E, ["fog", "p", "v11"]); out = {}
        for nm, m in (("<200", S.e < 200), ("200-600 and basins", ((S.e >= 200) & (S.e < 600)) | ((S.e >= 600) & (S.pos < .35))), (">=600 other", (S.e >= 600) & (S.pos >= .35))):
            x = S[m]
            if len(x) < 4: print("OUT", tag, nm, "stations", len(x)); continue
            md = x.fog.median() if nm != "<200" else S.fog.median(); o = dict(n=len(x), r=x.fog.corr(x.p), rho=spearmanr(x.fog, x.p)[0], mae=abs(x.p - x.fog).mean(), mae11=abs(x.v11 - x.fog).mean(), null=abs(x.fog - md).mean(), r11=x.fog.corr(x.v11), rho11=spearmanr(x.fog, x.v11)[0], bias=(x.p - x.fog).mean()); out[nm] = o; print("OUT", tag, nm, {k: round(float(v), 4) for k, v in o.items()})
        A = [(auc(x.fog, x.p), auc(x.fog, x.v11)) for _, x in E.groupby("s") if x.fog.sum() >= 10]; out["auc"] = np.mean(A, 0); print("OUT", tag, "AUC within a station, new %.3f, v1.1 %.3f, stations %d" % (*out["auc"], len(A))); return out, S
    o, S = rep(D[~H], "CV"); a, b = o["<200"], o["200-600 and basins"]; g1 = a["r"] >= .6 and a["rho"] >= .6 and a["mae"] <= .75 * a["null"]; g2 = b["rho"] >= .5 and b["mae"] < b["mae11"]; g3 = o["auc"][0] > o["auc"][1]; print("OUT GATES G1", bool(g1), "G2", bool(g2), "G3", bool(g3)); x = S.assign(d=S.p - S.fog); fm = lambda q: [(v[1], round(100 * v[2], 1), round(100 * v[3], 1)) for v in q[["s", "name", "fog", "p"]].itertuples(index=False)] if False else [(n_, round(100 * a_, 1), round(100 * b_, 1)) for n_, a_, b_ in zip(q.name, q.fog, q.p)]  # noqa: E731
    print("OUT foggiest (observed, new; %)", fm(x.sort_values("fog", ascending=False).head(14))); print("OUT most missed", fm(x.sort_values("d").head(6)), "most false", fm(x.sort_values("d").tail(6))); y = D[~H].groupby("jst")[["fog", "p", "v11"]].mean(); print("OUT by hour", (100 * y).round(2).to_dict("index")); z = D[~H].groupby(["s", "mon"])[["fog", "p", "v11"]].mean().reset_index(); q = z.groupby("s").filter(lambda v: v.fog.mean() > .01).groupby("s"); print("OUT months within a foggy station: r new %.2f, v1.1 %.2f" % (q.apply(lambda v: v.fog.corr(v.p)).mean(), q.apply(lambda v: v.fog.corr(v.v11)).mean())); Path("f9").mkdir(exist_ok=True)
    if g1 and g2 and g3:
        M = train(D[~H]); D.loc[H, "p"] = prob(M, D[H]); h, Sh = rep(D[H], "HELD OUT"); r = Sh.fog.corr(Sh.p); print("OUT HELD OUT all: r %.3f rho %.3f mean abs difference %.4f median only %.4f ->" % (r, spearmanr(Sh.fog, Sh.p)[0], abs(Sh.p - Sh.fog).mean(), abs(Sh.fog - S.fog.median()).mean()), bool(r >= .5 and abs(Sh.p - Sh.fog).mean() < abs(Sh.fog - S.fog.median()).mean())); print("OUT held out stations", fm(Sh.sort_values("fog", ascending=False).head(12)))
    joblib.dump(train(D), "f9/low.joblib"); joblib.dump(train(D, "dry"), "f9/lowdry.joblib"); D[["s", "t", "name", "e", "pos", "jst", "mon", "fog", "dry", "p", "v11", "b"]].assign(hold=H).to_pickle("f9/pred.pkl")



def final():
    """The fixed specification on every row, for the maps. No score is computed here: the locked evaluation is scripts/rf7validate.py."""
    import joblib
    D, _ = table(); D = D[D[cols()].notna().all(axis=1)].reset_index(drop=True); print("OUT rows", len(D), "stations", D.s.nunique(), flush=True); Path("f9").mkdir(exist_ok=True); joblib.dump(dict(fog=train(D), dry=train(D, "dry")), "f9/low.joblib"); print("OUT trained")


def blend(z, pos):
    """Share of the lowland and basin model: 1 below 500 m or deep in a basin, 0 above 700 m on slopes and tops, linear between (docs/REALFOG7_PLAN.md)."""
    return np.clip(np.maximum((700 - z) / 200, (.45 - pos) / .2), 0, 1)


def natmap(part, n):
    """Fog and fog without rain on all land pixels where the lowland model has a share, sums by month and by half-year and hour (same days as v1.1, first set)."""
    import joblib, realfog as r, realfog6 as r6, realfog_fit2 as r2, xarray as xr
    G = pd.read_pickle(G1("land/**/jp.pkl")).reset_index(drop=True); T7 = pd.read_pickle(G1("t7/**/land7.pkl")).reset_index(drop=True); k = np.flatnonzero(blend(G.z.to_numpy(float), G.pos.to_numpy(float)) > 0); G, T7 = G.iloc[k].reset_index(drop=True), T7.iloc[k].reset_index(drop=True); M = joblib.load("f9/low.joblib"); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= 23.75) & (la <= 46.5)), np.flatnonzero((lo >= 121.5) & (lo <= 147.5)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lo = la[bi], lo[bj]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lo[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = (y - i).astype(np.float32), (x - j).astype(np.float32); nc = len(lo); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = G.z.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(np.float32); H = {q: np.asarray(v, np.float32) for q, v in shape(T7, z).items()}; plat, plon = G.la.to_numpy(float), G.lo.to_numpy(float); T = r6.mapslots()[int(part)::int(n)]; V = [*((q, v, 0, 0) for q, v in r.SL.items()), *((q, v, 1, 0) for q, v in r.PL.items()), *((q, v, 0, h) for q, (v, h) in EXTRA.items())]; pool = ThreadPoolExecutor(10); N = len(G); S = {q: np.zeros((12, N), np.float32) for q in ("fog", "dry")}; U = {q: np.zeros((2, 8, N), np.float32) for q in ("fog", "dry")}; nm, nh = np.zeros(12), np.zeros((2, 8)); t0 = time.time(); print("OUT pixels", N, flush=True)
    def rd(a):
        t, (q, v, pl, h) = a
        for u in range(4):
            try:
                d = np.asarray(ds[v].sel(time=np.datetime64(t - pd.Timedelta(hours=h))).values, np.float32); d = d[lv][:, bi, bj].copy() if pl else d[bi, bj].copy()
                if q == "sst":                                                             # nearest sea cell within 3 cells, as at the stations
                    o = d.copy()
                    for a_ in range(1, 4):
                        for y_ in range(-a_, a_ + 1):
                            for x_ in range(-a_, a_ + 1): m = ~np.isfinite(o); o[m] = np.roll(d, (-y_, -x_), (0, 1))[m]
                    d = o
                return d
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, q, str(err)[:60], flush=True); return None
    for c, t in enumerate(T):
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None for q in R): continue
        X = {}
        for (q, *_), d in zip(V, R): X["e_" + q] = np.nan_to_num(d, nan=9e3) if q == "cbh" else np.where(np.isfinite(d), d, R[0]) if q == "sst" else d
        P = {"fog": np.empty(N, np.float32), "dry": np.empty(N, np.float32)}
        for a in range(0, N, 200000):
            s_ = slice(a, a + 200000); ii, ww = [v[s_] for v in ix], [v[s_] for v in W]; Y = {}
            for q, d in X.items(): d = d.reshape(-1, d.shape[-2] * d.shape[-1]); o = sum(d[:, b_] * w for b_, w in zip(ii, ww)); Y[q] = o.T if o.shape[0] > 1 else o[0]
            f = r2.era(Y, z[s_]); f["zs"] = zsurf(Y); m = met({q: v[None] for q, v in Y.items()}, {"zs": f["zs"][None]}, z[s_], plat[s_], plon[s_], [t]); D = pd.DataFrame({**{q: np.asarray(v, np.float32) for q, v in f.items() if q != "zs"}, **{q: np.asarray(v, np.float32)[0] for q, v in m.items()}, **{q: v[s_] for q, v in H.items()}}); D["elev"], D["above"], D["pos"] = G.elev.to_numpy()[s_], G.above.to_numpy()[s_], G.pos.to_numpy()[s_]; D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[s_][:, :16], K[s_][:, 16], K[s_][:, 17], z[s_])
            for q in P: P[q][s_] = prob(M[q], D)
        P["dry"] = np.minimum(P["dry"], P["fog"]); jst = t + pd.Timedelta("9h"); mo, se, h = jst.month - 1, int(5 <= jst.month <= 10), H8.index(t.hour); nm[mo] += 1; nh[se, h] += 1
        for q in P: S[q][mo] += P[q]; U[q][se, h] += P[q]
        if c % 10 == 0: print("TIME", c, "of", len(T), "%.0f s" % (time.time() - t0), "bad", int((~np.isfinite(P["fog"])).sum()), flush=True)
    Path("n7").mkdir(exist_ok=True); np.savez_compressed(f"n7/n7_{int(part):02d}.npz", nm=nm, nh=nh, px=k, **{"S_" + q: v for q, v in S.items()}, **{"U_" + q: v for q, v in U.items()}); print("OUT part", part, "times", int(nm.sum()), "of", len(T), "%.0f s" % (time.time() - t0), "mean fog %.4f dry %.4f" % tuple(S[q].sum() / nm.sum() / N for q in ("fog", "dry")))



SAT7 = ["nl", "nl_an", "m8", "m8_an", "m8d"]; LAND7 = ["built2", "built10", "water2", "water10", "crop5"]; COL2 = lambda: cols() + SAT7 + LAND7 + ["v11l"]  # noqa: E731


def extra():
    """Night and morning low cloud of kiri V2.2 and land cover (ESA WorldCover 2021) around every land pixel (docs/REALFOG7_PLAN.md, second part)."""
    import rasterio as rio
    from scipy.ndimage import uniform_filter
    from scipy.signal import fftconvolve
    G = pd.read_pickle(G1("land/**/jp.pkl")).reset_index(drop=True); i, j = G.i.to_numpy().astype(int), G.j.to_numpy().astype(int); land = np.zeros((4400, 5000), np.float32); land[i, j] = 1; o = {}
    with rio.open(G1("v22/**/kiri_slope_cloud_500m_night.tif")) as f: n = f.read(1).astype(np.float32); n[n == 65535] = np.nan
    with rio.open(G1("v22/**/kiri_slope_cloud_hourly_500m.tif")) as f: h = f.read([1, 5]).astype(np.float32); h[h == -32768] = np.nan
    def disk(v, w, km, la):                                                                # weighted mean within km, by bands of latitude
        r = np.full((4400, 5000), np.nan, np.float32)
        for b in range(0, 4400, 400): k = np.cos(np.radians(46 - (b + 200) * .005)); ny, nx = int(km / .556) + 1, int(km / (.556 * k)) + 1; y, x = np.mgrid[-ny:ny + 1, -nx:nx + 1]; K = (np.hypot(y * .556, x * .556 * k) <= km).astype(np.float32); a0, a1 = max(b - ny - 1, 0), min(b + 400 + ny + 1, 4400); s = fftconvolve(v[a0:a1] * w[a0:a1], K, mode="same"); c = fftconvolve(w[a0:a1], K, mode="same"); r[b:b + 400] = (s / np.maximum(c, 1e-3))[b - a0:b - a0 + 400]
        return r
    def near(v): ok = np.isfinite(v).astype(np.float32); z = np.nan_to_num(v); m = uniform_filter(z, 3) / np.maximum(uniform_filter(ok, 3), 1e-6); return np.where(uniform_filter(ok, 3) > .1, m, np.nan), z, ok
    for k, v in (("nl", n / 1e4), ("m8", h[0] / 1e4)): m, z, ok = near(v); w = disk(z, ok, 25, None); o[k] = m[i, j]; o[k + "_an"] = (m - w)[i, j]
    o["m8d"] = o["m8"] - near(h[1] / 1e4)[0][i, j]; C = {c: np.zeros((4400, 5000), np.float32) for c in (40, 50, 80)}; W = np.zeros((4400, 5000), np.float32)
    def tile(a):
        la, lo = a; u = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{la:02d}E{lo:03d}_Map.tif"
        for q in range(4):
            try:
                with rio.open(u) as f: return a, f.read(1, out_shape=(2400, 2400))
            except rio.errors.RasterioIOError as e:
                if "404" in str(e) or "not recognized" in str(e) or "does not exist" in str(e): return a, None
                time.sleep(3)
        return a, None
    T = sorted({(int(la // 3 * 3), int(lo // 3 * 3)) for la, lo in zip(G.la[::50], G.lo[::50])}); got = 0
    with ThreadPoolExecutor(4) as ex:
        for (la, lo), t in ex.map(tile, T):
            if t is None: continue
            got += 1; r0, c0 = int(round((46 - (la + 3)) * 200)), int(round((lo - 122) * 200)); B = {c: (t == c).reshape(600, 4, 600, 4).mean((1, 3)).astype(np.float32) for c in C}; a0, a1, b0, b1 = max(r0, 0), min(r0 + 600, 4400), max(c0, 0), min(c0 + 600, 5000)
            for c in C: C[c][a0:a1, b0:b1] = B[c][a0 - r0:a1 - r0, b0 - c0:b1 - c0]
            W[a0:a1, b0:b1] = 1
    print("OUT land cover tiles", got, "of", len(T), "pixels covered %.4f" % W[i, j].mean())
    for k, c, km, w in (("built2", 50, 2, land), ("built10", 50, 10, land), ("water2", 80, 2, land), ("water10", 80, 10, land), ("crop5", 40, 5, land)): o[k] = disk(C[c], w, km, None)[i, j]
    E = pd.DataFrame(o).astype(np.float32); print("OUT missing", E.isna().mean().round(4).to_dict()); print(E.describe().loc[["mean", "min", "max"]].round(3).to_string()); E = E.fillna(E.median()); Path("x7").mkdir(exist_ok=True); E.to_pickle("x7/extra.pkl")


def stationpixel(g):
    """The land pixel used for each station (the same rule as in terr)."""
    from scipy.spatial import cKDTree
    G = pd.read_pickle(G1("land/**/jp.pkl")).reset_index(drop=True); d, n = cKDTree(np.c_[G.la * 111.2, G.lo * 91]).query(np.c_[g.lat * 111.2, g.lon * 91], k=20); return n[np.arange(len(g)), np.argmin(abs(G.z.to_numpy()[n] - g.e.to_numpy()[:, None]) + 40 * d, 1)]


def table2():
    """The table of the first part with the added variables and the v1.1 model left out for the stations it was trained on."""
    import joblib, realfog_fit2 as r2
    from realfog6 import ramp, lo, si
    D, g = table(); D = D[D[cols()].notna().all(axis=1)].reset_index(drop=True); E = pd.read_pickle(G1("x7/**/extra.pkl")).iloc[stationpixel(g)].reset_index(drop=True); E["s"] = g.s.to_numpy(); D = D.merge(E, on="s"); p = r2.ens(joblib.load("frozen/models.joblib"), D); L = joblib.load(G1("f8/**/lomo.joblib"))
    for s, m in L.items():
        k = (D.s == s).to_numpy()
        if k.any(): p[k] = r2.ens(m, D[k])
    D["v11"] = si(lo(p) + ramp(1000 * D.elev.to_numpy(float), "c")); D["v11l"] = lo(D.v11).astype(np.float32); return D, g


def fit2(tag="second"):
    """The locked evaluation once more with the added variables: same learner, blocks, hold-out and gates."""
    import joblib
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score as auc
    global cols
    D, g = table2(); base = cols; new = COL2(); cols = lambda: new; print("OUT rows", len(D), "stations", D.s.nunique(), "variables", len(new), flush=True); st = D.drop_duplicates("s")[["s", "lat", "lon"]].copy(); st["b"] = (st.lat * 111.2 // 100).astype(int) * 1000 + (st.lon * 91 // 100).astype(int); B = np.sort(st.b.unique()); rng = np.random.default_rng(2026); hold = set(rng.choice(B, round(.2 * len(B)), replace=False)); rest = rng.permutation([b for b in B if b not in hold]); fold = {b: k % 5 for k, b in enumerate(rest)}; D["b"] = D.s.map(st.set_index("s").b); H = D.b.isin(hold).to_numpy(); f = D.b.map(fold).to_numpy(); D["p"] = np.nan; print("OUT blocks", len(B), "held out", len(hold), "stations held out", D.s[H].nunique(), flush=True)
    for k in range(5): te = (f == k) & ~H; M = train(D[~te & ~H]); D.loc[te, "p"] = prob(M, D[te]); print("OUT fold", k, flush=True)
    def rep(E, tag):
        S = shares(E, ["fog", "p", "v11"]).merge(E[["s", "b", "coast"]].drop_duplicates(), on="s"); low, basin, sea = S.e < 600, S.pos < .35, np.expm1(S.coast) <= 5; o = {}
        for nm, m in (("all", S.e > -1), ("below600", low), ("below200", S.e < 200), ("200to600", low & (S.e >= 200)), ("G2", (low & (S.e >= 200)) | (~low & basin)), ("coastal", low & sea), ("inland basin", low & ~sea & basin), ("inland other", low & ~sea & ~basin)):
            x = S[m]
            if len(x) < 4: continue
            o[nm] = dict(n=len(x), mae=abs(x.p - x.fog).mean(), mae11=abs(x.v11 - x.fog).mean(), rho=spearmanr(x.fog, x.p)[0], rho11=spearmanr(x.fog, x.v11)[0], r=x.fog.corr(x.p), r11=x.fog.corr(x.v11), obs=x.fog.mean(), pred=x.p.mean()); print("OUT", tag, nm, {k: round(float(v), 4) for k, v in o[nm].items()})
        A = np.array([(auc(x.fog, x.p), auc(x.fog, x.v11)) for _, x in E.groupby("s") if x.fog.sum() >= 10]); o["auc"] = A.mean(0); print("OUT", tag, "AUC within a station new %.3f v1.1 %.3f n %d" % (*o["auc"], len(A))); return o, S
    o, S = rep(D[~H], "CV"); null = abs(S.fog[S.e < 200] - S.fog.median()).mean(); a, b = o["below200"], o["G2"]; g1 = a["r"] >= .6 and a["rho"] >= .6 and a["mae"] <= .75 * null; g2 = b["rho"] >= .5 and b["mae"] < b["mae11"]; g3 = o["auc"][0] > o["auc"][1]; print("OUT GATES G1", bool(g1), "(needs r, rho 0.6 and mean abs difference %.5f)" % (.75 * null), "G2", bool(g2), "G3", bool(g3)); fm = lambda q: [(n_, round(100 * a_, 1), round(100 * b_, 1)) for n_, a_, b_ in zip(q.name, q.fog, q.p)]; x = S.assign(d=S.p - S.fog)  # noqa: E731
    print("OUT foggiest (observed, new; %)", fm(x.sort_values("fog", ascending=False).head(16))); print("OUT most missed", fm(x.sort_values("d").head(8)), "most false", fm(x.sort_values("d").tail(8))); y = D[~H].groupby("jst")[["fog", "p"]].mean(); print("OUT by hour", (100 * y).round(2).to_dict("index")); z = D[~H].groupby(["s", "mon"])[["fog", "p", "v11"]].mean().reset_index(); q = z.groupby("s").filter(lambda v: v.fog.mean() > .01).groupby("s"); print("OUT months within a foggy station: r new %.2f, v1.1 %.2f" % (q.apply(lambda v: v.fog.corr(v.p)).mean(), q.apply(lambda v: v.fog.corr(v.v11)).mean())); Path("g9").mkdir(exist_ok=True)
    if g1 and g2 and g3: M = train(D[~H]); D.loc[H, "p"] = prob(M, D[H]); h, Sh = rep(D[H], "HELD OUT"); r = Sh.fog.corr(Sh.p); md = S.fog.median(); print("OUT HELD OUT all: r %.3f rho %.3f mean abs difference %.5f median only %.5f ->" % (r, spearmanr(Sh.fog, Sh.p)[0], abs(Sh.p - Sh.fog).mean(), abs(Sh.fog - md).mean()), bool(r >= .5 and abs(Sh.p - Sh.fog).mean() < abs(Sh.fog - md).mean())); print("OUT held out stations", fm(Sh.sort_values("fog", ascending=False).head(12)))
    D.loc[:, ["s", "t", "name", "e", "pos", "jst", "mon", "fog", "dry", "p", "v11", "b"]].assign(hold=H).to_pickle("g9/pred.pkl"); joblib.dump(dict(fog=train(D), dry=train(D, "dry"), cols=new), "g9/low2.joblib"); cols = base


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; globals()[c](*a)
