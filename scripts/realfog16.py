"""Real fog, sixteenth stage: stations and photographed slopes learnt together, for Kyushu (docs/REALFOG16_PLAN.md). feat PART N WHICH | fit | ..."""
import glob, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
BAND = {60: (1100, 1550), 58: (700, 1400), 59: (1300, 1650), 101: (1100, 1750), 68: (1000, 1400), 100: (950, 1700), 99: (650, 1200), 93: (2000, 3150), 80: (1150, 1600), 74: (400, 1600)}; SETS = {"kyushu": (60, 58, 59, 101), "test": (68, 93, 80, 74), "twelve": (58, 99, 100)}


def points(which):
    """Slope and elevation band: middle of the slope, terrain as the mean of the 500 m pixels around the band (sd 50 m)."""
    import cloudline as c
    A = pd.read_pickle(G1("land/**/jp.pkl")); O = []
    for no in SETS[which]:
        a, d, R = c.VIEW[no]; la, lo = c.POS[no]; y, x = la + d * np.cos(np.radians(a)) / 111200, lo + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(la))); g = A[np.hypot((A.la - y) * 111200, (A.lo - x) * 111320 * np.cos(np.radians(la))) <= R]; K = ["above", "pos", *[f"k{v}" for v in range(18)]]; Q = g[K].to_numpy(float); z = g.z.to_numpy(float)
        for h in range(BAND[no][0] + 25, BAND[no][1], 50): q = -.5 * ((z - h) / 50) ** 2; w = np.exp(q - q.max()); w /= w.sum(); O.append((no, h, y, x, *(w @ Q)))
    return pd.DataFrame(O, columns=["no", "h", "la", "lo", *K])


def feat(part, n, which):
    """The ERA5 and terrain variables of v1.1 at the slopes and bands for the hours of the photographs, and the share of sea of ERA5."""
    import cloudline as c, realfog as r, realfog_fit2 as r2, xarray as xr
    G = points(which); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= G.la.min() - .6) & (la <= G.la.max() + .6)), np.flatnonzero((lo >= G.lo.min() - .6) & (lo <= G.lo.max() + .6)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lo = la[bi], lo[bj]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lo[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; nc = len(lo); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = G.h.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(float); T = {"test": c.testslots, "twelve": c.slots12}.get(which, c.slots)()[int(part)::int(n)]; V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); t0 = time.time(); O, TT = [], []; itp = lambda q: sum(q.reshape(-1, q.shape[-2] * q.shape[-1])[:, a] * w for a, w in zip(ix, W)); lsm = ds["land_sea_mask"]; lsm = np.asarray((lsm.isel(time=0) if "time" in lsm.dims else lsm).values, float)[bi, bj]; sea = 1 - itp(lsm)[0]  # noqa: E731
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    for m, t in enumerate(T):
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None for q in R): continue
        Y = {}
        for (k, _, _), q in zip(V, R): o = itp(np.nan_to_num(q, nan=9e3 if k == "cbh" else 0)); Y["e_" + k] = o.T if o.shape[0] > 1 else o[0]
        f = r2.era(Y, z); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[:, :16], K[:, 16], K[:, 17], z); O.append(D.to_numpy(np.float32)); TT.append(np.datetime64(t, "s"))
        if m % 50 == 0: print("TIME", m, len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("f16").mkdir(exist_ok=True); np.savez_compressed(f"f16/{which}_{int(part):02d}.npz", x=np.stack(O), t=np.array(TT), cols=np.array(list(D.columns)), no=G.no.to_numpy(), h=G.h.to_numpy(), above=G.above.to_numpy(), pos=G.pos.to_numpy(), sea=sea); print("OUT", which, part, "times", len(TT), "of", len(T), "points", len(G), "sea", {int(k): round(float(v), 2) for k, v in pd.Series(sea).groupby(G.no.to_numpy()).first().items()}, "%.0f s" % (time.time() - t0))



KYU = {60: "Yakushima", 59: "Kirishima", 58: "Aso-Kuju", 1058: "Aso-Kuju", 101: "Aso-Kuju", "47821099999": "Aso-Kuju", "47818099999": "Unzen"}; OUT = {68: "Daisen", 100: "Daisen", 99: "Daisen", 93: "Hotaka", "47690099999": "Nikko", "47622099999": "Karuizawa", "47894099999": "Tsurugi"}; SCORED = [n for n in (60, 59, 58, 101, "47821099999", "47818099999")]


def data():
    """One table: station hours and photographed bands with the variables of v1.1, the level of Japan (jpz), the share of sea, the target (0-1) and the weight of every row."""
    import realfog_fit2 as r2, xarray as xr
    from realfog6 import ramp, lo as lgt, si
    import joblib
    D, g = r2.table(); D = D[D.set.isin(["train", "old"])]; D = D[(D.set == "train") & ~D.s.isin(r2.KY) | D.s.isin([k for k in (*KYU, *OUT) if isinstance(k, str)])].copy(); D["site"] = D.s; g["s"] = g.s.astype(str); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); m = ds["land_sea_mask"]; m = np.asarray((m.sel(time="2020-07-01T00") if "time" in m.dims else m).values, float); assert np.isfinite(m).all()
    def seaof(la, lo): y, x = (90 - np.asarray(la, float)) * 4, np.asarray(lo, float) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; return 1 - (m[i, j] * (1 - fy) * (1 - fx) + m[i, j + 1] * (1 - fy) * fx + m[i + 1, j] * fy * (1 - fx) + m[i + 1, j + 1] * fy * fx)
    D["sea"] = D.s.map(dict(zip(g.s, seaof(g.lat, g.lon)))); num = D.s.str[:5].astype(int); D["jp"] = num.between(47401, 47999); C = list(dict.fromkeys([*r2.COL["E"], *r2.COL["ET"], "u", "v"])); D["y"], D["w"] = D.fog.astype(float), 1 / D.groupby(["s", D.t.dt.hour]).fog.transform("size"); M = joblib.load("frozen/models.joblib"); D["v11"] = si(lgt(r2.ens(M, D)) + np.where(D.jp, ramp(1000 * D.elev.to_numpy(), "c"), 0)); D["warm"] = (D.t + pd.Timedelta("9h")).dt.month.between(5, 10)
    P = pd.concat([pd.read_pickle(G1("r14/**/ten.pkl")), pd.read_pickle(G1("r14a/**/rows1058.pkl"))], ignore_index=True); P = P[P.t0.dt.hour.isin([6, 9, 12, 15, 18])]; P["t"] = P.t0 - pd.Timedelta("9h"); B = P.groupby(["cam", "t", "h"]).agg(y=("seen", "mean"), v11=("v11", "mean")).reset_index(); L = []
    for f in sorted(glob.glob("f16/**/*.npz", recursive=True)):
        q = np.load(f); n, m_, k = q["x"].shape; e = pd.DataFrame(q["x"].reshape(-1, k), columns=q["cols"]); e["t"] = np.repeat(q["t"].astype("datetime64[ns]"), m_)
        for c_ in ("no", "h", "above", "pos", "sea"): e[c_] = np.tile(q[c_], n)
        L.append(e)
    import cloudline as c; mid = {n: (c.POS[n][0] + c.VIEW[n][1] * np.cos(np.radians(c.VIEW[n][0])) / 111200, c.POS[n][1] + c.VIEW[n][1] * np.sin(np.radians(c.VIEW[n][0])) / (111320 * np.cos(np.radians(c.POS[n][0])))) for n in BAND}; ss = {n: float(seaof(*v)) for n, v in mid.items()}; print("OUT share of sea", {n: round(v, 2) for n, v in ss.items()}, "stations", {k: round(float(v), 2) for k, v in D.groupby("s").sea.first().items() if k in OUT or k in KYU}); E = pd.concat(L, ignore_index=True).drop_duplicates(["no", "h", "t"]); E["sea"] = E.no.map(ss); B["no"] = B.cam.replace({1058: 58}); B["t"] = B.t.astype("datetime64[ns]"); n0 = len(B); B = B.merge(E, on=["no", "h", "t"]); print("OUT photographed bands", n0, "with weather", len(B)); B["elev"], B["jp"], B["site"], B["warm"] = B.h / 1000, True, B.cam, (B.t + pd.Timedelta("9h")).dt.month.between(5, 10); B["w"] = 5 / B.groupby("site").y.transform("size") * np.where(B.site.isin([58, 1058]), .5, 1); K = ["site", "t", "warm", "y", "w", "v11", "jp", "sea", *C]; A = pd.concat([D[K], B[[*K, "h"]]], ignore_index=True); A["jpz"] = np.where(A.jp, ramp(1000 * A.elev.to_numpy(float), "c") / .755, 0); A = A[A[C].notna().all(axis=1)].reset_index(drop=True); print("OUT rows", len(A), "places", A.site.nunique(), "weight of the places of Japan above 600 m", {str(k): round(v, 1) for k, v in A[A.jpz > .3].groupby("site").w.sum().items()}); return A, P


def learn(A, mult, extra):
    """The four learners of v1.1 on rows with a target between 0 and 1; the places of Japan above 600 m count mult times."""
    import realfog_fit as rf, realfog_fit2 as r2
    w = A.w.to_numpy() * np.where(A.jpz > .3, mult, 1); y = A.y.to_numpy(); X = pd.concat([A, A[(y > 0) & (y < 1)]]); k = (y > 0) & (y < 1); W = np.r_[np.where(k, w * y, w), (w * (1 - y))[k]]; Y = np.r_[(y > 0).astype(int), np.zeros(k.sum(), int)]; W = W * len(W) / W.sum(); q = W > 0; o = {}
    for n, m in r2.MODELS: C = [*r2.COL[n], "jpz", *extra]; o[n, m] = (rf.fitp(m, X[C].to_numpy(float)[q], W[q], Y[q], X[C].to_numpy(float)[:5])[0], C)
    return o


def ens(M, A): return np.mean([m.predict_proba(A[C].to_numpy(float))[:, 1] for m, C in M.values()], 0)


def ll(y, p): p = np.clip(p, 1e-4, 1 - 1e-4); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def choose():
    """The weight and the share of sea, without Kyushu."""
    A, P = data(); Path("s16").mkdir(exist_ok=True); A.to_pickle("s16/A.pkl"); P.to_pickle("s16/P.pkl"); B = A[~A.site.isin(list(KYU))].reset_index(drop=True); grp = B.site.map(OUT); O = []
    for mult in (1, 3, 10):
        for ex in ([], ["sea"]):
            for g in sorted(set(OUT.values())):
                te = (grp == g).to_numpy()
                if te.sum() < 100: continue
                M = learn(B[~te], mult, ex); q = B[te]; p = ens(M, q)
                for s_ in q.site.unique(): k = (q.site == s_).to_numpy(); O.append(dict(mult=mult, sea=bool(ex), group=g, site=str(s_), n=int(k.sum()), seen=100 * q.y[k].mean(), new=100 * p[k].mean(), v11=100 * q.v11[k].mean(), loss=ll(q.y[k], p[k]), loss11=ll(q.y[k], q.v11[k])))
            print("OUT done", mult, ex, flush=True)
    O = pd.DataFrame(O); T = O.groupby(["mult", "sea", "group"])[["loss", "loss11"]].mean().groupby(["mult", "sea"]).mean(); print(T.round(4).to_string()); b = T.loss.idxmin(); print("OUT CHOSEN weight", b[0], "sea", b[1]); print(O[(O.mult == b[0]) & (O.sea == b[1])].round(3).to_string()); import json; Path("s16/chosen.json").write_text(json.dumps(dict(mult=int(b[0]), sea=bool(b[1])))); O.to_pickle("s16/choose.pkl")


def slopescore(Q, k):
    import realfog10 as r10
    return r10.table(Q[Q.t0.dt.hour.isin([9, 12, 15])], k)


def kyushu():
    """Q1-Q4: every part of Kyushu left out in turn, with the chosen form."""
    import json, joblib, realfog14  # noqa: F401 (names of the slopes)
    from sklearn.metrics import roc_auc_score as auc
    A, P, C = pd.read_pickle(G1("s16/**/A.pkl")), pd.read_pickle(G1("s16/**/P.pkl")), json.loads(Path(G1("s16/**/chosen.json")).read_text()); ex = ["sea"] if C["sea"] else []; grp = A.site.map(KYU); A["new"] = np.nan
    for g in sorted(set(KYU.values())): te = (grp == g).to_numpy(); A.loc[te, "new"] = ens(learn(A[~te], C["mult"], ex), A[te]); print("OUT left out", g, int(te.sum()), flush=True)
    R = {}
    for s_ in (60, 59, 58, 101, 1058):
        q = A[A.site == s_]; Q = P[P.cam == s_].merge(q[["t", "h", "new"]], on=["t", "h"])
        for k in ("v11", "new"): T = slopescore(Q, k).iloc[0]; R[(NM2[s_], k)] = dict(error=np.mean([abs(T.topM - T.top), abs(T.midM - T.mid)]), auc=T.auc, top=T.top, topM=T.topM, mid=T.mid, midM=T.midM, ratio=T.ratio, pm=T.h15 - T.h9, pmM=T.h15M - T.h9M)
    for s_ in ("47821099999", "47818099999"):
        q = A[A.site == s_].copy(); q["hr"] = (q.t + pd.Timedelta("9h")).dt.hour
        for k in ("v11", "new"): h = q.groupby(["warm", "hr"])[["y", k]].mean(); R[(NM2[s_], k)] = dict(error=100 * abs(h.y - h[k]).mean(), auc=auc(q.y > .5, q[k]), top=100 * q.y[q.warm].mean(), topM=100 * q[k][q.warm].mean(), mid=100 * q.y[~q.warm].mean(), midM=100 * q[k][~q.warm].mean())
        print("OUT", NM2[s_], "by half-year and hour (observed, v1.1, new)", {(bool(a), int(b)): tuple(np.round(100 * v, 1).tolist()) for (a, b), v in zip(q.groupby(["warm", "hr"])[["y", "v11", "new"]].mean().index, q.groupby(["warm", "hr"])[["y", "v11", "new"]].mean().to_numpy())})
    T = pd.DataFrame(R).T; print("OUT stations: top/mid are May-October/November-April"); print(T.round(2).to_string()); S = [NM2[n] for n in SCORED]; a, b = T.xs("v11", level=1).loc[S], T.xs("new", level=1).loc[S]; print("OUT mean difference: v1.1 %.2f new %.2f (%.0f %% less) | Yakushima %.1f -> %.1f | worst change %+.1f | AUC %.3f -> %.3f" % (a.error.mean(), b.error.mean(), 100 * (1 - b.error.mean() / a.error.mean()), a.error["Yakushima"], b.error["Yakushima"], (b.error - a.error).max(), a.auc.mean(), b.auc.mean())); print("OUT Q1", bool(b.error.mean() <= .8 * a.error.mean()), "Q2", bool(b.error["Yakushima"] <= 10), "Q3", bool((b.error - a.error).max() <= 2), "Q4", bool(b.auc.mean() >= a.auc.mean() - .005)); M = learn(A, C["mult"], ex); joblib.dump(dict(models=M, chosen=C), "s16/kyushu.joblib"); A[["site", "t", "h", "warm", "y", "w", "v11", "new"]].to_pickle("s16/scored.pkl")


NM2 = {60: "Yakushima", 59: "Kirishima", 58: "Aso", 101: "Kuju", 1058: "Aso 2011-14", "47821099999": "Asosan station", "47818099999": "Unzendake station"}


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
