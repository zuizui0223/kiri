"""Real fog, second stage: ERA5 and terrain only, five hours of the day, tested at older mountain stations of Japan (docs/REALFOG2_PLAN.md). fit"""
import sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
import realfog_fit as rf
from realfog_fit import LV, ERA, TER, es
KY = ("47821099999", "47818099999"); MODELS = [("E", "log"), ("E", "gbm"), ("ET", "log"), ("ET", "gbm")]; COL = {"E": ERA, "ET": ERA + TER}; STAGE3 = bool(glob.glob("p3/**/sec.npz", recursive=True))
if STAGE3: COL["ET"] = ERA + TER + ["lift", "rise"]


def era(X, z):
    """The ERA5 variables of realfog_fit.features. X["e_*"]: (..., levels) for t, q, z, cc, lw and (...) for the others; z: elevation, broadcast to (...)."""
    f = {}; Z = X["e_z"] / 9.80665; T, Q, CC, LW = (X["e_" + k] for k in ("t", "q", "cc", "lw"))
    def at(A, zz):
        o = np.full(np.broadcast_shapes(Z.shape[:-1], zz.shape), np.nan)
        for k in range(len(LV) - 1): a, b = Z[..., k + 1], Z[..., k]; m = (zz >= a) & (zz < b) | ((k == len(LV) - 2) & (zz < a)); w = np.clip((zz - a) / np.maximum(b - a, 1), 0, 1); o = np.where(m, A[..., k + 1] * (1 - w) + A[..., k] * w, o)
        return o
    e = Q * LV / (.622 + .378 * Q); RH = 100 * e / es(T - 273.15); zz = np.asarray(z, float); f["rh"], f["rh_lo"], f["rh_hi"] = at(RH, zz), at(RH, zz - 300), at(RH, zz + 500); f["cc"], f["lw"] = at(CC, zz), at(LW, zz) * 1e4; sp = X["e_sp"] / 100; zs = np.zeros(Z.shape[:-1])
    for k in range(len(LV) - 1): m = (sp <= LV[k + 1]) & (sp > LV[k]); w = (LV[k + 1] - sp) / (LV[k + 1] - LV[k]); zs = np.where(m, Z[..., k + 1] * (1 - w) + Z[..., k] * w, zs)
    zs = np.where(sp > LV[-1], Z[..., -1] - (sp - LV[-1]) * 8.3, zs); f["lclz"] = np.clip((zs + 125 * (X["e_t2m"] - X["e_d2m"]) - zz) / 1000, -3, 3); f["cbz"] = np.clip(np.nan_to_num((zs + X["e_cbh"] - zz) / 1000, nan=8), -3, 8)
    for k in ("lcc", "mcc", "hcc"): f[k] = X["e_" + k]
    f["rain"] = np.log1p(X["e_tp"] * 1e4); f["ws"] = np.hypot(X["e_u10"], X["e_v10"]); f["u"], f["v"] = X["e_u10"], X["e_v10"]; return f


def wind(u, v, sec, gx, gy, z):
    """lift: rise of the 10 m wind over the mean slope within 10 km (m/s); rise: elevation above the mean of the 5-25 km upwind sector (km). sec: (..., 16)."""
    a = np.degrees(np.arctan2(-u, -v)) % 360 / 22.5; i = np.floor(a).astype(int) % 16; w = a - np.floor(a); m = np.take_along_axis(sec, i[..., None], -1)[..., 0] * (1 - w) + np.take_along_axis(sec, ((i + 1) % 16)[..., None], -1)[..., 0] * w; return u * gx + v * gy, (z - m) / 1000


def ens(M, A): return np.mean([m.predict_proba(A[COL[n]].to_numpy(float))[:, 1] for (n, _), m in M.items()], 0)


def train(A): w = 1 / A.groupby(["s", A.t.dt.hour]).fog.transform("size").to_numpy(); w *= len(A) / w.sum(); return {(n, k): rf.fitp(k, A[COL[n]].to_numpy(float), w, A.fog.to_numpy(), A[COL[n]].to_numpy(float)[:5])[0] for n, k in MODELS}


def daywind():
    """The 10 m wind components of ERA5 at the daytime hours of the first stage."""
    L = []
    for f in sorted(glob.glob("rx/**/x_*.npz", recursive=True)): x = np.load(f); n, m = x["e_u10"].shape; L.append(pd.DataFrame(dict(s=np.tile(x["s"].astype(str), n), t=np.repeat(x["t"].astype("datetime64[ns]"), m), u=x["e_u10"].ravel(), v=x["e_v10"].ravel())))
    return pd.concat(L, ignore_index=True)


def table():
    g = pd.read_pickle(glob.glob("p2/**/st.pkl", recursive=True)[0]); g["s"] = g.s.astype(str); L = [dict(np.load(f)) for f in sorted(glob.glob("ex/**/st_*.npz", recursive=True))]; assert all((x["s"] == g.s.to_numpy()).all() for x in L); X = {k: np.concatenate([x[k] for x in L]) for k in L[0] if k != "s"}; f = era(X, g.e.to_numpy()[None]); n = len(X["t"]); D = pd.DataFrame({k: np.broadcast_to(v, (n, len(g))).ravel().astype(float) for k, v in f.items()}); D["t"] = np.repeat(X["t"].astype("datetime64[ns]"), len(g)); D["s"] = np.tile(g.s, n); T = pd.read_pickle(glob.glob("fo/**/table.pkl", recursive=True)[0]); T["t"] = T.t.astype("datetime64[ns]"); T["s"] = T.s.astype(str); T = T.merge(daywind(), on=["s", "t"], how="left") if STAGE3 else T.assign(u=np.nan, v=np.nan); D = pd.concat([D, T[["s", "t", *ERA, "u", "v"]]], ignore_index=True).drop_duplicates(["s", "t"]); o = pd.read_pickle(glob.glob("p2/**/obs.pkl", recursive=True)[0]); o["t"] = o.t.astype("datetime64[ns]"); o["s"] = o.s.astype(str); c = pd.read_pickle(glob.glob("ch/**/hill.pkl", recursive=True)[0]); c = c[(c.s.astype(str).str[:5] == "47821") & c.vis.notna() & (c.t.dt.minute == 0) & c.t.dt.hour.isin([0, 3, 6, 12, 18])]; c = pd.DataFrame(dict(s="47821099999", t=c.t.astype("datetime64[ns]"), vis=c.vis.astype(float), set="old")).drop_duplicates("t"); print("OUT Asosan reports after 2000", len(c), c.t.dt.year.min(), c.t.dt.year.max(), "fog %.3f" % (c.vis < 1000).mean()); o = pd.concat([o, c], ignore_index=True).drop_duplicates(["s", "t"]); D = D.merge(o[["s", "t", "vis", "set"]], on=["s", "t"]); g["elev"] = g.e / 1000; g["above"] = (g.e - g.zm) / 1000; g["pos"] = (g.e - g.zlo) / (g.zhi - g.zlo); D = D.merge(g[["s", "name", "elev", "above", "pos"]], on="s"); D["fog"] = (D.vis < 1000).astype(int); jst = D.t + pd.Timedelta("9h"); D["warm"] = jst.dt.month.between(5, 10); D["mon"] = jst.dt.month; D["jst"] = jst.dt.hour; D = stage3(D, g) if STAGE3 else D; ok = D[ERA].notna().all(axis=1); print("OUT times", n, "rows", len(D), "usable", int(ok.sum())); return D[ok].reset_index(drop=True), g


def stage3(D, g):
    """Leave out hours with snow, add wind and terrain (docs/REALFOG3_PLAN.md)."""
    q = np.load(glob.glob("p3/**/sec.npz", recursive=True)[0]); ix = pd.Series(np.arange(len(q["s"])), index=q["s"]).reindex(D.s).to_numpy(); D["lift"], D["rise"] = wind(D.u.to_numpy(float), D.v.to_numpy(float), q["sec"][ix], q["gx"][ix], q["gy"][ix], 1000 * D.elev.to_numpy()); W = pd.read_pickle(glob.glob("p3/**/wx.pkl", recursive=True)[0]); D = D.merge(W, on=["s", "t"], how="left"); D["snow"], D["wet"] = D.snow.fillna(False).astype(bool), D.wet.fillna(False).astype(bool); n = len(D); D = D[~D.snow & D.u.notna()]; print("OUT stage 3: rows", n, "left without snow and with wind", len(D), "lift quantiles", D.lift.quantile([.05, .5, .95]).round(3).tolist(), "rise", D.rise.quantile([.05, .5, .95]).round(2).tolist()); return D.reset_index(drop=True)


def fit():
    import joblib
    from sklearn.metrics import roc_auc_score as auc
    D, g = table(); A = D[(D.set == "train") & ~D.s.isin(KY)].reset_index(drop=True); print("OUT training rows", len(A), "stations", A.s.nunique(), A.groupby("jst").fog.agg(["size", "mean"]).round(3).to_dict("index")); grp = A.s.replace("466930", "466910").to_numpy(); p = np.zeros(len(A)); keep = {}
    for s in np.unique(grp): te = grp == s; M = train(A[~te]); p[te] = ens(M, A[te]); keep[s] = M if s.startswith("47") else None
    fs = A.groupby("s").fog.mean(); F = list(fs.index[fs >= .03]); r, a, q = rf.score(A, p, F); print("OUT R1", {k: round(float(v), 3) for k, v in r.items()}, "foggy stations", len(F)); r1 = r["auc"] >= .85 and r["r_fog"] >= .8 and r["mae"] <= .08 and r["within"] >= .75; nm = g.set_index("s").name; q = q.reset_index(); q["name"] = q.s.map(nm); print(q[q.s.isin(F)].round(3).to_string()); h = A.assign(p=p)[A.s.isin(F)].groupby("jst")[["fog", "p"]].mean(); print("OUT by hour (JST) at foggy stations", h.round(3).to_dict("index")); Mall = train(A); Path("f2").mkdir(exist_ok=True); joblib.dump(Mall, "f2/models.joblib"); O = D[D.set == "old"]; out = {}
    for s in ("47821099999", "47818099999", "47690099999", "47622099999", "47894099999"):
        x = O[O.s == s].copy()
        if len(x) < 100: continue
        x["p"] = ens(keep.get(s) or Mall, x); v = x.groupby("warm")[["fog", "p"]].mean(); m = x.groupby("mon")[["fog", "p"]].mean(); hh = x.groupby("jst")[["fog", "p"]].agg("mean"); au = auc(x.fog, x.p); d = (v.p - v.fog); rc = m.fog.corr(m.p); ym = x.t.dt.year; yy = x.groupby(ym).filter(lambda z: len(z) >= 60).groupby("t"); print("OUT OLD", nm[s], "hours", len(x), "years", x.t.dt.year.min(), x.t.dt.year.max(), "AUC %.3f" % au, "cold obs %.3f pred %.3f, warm obs %.3f pred %.3f" % (v.fog[False], v.p[False], v.fog[True], v.p[True]), "months r %.2f" % rc, "| by hour JST", hh.round(3).to_dict("index")); print("OUT    months obs", m.fog.round(2).tolist(), "pred", m.p.round(2).tolist()); out[s] = bool((abs(d) <= .05).all() and au >= .85 and rc >= .8)
        for n, k in MODELS: pk = (keep.get(s) or Mall)[n, k].predict_proba(x[COL[n]].to_numpy(float))[:, 1]; print("OUT    part", n, k, "AUC %.3f" % auc(x.fog, pk), "cold %.3f warm %.3f" % (pk[~x.warm].mean(), pk[x.warm].mean()))
    print("OUT GATES R1", bool(r1), "R2 Asosan", out.get(KY[0]), "R3 Unzendake", out.get(KY[1]))



BOX = (30.1, 34.4, 128.9, 132.4)                                                            # south, north, west, east (inside the ERA5 box)


def pix():
    """500 m land pixels of the box: position, elevation, and the terrain within 5 km from the 90 m DEM, as `terrain` does at the stations."""
    import rasterio as rio, slope_japan as sj, stewartia_species as ss
    from scipy.ndimage import maximum_filter, minimum_filter, convolve
    q = np.load(glob.glob("p/**/px.npz", recursive=True)[0]); la, lo = sj.latc(q["i"].astype(int)), sj.lonc(q["j"].astype(int)); k = (la > BOX[0]) & (la < BOX[1]) & (lo > BOX[2]) & (lo < BOX[3]); i, j, z = q["i"][k].astype(int), q["j"][k].astype(int), q["z"][k].astype(float); S, N, W, E = 29, 36, 128, 134; H = np.zeros(((N - S) * 1200, (E - W) * 1200), np.float32)
    for y in range(S, N):
        for x in range(W, E):
            try:
                with rio.open(ss.glo90(x, y)) as f: t = f.read(1)
            except Exception: continue  # noqa: BLE001
            r = (N - 1 - y) * 1200; H[r:r + 1200, (x - W) * 1200:(x - W + 1) * 1200] = t[:1200, :1200]
    B = H.reshape(H.shape[0] // 6, 6, H.shape[1] // 6, 6); m, lo_, hi = B.mean((1, 3)), B.min((1, 3)), B.max((1, 3)); yy, xx = np.indices((21, 25)); fp = np.hypot((yy - 10) * .005 * 111.2, (xx - 12) * .005 * 111.2 * np.cos(np.radians(32.3))) <= 5; zm, zl, zh = convolve(m, fp / fp.sum()), minimum_filter(lo_, footprint=fp), maximum_filter(hi, footprint=fp); r, c = np.round((N - sj.latc(i)) / .005 - .5).astype(int), np.round((sj.lonc(j) - W) / .005 - .5).astype(int); G = pd.DataFrame(dict(i=i, j=j, la=sj.latc(i), lo=sj.lonc(j), z=z, zm=zm[r, c], zlo=zl[r, c], zhi=zh[r, c])); G["elev"] = G.z / 1000; G["above"] = (G.z - G.zm) / 1000; G["pos"] = ((G.z - G.zlo) / (G.zhi - G.zlo).clip(lower=1)); secs(G, m, r, c); print("OUT pixels", len(G), "elevation check r %.4f, mean difference %.1f m" % (np.corrcoef(z, m[r, c])[0, 1], (m[r, c] - z).mean())); Path("k2").mkdir(exist_ok=True); G.to_pickle("k2/pix.pkl")


def secs(G, m, r, c):
    """Upwind sector means and mean slope at the pixels, with the same kernels as at the stations (row by row of whole degrees)."""
    from scipy.signal import fftconvolve
    from realfog import kernels
    S, gx, gy = kernels(32.3); O = np.stack([fftconvolve(m, k[::-1, ::-1], mode="same")[r, c] for k in (*S, gx, gy)], 1); Path("k2").mkdir(exist_ok=True); np.savez("k2/sec.npz", sec=O[:, :16], gx=O[:, 16], gy=O[:, 17])


def shift(p):
    """The offset of the log odds for the mountains of Japan (docs/REALFOG5_RESULTS.md), set by RF_OFFSET; 0 leaves the probability as it is."""
    import os
    c = float(os.environ.get("RF_OFFSET", 0)); q = np.clip(p, 1e-6, 1 - 1e-6); return p if c == 0 else 1 / (1 + np.exp(-(np.log(q / (1 - q)) + c)))


def kymap(part):
    """Sum of the probabilities by half-year, hour and period over the times 1991-2020 of one share, bilinear between the ERA5 cells."""
    import joblib
    G = pd.read_pickle(glob.glob("k2/**/pix.pkl", recursive=True)[0]); M = joblib.load(glob.glob("f2/**/models.joblib", recursive=True)[0]); X = dict(np.load(glob.glob(f"ex/**/box_{int(part):02d}.npz", recursive=True)[0])); t = pd.DatetimeIndex(X["t"]); la, lo = X["la"], X["lo"]; y, x = (la[0] - G.la.to_numpy()) / .25, (G.lo.to_numpy() - lo[0]) / .25; y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - y0, x - x0; C = [(y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx), (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)]; HH = [0, 3, 6, 12, 18]; S = np.zeros((2, 2, 5, len(G))); n = np.zeros((2, 2, 5)); T = np.flatnonzero((t.year >= 1991) & (t.year <= 2020)); z = G.z.to_numpy(); q_ = glob.glob("k2/**/sec.npz", recursive=True); Q = dict(np.load(q_[0])) if q_ and STAGE3 else None
    for k in T[::2]:
        j = t[k] + pd.Timedelta("9h"); p = np.zeros(len(G)); u = np.unique(np.concatenate([a * 1000 + b_ for a, b_, _ in C]))
        rows = []
        for a, b_, w in C:
            x_ = {v: X[v][k][..., a, b_].T if X[v][k].ndim == 3 else X[v][k][a, b_] for v in X if v.startswith("e_")}; f = pd.DataFrame({v: np.broadcast_to(q, len(G)) for v, q in era(x_, z).items()}); f[TER] = G[TER].to_numpy()
            if Q is not None: f["lift"], f["rise"] = wind(f.u.to_numpy(float), f.v.to_numpy(float), Q["sec"], Q["gx"], Q["gy"], z)
            rows.append(f)
        P = shift(ens(M, pd.concat(rows, ignore_index=True))).reshape(4, -1); p = sum(P[q] * C[q][2] for q in range(4)); s = int(5 <= j.month <= 10); d = int(j.year >= 2006); h = HH.index(t[k].hour); S[d, s, h] += p; n[d, s, h] += 1
    Path("km").mkdir(exist_ok=True); np.savez_compressed(f"km/km_{int(part):02d}.npz", S=S.astype(np.float32), n=n); print("OUT part", part, "times", len(T), n.sum((0,)).tolist())



def diag():
    """After the result: why is winter at Asosan too low? Present weather, period, wind and temperature (post hoc, docs/REALFOG2_RESULTS.md)."""
    import joblib
    D, g = table(); M = joblib.load(glob.glob("f2/**/models.joblib", recursive=True)[0]); c = pd.read_pickle(glob.glob("ch/**/hill.pkl", recursive=True)[0]); c["s"] = c.s.astype(str).str[:5] + "099999"; num = lambda v: pd.to_numeric(v.str.split(",").str[0], errors="coerce"); c["ww"] = num(c.MW1) if "MW1" in c else np.nan; c["aw"] = num(c.AW1) if "AW1" in c else np.nan; q = pd.read_pickle(glob.glob("jp/**/obs.pkl", recursive=True)[0]); q["s"] = q.s.astype(str); q["ww"], q["aw"] = pd.to_numeric(q.ww, errors="coerce"), pd.to_numeric(q.aw, errors="coerce"); W = pd.concat([c[["s", "t", "ww", "aw"]], q[["s", "t", "ww", "aw"]]]); W["s"] = W.s.str[:5] + "099999"; W["t"] = W.t.astype("datetime64[ns]"); W["k"] = W.ww.isna().astype(int) + W.aw.isna(); W = W.sort_values("k").drop_duplicates(["s", "t"]); D["k5"] = D.s.str[:5] + "099999"
    for s, n in (("47821", "Asosan"), ("47818", "Unzendake"), ("47690", "Nikko")):
        x = D[(D.set == "old") & D.s.str.startswith(s)].merge(W[["s", "t", "ww", "aw"]].rename(columns={"s": "k5"}), on=["k5", "t"], how="left"); x["p"] = ens(M, x); snow = x.ww.between(70, 79) | x.ww.between(83, 88) | x.ww.isin([36, 37, 38, 39]) | x.aw.between(70, 78) | x.aw.between(85, 87); fogc = x.ww.between(40, 49) | x.aw.between(30, 35) | x.aw.isin([10, 20]) ; rain = x.ww.between(50, 69) | x.ww.between(80, 82) | x.aw.between(50, 68) | x.aw.between(80, 84) | x.aw.between(40, 48); x["g"] = np.select([snow, fogc, rain, x.ww.isna() & x.aw.isna()], ["snow", "fog code", "rain", "no code"], "other"); x["per"] = np.where(x.t.dt.year < 2000, "1991-99", "2000-"); f = x[x.fog == 1]; print("OUT", n, "hours below 1 km by weather code, cold", f[~f.warm].g.value_counts(normalize=True).round(2).to_dict(), "warm", f[f.warm].g.value_counts(normalize=True).round(2).to_dict()); print("OUT", n, "by period", x.groupby(["per", "warm"])[["fog", "p"]].mean().round(3).to_dict("index")); y = x[x.g != "snow"]; print("OUT", n, "without snow hours", y.groupby("warm")[["fog", "p"]].mean().round(3).to_dict("index"), "share of snow hours in cold %.3f" % (x[~x.warm].g == "snow").mean()); z = x.assign(f2=((x.fog == 1) & (x.g != "snow")).astype(int)); print("OUT", n, "fog without snow counted as fog", z.groupby("warm")[["f2", "p"]].mean().round(3).to_dict("index")); w = x[~x.warm]; print("OUT", n, "cold by wind speed (ERA5 10 m)", w.groupby(pd.cut(w.ws, [0, 2, 4, 6, 20]))[["fog", "p"]].agg("mean").round(3).assign(n=w.groupby(pd.cut(w.ws, [0, 2, 4, 6, 20])).size()).to_string().replace("\n", " | ")); print("OUT", n, "cold by cloud base minus station (km)", w.groupby(pd.cut(w.lclz, [-3, -1, -.6, -.3, 0, .3, 3]))[["fog", "p"]].mean().round(3).to_string().replace("\n", " | "))



def kymerge():
    """The trial map: shares by half-year and hour, checks, table by elevation, picture."""
    import os
    NAME, LAB, VM = os.environ.get("RF_NAME", "kyushu_real_fog_trial"), os.environ.get("RF_LABEL", "real fog"), float(os.environ.get("RF_MAX", 40)); import rasterio as rio, slope_japan as sj, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from rasterio.transform import from_origin
    from scipy.stats import spearmanr
    G = pd.read_pickle(glob.glob("k2/**/pix.pkl", recursive=True)[0]); F = sorted(glob.glob("km/**/km_*.npz", recursive=True)); L = [np.load(f) for f in F]; S, n = sum(x["S"].astype(float) for x in L), sum(x["n"] for x in L); print("OUT parts", len(F), "times by half-year and hour", n.sum(0).tolist()); P = S.sum(0) / n.sum(0)[..., None]; H = S / n[..., None]; JST = [9, 12, 15, 21, 3]; m5, day = P.mean(1), P[:, :3].mean(1)
    for k, nm in ((0, "cold"), (1, "warm")): d = H[1, k].mean(0) - H[0, k].mean(0); print("OUT", nm, "1991-2005 against 2006-2020: r %.3f, mean change %+.4f, largest %+.3f %+.3f" % (np.corrcoef(H[0, k].mean(0), H[1, k].mean(0))[0, 1], d.mean(), d.min(), d.max()))
    for nm, la, lo, e in (("Asosan", 32.88, 131.073, 1143), ("Unzendake", 32.737, 130.262, 678)): d = np.hypot((G.la - la) * 111.2, (G.lo - lo) * 93.5); k = np.flatnonzero(d <= 1.5); k = k[np.argmin(abs(G.z.to_numpy()[k] - e))]; print("OUT map at", nm, "cell elevation %.0f" % G.z[k], "cold by hour", dict(zip(JST, P[0, :, k].round(3))), "warm", dict(zip(JST, P[1, :, k].round(3))))
    b = pd.cut(G.z, [-10, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 2000]); T = pd.DataFrame(dict(z=b, cold=m5[0], warm=m5[1], cold_day=day[0], warm_day=day[1], warm3=P[1, 4])); print("OUT by elevation"); print(T.groupby("z").agg(["mean"]).round(3).assign(n=T.groupby("z").size()).to_string()); print("OUT warm: spread (5-95 %) at one elevation band"); print(T.groupby("z").warm.quantile([.05, .5, .95]).unstack().round(3).to_string()); R = {"Yakushima": (30.2, 30.48, 130.35, 130.72), "Kirishima": (31.8, 32.0, 130.75, 131.0), "Aso-Kuju": (32.75, 33.2, 130.95, 131.4), "Unzen": (32.68, 32.85, 130.15, 130.4), "Kyushu mountains": (32.1, 32.75, 130.9, 131.4), "Sobo-Okue": (32.6, 32.95, 131.25, 131.65), "Hiko": (33.4, 33.6, 130.8, 131.0), "Sefuri": (33.35, 33.5, 130.2, 130.5), "Tara": (32.9, 33.05, 130.0, 130.2)}
    for nm, (s0, n0, w0, e0) in R.items(): k = (G.la.between(s0, n0) & G.lo.between(w0, e0) & (G.z >= 300)).to_numpy(); h = k & (G.z >= G.z[k].max() - 200).to_numpy(); print("OUT", nm, "pixels", int(k.sum()), "top %.0f m" % G.z[k].max(), "top 200 m: cold %.3f warm %.3f; warm by hour" % (m5[0][h].mean(), m5[1][h].mean()), dict(zip(JST, P[1][:, h].mean(1).round(3))), "| rank r with elevation %.2f" % spearmanr(G.z[k], m5[1][k])[0])
    r0, r1, c0, c1 = G.i.min(), G.i.max() + 1, G.j.min(), G.j.max() + 1; tr = from_origin(sj.lonc(c0) - sj.D / 2, sj.latc(r0) + sj.D / 2, sj.D, sj.D); Path("out").mkdir(exist_ok=True); ext = (sj.lonc(c0) - sj.D / 2, sj.lonc(c1 - 1) + sj.D / 2, sj.latc(r1 - 1) - sj.D / 2, sj.latc(r0) + sj.D / 2)
    def grid(v): o = np.full((r1 - r0, c1 - c0), np.nan, np.float32); o[G.i - r0, G.j - c0] = v; return o
    for k, nm in ((0, "nov-apr"), (1, "may-oct")):
        with rio.open(f"out/{NAME}_{nm}_500m.tif", "w", driver="GTiff", width=c1 - c0, height=r1 - r0, count=6, dtype="float32", crs="EPSG:4326", transform=tr, nodata=np.nan, compress="deflate") as f:
            for q, (v, t) in enumerate([(m5[k], "mean of the five hours"), *((P[k, h], f"{JST[h]:02d} JST") for h in (4, 0, 1, 2, 3))], 1): f.write(grid(v), q); f.set_band_description(q, t)
    np.savez_compressed("out/trial.npz", P=P.astype(np.float32), H=H.mean(2).astype(np.float32), **{c: G[c].to_numpy() for c in ("i", "j", "z")})
    f, ax = plt.subplots(1, 3, figsize=(13.5, 6.6), dpi=130, constrained_layout=True)
    for x, v, t in ((ax[0], m5[1], "May-Oct"), (ax[1], m5[0], "Nov-Apr"), (ax[2], P[1, 4], "May-Oct, 3 a.m.")): im = x.imshow(grid(v * 100), extent=ext, cmap="Blues", vmin=0, vmax=VM, aspect=1 / np.cos(np.radians(32.3)), interpolation="nearest"); x.set_title(t, loc="left", fontsize=12); x.set_facecolor("#e9e9e6"); x.tick_params(labelsize=8, color="#999", labelcolor="#555"); [q.set_visible(False) for q in x.spines.values()]
    cb = f.colorbar(im, ax=ax, shrink=.6, pad=.01); cb.set_label(f"Share of hours with {LAB} (%)", fontsize=10); cb.outline.set_visible(False); f.suptitle(f"Kyushu: {LAB}, 1991-2020, TRIAL", x=.01, ha="left", fontsize=13); f.savefig(f"out/{NAME}.png")



def cams3():
    """The third-stage models on the summits seen by the cameras, 21-28 December 2026, as far as ERA5 reaches (preliminary; the final check uses new days)."""
    import joblib, camera as cm, contact_camera as cc, realfog
    from sklearn.metrics import roc_auc_score as auc
    g = pd.read_pickle(glob.glob("cs/**/st.pkl", recursive=True)[0]); L = [np.load(f) for f in sorted(glob.glob("rc/**/x_*.npz", recursive=True))]; X = {k: np.concatenate([x[k] for x in L]) for k in L[0].files if k.startswith("e_") or k == "t"}; z = g.e.to_numpy(); f = era(X, z[None]); n = len(X["t"]); D = pd.DataFrame({k: np.broadcast_to(v, (n, len(g))).ravel().astype(float) for k, v in f.items()}); D["t"] = np.repeat(X["t"].astype("datetime64[ns]"), len(g)); D["m"] = np.tile(g.name, n); D["elev"] = np.tile(z / 1000, n); D["above"] = np.tile((g.e - g.zm) / 1000, n); D["pos"] = np.tile((g.e - g.zlo) / (g.zhi - g.zlo), n); sec, gx, gy = realfog.sector(g); ix = np.tile(np.arange(len(g)), n); D["lift"], D["rise"] = wind(D.u.to_numpy(), D.v.to_numpy(), sec[ix], gx[ix], gy[ix], z[ix]); K = cm.table(); K["t"] = (pd.to_datetime([f"2026-12-{q:02d}" for q in K.day]) + pd.to_timedelta(K.hour - 9, unit="h")).astype("datetime64[ns]"); W = K[K.state < 9].merge(D, on=["m", "t"], how="left"); W = W[W[COL["ET"]].notna().all(axis=1)].copy(); M = joblib.load(glob.glob("f2/**/models.joblib", recursive=True)[0]); W["p"] = ens(M, W); y = (W.state > 0).astype(int).to_numpy(); h = W.assign(y=y).groupby("m").agg(n=("y", "size"), y=("y", "mean"), full=("state", lambda v: (v == 2).mean()), p=("p", "mean")); print("OUT cams3 hours", len(W), "days", sorted(W.day.unique().tolist()), "AUC %.3f" % auc(y, W.p), "low cloud class %.3f" % auc(y, (W.sat == 1) * 1.), "mean %.3f against %.3f in cloud, %.3f fully hidden" % (W.p.mean(), y.mean(), (W.state == 2).mean()), "mountains rank r %.2f" % h.y.corr(h.p, method="spearman"), "kappa at .3 %.2f" % cc.kap(y, (W.p >= .3).to_numpy())); print(h.round(2).to_string()); print("OUT by day", W.assign(y=y).groupby("day")[["y", "p"]].mean().round(2).to_dict("index"))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; dict(fit=fit, pix=pix, kymap=kymap, diag=diag, kymerge=kymerge, cams3=cams3)[c](*a)
