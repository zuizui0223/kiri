"""Real fog, fourth stage: fog without rain, and the 500 m brightness of the satellite for slopes of the same height (docs/REALFOG4_PLAN.md). prep | dry | day | clear | daymap YEAR PART N | daymerge"""
import sys, glob, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
import realfog_fit as rf, realfog_fit2 as r2
SAT = ["e3", "e15", "sd", "ice", "top", "notop"]; KY = r2.KY; G1 = lambda p: glob.glob(p, recursive=True)[0]  # noqa: E731
ns = lambda t: pd.DatetimeIndex(pd.to_datetime(t, format="ISO8601", utc=True)).tz_localize(None).astype("datetime64[ns]")  # noqa: E731


# ---------------------------------------------------------------- truth
def prep():
    """Elevation of the 15 x 15 satellite pixels around each station, and snow and rain codes of all reports (Taiwan: hourly rain)."""
    import rasterio as rio, requests, slope_japan as sj, stewartia_species as ss
    from rasterio.windows import from_bounds
    from mountain_truth import CODIS, codis_block, _val
    from realfog import TW
    g = pd.read_pickle(G1("ps/**/st.pkl")); Z = np.full((len(g), 15, 15), np.nan)
    for n, r in enumerate(g.itertuples()):
        R0, C0 = sj.nav(r.lat, r.lon, r.e); i0, j0 = int(np.round((R0 + .5) * 4 - .5)), int(np.round((C0 + .5) * 4 - .5)); d = .07; k = np.cos(np.radians(r.lat)); L = []
        for la in {int(np.floor(r.lat - d)), int(np.floor(r.lat + d))}:
            for lo in {int(np.floor(r.lon - d / k)), int(np.floor(r.lon + d / k))}:
                try:
                    with rio.open(ss.glo90(lo, la)) as f: w = from_bounds(max(r.lon - d / k, lo), max(r.lat - d, la), min(r.lon + d / k, lo + 1), min(r.lat + d, la + 1), f.transform); z = f.read(1, window=w); tr = f.window_transform(w)
                except Exception: continue  # noqa: BLE001
                i, j = np.indices(z.shape); L.append(np.stack([z.ravel(), tr.f + (i.ravel() + .5) * tr.e, tr.c + (j.ravel() + .5) * tr.a]))
        z, y, x = np.concatenate(L, 1); R, C = sj.nav(y, x, z); a, b = np.round((R + .5) * 4 - .5).astype(int) - i0 + 7, np.round((C + .5) * 4 - .5).astype(int) - j0 + 7; m = (a >= 0) & (a < 15) & (b >= 0) & (b < 15); s, c = np.zeros((15, 15)), np.zeros((15, 15)); np.add.at(s, (a[m], b[m]), z[m]); np.add.at(c, (a[m], b[m]), 1); Z[n] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    Path("p4").mkdir(exist_ok=True); np.savez("p4/patch.npz", s=g.s.to_numpy().astype(str), z=Z); print("OUT patches", len(g), "centre minus station elevation, quantiles", np.nanquantile(Z[:, 7, 7] - g.e, [.05, .5, .95]).round(0), "empty pixels %.3f" % np.isnan(Z).mean())
    o = [pd.read_pickle(f)[["s", "t", "ww", "aw"]] for p in ("rf", "jp") for f in glob.glob(p + "/**/obs.pkl", recursive=True)]; c = pd.read_pickle(G1("ch/**/hill.pkl")); num = lambda v: v.str.split(",").str[0]; c = pd.DataFrame(dict(s=c.s.astype(str).str[:5] + "099999", t=c.t, ww=num(c.MW1) if "MW1" in c else None, aw=num(c.AW1) if "AW1" in c else None)); W = pd.concat([*o, c]); W["s"] = W.s.astype(str); W["t"] = W.t.astype("datetime64[ns]"); a, b = pd.to_numeric(W.ww, errors="coerce"), pd.to_numeric(W.aw, errors="coerce"); W["snow"] = a.isin([36, 37, 38, 39]) | a.between(70, 79) | a.between(83, 88) | b.between(70, 78) | b.between(85, 87); W["wet"] = a.between(50, 69) | a.between(80, 82) | a.between(91, 99) | b.between(40, 68) | b.between(80, 84) | b.between(90, 96); W = W.groupby(["s", "t"])[["snow", "wet"]].any().reset_index()
    def month(q):
        s, p = q; ses = requests.Session(); ses.headers.update({"Referer": CODIS + "/StationData", "Origin": CODIS}); return [dict(s=s, t0=v.get("DataTime"), r=_val(v, "Precipitation", "Accumulation")) for v in codis_block(ses, s, p.year, p.month, 1)]
    with ThreadPoolExecutor(3) as ex: T = pd.DataFrame([v for x in ex.map(month, [(s, p) for s in TW for p in pd.period_range("2023-08", "2025-08", freq="M")]) for v in x])
    T = pd.DataFrame(dict(s=T.s, t=(pd.to_datetime(T.t0) - pd.Timedelta("8h")).astype("datetime64[ns]"), snow=False, wet=pd.to_numeric(T.r, errors="coerce") > 0)); print("OUT Taiwan rain hours %.3f of %d" % (T.wet.mean(), len(T))); W = pd.concat([W, T], ignore_index=True).drop_duplicates(["s", "t"]); W.to_pickle("p4/wx.pkl"); print("OUT reports", len(W), "snow %.3f wet %.3f" % (W.snow.mean(), W.wet.mean()))


def wx(D): W = pd.read_pickle(G1("p4/**/wx.pkl")); D = D.drop(columns=["snow", "wet"], errors="ignore").merge(W, on=["s", "t"], how="left"); D["snow"], D["wet"] = D.snow.fillna(False).astype(bool), D.wet.fillna(False).astype(bool); return D[~D.snow].reset_index(drop=True)


# ---------------------------------------------------------------- A: fog without rain
def dry():
    import joblib
    from sklearn.metrics import roc_auc_score as auc
    D, g = r2.table(); D = wx(D); D["any"] = D.fog; D["fog"] = ((D.vis < 1000) & ~D.wet).astype(int); A = D[(D.set == "train") & ~D.s.isin(KY)].reset_index(drop=True); an = A.groupby("s")["any"].mean(); print("OUT training rows", len(A), "fog %.4f, fog without rain %.4f" % (A["any"].mean(), A.fog.mean())); grp = A.s.replace("466930", "466910").to_numpy(); p = np.zeros(len(A)); keep = {}
    for s in np.unique(grp): te = grp == s; M = r2.train(A[~te]); p[te] = r2.ens(M, A[te]); keep[s] = M if s.startswith("47") else None
    F = list(an.index[an >= .03]); r, a, q = rf.score(A, p, F); nm = g.set_index("s").name; print("OUT A1", {k: round(float(v), 3) for k, v in r.items()}, "foggy stations", len(F)); q = q.reset_index(); q["name"] = q.s.map(nm); q["rainshare"] = q.s.map(A[A["any"] == 1].groupby("s").wet.mean()); print(q[q.s.isin(F)].round(3).to_string()); a1 = r["auc"] >= .85 and r["r_fog"] >= .8 and r["mae"] <= .05; M = r2.train(A); Path("f4").mkdir(exist_ok=True); joblib.dump(M, "f4/dry.joblib"); O = D[D.set == "old"]; ok = {}
    for s in (*KY, "47690099999", "47622099999"):
        x = O[O.s == s].copy(); x["p"] = r2.ens(keep.get(s) or M, x); v = x.groupby("warm")[["fog", "p"]].mean(); m = x.groupby("mon")[["fog", "p"]].mean(); au = auc(x.fog, x.p); print("OUT DRY", nm[s], "hours", len(x), "AUC %.3f" % au, "cold obs %.3f pred %.3f, warm obs %.3f pred %.3f" % (v.fog[False], v.p[False], v.fog[True], v.p[True]), "months r %.2f" % m.fog.corr(m.p), "| share of all fog with rain: cold %.2f warm %.2f" % tuple(x[x["any"] == 1].groupby("warm").wet.mean()), "| by hour JST", x.groupby("jst")[["fog", "p"]].mean().round(3).to_dict("index")); ok[s] = bool((abs(v.p - v.fog) <= .03).all() and au >= .8)
    print("OUT GATES A1", bool(a1), "A2", ok[KY[0]], ok[KY[1]])


# ---------------------------------------------------------------- B: daytime fog with the brightness
def stationsat(X, g):
    """Brightness in the way of the stored Kyushu codes, at the station and at the nearest pixel in height 2-3 km away."""
    t = pd.DatetimeIndex(X["t"]); mu = np.maximum(X["mu"], .15); r = np.clip(X["B03"] / 100 / mu[..., None, None], 0, 1.25); b3 = np.nanmean(r[:, :, 5:10, 5:10], (2, 3)); b5 = X["B05"][:, :, 2, 2] / 100 / mu; nd = (b3 - b5) / np.maximum(b3 + b5, 1e-3); ice = (b3 > .15) & ((nd > .4) | ((nd > .2) & (b3 < .45))); q = np.where(ice[..., None, None], np.nan, r).astype(np.float32); ex = q - rf.clear(q, t, .12); H = X["CldTopHght"][:, :, 1:4, 1:4]; H = np.where((H > 0) & (H < 12750), H, np.nan); top = np.nanmedian(H, (2, 3)); z = g.e.to_numpy()[None]; f = dict(ice=ice.astype(float), notop=np.isnan(top).astype(float), top=np.clip(np.nan_to_num((top - z) / 1000, nan=-1.5), -1.5, 8)); P = np.load(G1("p4/**/patch.npz")); Z = P["z"][pd.Series(np.arange(len(P["s"])), index=P["s"]).reindex(g.s).to_numpy()]; I = []
    y, x = np.mgrid[-7:8, -7:8]; km = np.hypot(y * .66, x * .6); can = (km >= 2) & (km <= 3.05) & (abs(y) <= 6) & (abs(x) <= 6)
    for n in range(len(g)): d = np.where(can, abs(Z[n] - Z[n][7, 7]), np.nan); I.append((7, 7) if not np.isfinite(d).any() or np.nanmin(d) > 100 else tuple(np.unravel_index(np.nanargmin(d), d.shape)))
    def at(c): o = np.stack([ex[:, n, c[n][0] - 1:c[n][0] + 2, c[n][1] - 1:c[n][1] + 2].reshape(len(t), -1) for n in range(len(g))], 1); s = np.stack([np.nanstd(ex[:, n, max(c[n][0] - 3, 0):c[n][0] + 4, max(c[n][1] - 3, 0):c[n][1] + 4].reshape(len(t), -1), axis=1) for n in range(len(g))], 1); return np.nan_to_num(np.nanmean(o, 2)), np.nan_to_num(s)
    f["e3"], f["sd"] = at([(7, 7)] * len(g)); f["e3n"], f["sdn"] = at(I); f["e15"] = np.nan_to_num(np.nanmean(ex, (2, 3))); has = np.array([i != (7, 7) for i in I]); f["has"] = np.broadcast_to(has, f["e3"].shape); f["dz"] = np.broadcast_to([Z[n][i] - Z[n][7, 7] for n, i in enumerate(I)], f["e3"].shape); D = pd.DataFrame({k: np.asarray(v, float).ravel() for k, v in f.items()}); D["t"] = np.repeat(t.astype("datetime64[ns]"), len(g)); D["s"] = np.tile(g.s.to_numpy().astype(str), len(t)); return D


def pix():
    """Land pixels of the stored Kyushu arrays: indices, row and column on a local grid, terrain is in k2/pix.pkl for the map box."""
    import incloud as ic
    q, k, la, lo = ic.pixels(); return q["i"][k].astype(int), q["j"][k].astype(int), la[k], lo[k], q["z"][k].astype(float), k


def tops(year, R, C):
    """Cloud-top height (m, nan = none) as the median of 3 x 3 pixels of 2 km at rows R and columns C, by time."""
    import slope_v12_full as v12, slope_v13 as v13
    r0, r1, c0, c1 = v13.window(v12.geo()); T, O = [], []; r, c = np.round(R).astype(int) - r0, np.round(C).astype(int) - c0
    for f in sorted(glob.glob(f"hh/**/hh_{year}-*.npz", recursive=True)):
        x = np.load(f); t = ns(x["t"]); w = np.flatnonzero(x["ok"] & np.isin(t.hour, (3, 6))); h = x["h"][w]; o = np.stack([h[:, r + a, c + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]).astype(np.float32); o[o == 0] = np.nan; O.append(np.nanmedian(o, 0) * 50); T.append(t[w])
    return T[0].append(T[1:]), np.concatenate(O)


def unzen(g):
    """The satellite variables at Unzendake from the stored Kyushu arrays, 2020-08 to 2026."""
    import incloud as ic, slope_japan as sj
    i, j, la, lo, z, _ = pix(); u = g[g.s == KY[1]].iloc[0]; d = np.hypot((la - u.lat) * 111.2, (lo - u.lon) * 93.6); d[abs(z - u.e) > 120] = 99; c = np.argmin(d); a, b = i - i[c], j - j[c]; w = np.flatnonzero((abs(a) <= 7) & (abs(b) <= 7)); print("OUT Unzendake pixel at %.2f km, %.0f m; land pixels in the 15 x 15 window %d" % (d[c], z[c], len(w))); A, T, S = [], [], []
    for f in sorted(glob.glob("kb/**/kb_*.npz", recursive=True)): x = np.load(f); t = ns(x["t"]); k = np.isin(t.hour, (3, 6)); A.append(x["a"][k][:, w]); T.append(t[k]); S.append(x["s"][k])
    A, S = np.concatenate(A), np.concatenate(S); T = T[0].append(T[1:]); E = ic.excess(A, np.asarray(T.hour), np.asarray((T + pd.Timedelta("9h")).month), S) * .005; n3, n7 = (abs(a[w]) <= 1) & (abs(b[w]) <= 1), (abs(a[w]) <= 3) & (abs(b[w]) <= 3); R, C = sj.nav(la[c], lo[c], z[c]); H = [tops(y, np.array([R]), np.array([C])) for y in range(2020, 2027) if glob.glob(f"hh/**/hh_{y}-*.npz", recursive=True)]; h = pd.Series(np.concatenate([x[1][:, 0] for x in H]), index=np.concatenate([x[0].to_numpy() for x in H])); D = pd.DataFrame(dict(t=T, sat=S, ice=((A[:, n3] == 253).mean(1) >= .5).astype(float), miss=(A[:, n3] == 255).mean(1), e3=np.nan_to_num(np.nanmean(E[:, n3], 1)), e15=np.nan_to_num(np.nanmean(E, 1)), sd=np.nan_to_num(np.nanstd(E[:, n7], 1)))); D.loc[D.ice == 1, ["e3", "e15", "sd"]] = 0; H = h.reindex(D.t).to_numpy(); D["notop"] = np.isnan(H).astype(float); D["top"] = np.clip(np.nan_to_num((H - u.e) / 1000, nan=-1.5), -1.5, 8); D["s"] = KY[1]; return D[(D.miss < .5)].drop_duplicates("t")


def trainS(A, extra):
    w = 1 / A.groupby(["s", A.t.dt.hour]).fog.transform("size").to_numpy(); w *= len(A) / w.sum(); return {(n, k): rf.fitp(k, A[r2.COL[n] + extra].to_numpy(float), w, A.fog.to_numpy(), A[r2.COL[n] + extra].to_numpy(float)[:5])[0] for n, k in r2.MODELS}


def ensS(M, A, extra): return np.mean([m.predict_proba(A[r2.COL[n] + extra].to_numpy(float))[:, 1] for (n, _), m in M.items()], 0)


def day():
    import joblib
    from sklearn.metrics import roc_auc_score as auc
    D, g = r2.table(); D = wx(D); A = D[(D.set == "train") & ~D.s.isin(KY) & D.t.dt.hour.isin([3, 6])].reset_index(drop=True); ps = pd.read_pickle(G1("ps/**/st.pkl")); ps["s"] = ps.s.astype(str); L = [dict(np.load(f)) for f in sorted(glob.glob("rx/**/x_*.npz", recursive=True))]; X = {k: np.concatenate([x[k] for x in L]) for k in ("t", "mu", "B03", "B05", "CldTopHght")}; S = stationsat(X, ps); del L, X; A = A.merge(S, on=["s", "t"]); A = A[A[SAT].notna().all(axis=1)].reset_index(drop=True); print("OUT day rows", len(A), "stations", A.s.nunique()); sw = {"e3": "e3n", "sd": "sdn"}; B = A.copy(); B["e3"], B["sd"] = A.e3n, A.sdn; grp = A.s.replace("466930", "466910").to_numpy(); P = {n: np.zeros(len(A)) for n in ("ET", "own", "swap")}
    for s in np.unique(grp): te = grp == s; P["ET"][te] = ensS(trainS(A[~te], []), A[te], []); P["own"][te] = ensS(trainS(A[~te], SAT), A[te], SAT); P["swap"][te] = ensS(trainS(B[~te], SAT), B[te], SAT)
    fs = A.groupby("s").fog.mean(); F = list(fs.index[fs >= .03]); nm = g.set_index("s").name; y = A.fog.to_numpy(); ll = lambda p: pd.Series(-(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))).groupby(A.s.to_numpy()).mean(); rng = np.random.default_rng(3); LL = {n: ll(p) for n, p in P.items()}
    for n, p in P.items(): r, a, q = rf.score(A, p, F); print("OUT", n, {k: round(float(v), 3) for k, v in r.items()})
    def cmp(a, b, U, tag): d = (LL[a] - LL[b])[U].to_numpy(); q = np.quantile([rng.choice(d, len(d)).mean() for _ in range(5000)], [.025, .975]); print("OUT", tag, a, "minus", b, "log loss %+.4f (%+.4f to %+.4f)" % (d.mean(), *q), "better at", int((d < 0).sum()), "of", len(d)); return bool(q[1] < 0)
    b1 = cmp("own", "ET", list(np.unique(A.s)), "B1"); cmp("own", "ET", F, "   foggy stations"); h = A.groupby("s")[["has", "dz"]].first(); N = [s for s in F if h.has[s] == 1]; b2 = cmp("own", "swap", N, "B2") and len(N) >= 8; print("OUT stations with a neighbour of the same height", len(N)); print(pd.DataFrame(dict(name=nm[N], dz=h.dz[N].round(0), fog=fs[N].round(3), own=LL["own"][N].round(4), swap=LL["swap"][N].round(4), ET=LL["ET"][N].round(4), auc_own=[auc(y[A.s == s], P["own"][A.s == s]) for s in N], auc_swap=[auc(y[A.s == s], P["swap"][A.s == s]) for s in N], r_e=[np.corrcoef(A.e3[A.s == s], A.e3n[A.s == s])[0, 1] for s in N])).round(3).to_string())
    ME, MS = trainS(A, []), trainS(A, SAT); Path("f5").mkdir(exist_ok=True); joblib.dump(dict(ET=ME, ETS=MS), "f5/day.joblib"); U = unzen(g); q = [dict(np.load(f)) for f in sorted(glob.glob("ed/**/st_*.npz", recursive=True))]; n = np.flatnonzero(q[0]["s"] == KY[1])[0]; X = {k: np.concatenate([x[k][:, n] for x in q]) for k in q[0] if k.startswith("e_")}; u = g[g.s == KY[1]].iloc[0]; f = r2.era(X, np.full(len(X["e_t2m"]), float(u.e))); V = pd.DataFrame({k: np.asarray(v, float) for k, v in f.items()}); V["t"] = np.concatenate([x["t"] for x in q]).astype("datetime64[ns]"); V["s"] = KY[1]; V = V.merge(U, on=["s", "t"]); c = pd.read_pickle(G1("ch/**/hill.pkl")); c = c[(c.s.astype(str).str[:5] == "47818") & c.vis.notna() & (c.t.dt.minute == 0)]; c = pd.DataFrame(dict(t=c.t.astype("datetime64[ns]"), vis=c.vis.astype(float))).drop_duplicates("t"); V = V.merge(c, on="t"); V["elev"], V["above"], V["pos"] = u.elev, u.above, u.pos; Q = np.load(G1("p3/**/sec.npz")); ix = np.full(len(V), np.flatnonzero(Q["s"] == KY[1])[0]); V["lift"], V["rise"] = r2.wind(V.u.to_numpy(), V.v.to_numpy(), Q["sec"][ix], Q["gx"][ix], Q["gy"][ix], np.full(len(V), float(u.e))); V = wx(V); V["fog"] = (V.vis < 1000).astype(int); V["warm"] = (V.t + pd.Timedelta("9h")).dt.month.between(5, 10); V["pE"], V["pS"] = ensS(ME, V, []), ensS(MS, V, SAT); v = V.groupby("warm")[["fog", "pE", "pS"]].mean(); aE, aS = auc(V.fog, V.pE), auc(V.fog, V.pS); print("OUT B3 Unzendake", V.t.min(), V.t.max(), "hours", len(V), v.round(3).to_dict("index"), "AUC without satellite %.3f with %.3f" % (aE, aS)); print("OUT    by satellite", V.groupby(["sat", "warm"])[["fog", "pE", "pS"]].mean().round(3).to_dict("index")); b3 = bool((abs(v.pS - v.fog) <= .05).all() and aS >= aE); print("OUT GATES B1", b1, "B2", b2, "B3", b3)


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; globals()[c](*a)
