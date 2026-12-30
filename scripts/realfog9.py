"""Real fog, ninth stage: near-surface weather of the 5 km JMA model on top of the ERA5 model (docs/REALFOG9_PLAN.md)."""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
SITE = {60: ("Yakushima", 331, 1200), 58: ("Aso", 356, 4000), 59: ("Kirishima", 111, 1500), 101: ("Kuju", 143, 2000), 68: ("Daisen", 305, 1900), 93: ("Hotaka", 10, 2800), 80: ("Bandai", 178, 7800), 74: ("Rausu", 331, 8000)}
YEARS = {60: (2024, 2026), 58: (2023, 2026), 59: (2023, 2026), 101: (2015, 2018), 68: (2024, 2026), 93: (2023, 2025), 80: (2024, 2026), 74: (2023, 2025)}
VAR = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "surface_pressure", "precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation"]


def centre(no, P):
    la, lo_ = P[no]; _, a, d = SITE[no]; return la + d * np.cos(np.radians(a)) / 111200, lo_ + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(la)))


def fetch():
    """MSM hourly at the middle of the eight slopes and the four cells around it."""
    import cloudline as c, msm
    L = []
    for no in SITE:
        la, lo_ = centre(no, c.POS)
        for y in range(max(YEARS[no][0], 2016), YEARS[no][1] + 1):
            p = [(la, lo_), (la + .05, lo_), (la - .05, lo_), (la, lo_ + .0625), (la, lo_ - .0625)]; j = msm.call([a for a, _ in p], [b for _, b in p], f"{y}-01-01", f"{y}-12-31" if y < 2026 else "2026-12-29", VAR)
            if j is None: print("OUT failed", no, y); continue
            for k, q in enumerate(j): h = q["hourly"]; L.append(pd.DataFrame({**{v: np.array(h[v], float) for v in VAR}, "t": pd.to_datetime(h["time"]), "no": no, "k": k, "zs": q.get("elevation")}))
            print("OUT", SITE[no][0], y, "cells", len({(round(q["latitude"], 3), round(q["longitude"], 3)) for q in j}), "model elevation", [round(float(q["elevation"])) for q in j], "filled %.3f" % L[-1].temperature_2m.notna().mean(), flush=True); time.sleep(20)
    Path("ms").mkdir(exist_ok=True); D = pd.concat(L, ignore_index=True); D[VAR] = D[VAR].astype(np.float32); D.to_pickle("ms/msm.pkl"); print("OUT rows", len(D))


def fetch2(part="all"):
    """The same through the open bucket (May 2023 on, all of Japan in 114-hour chunks); the interface only for the months before, in short requests."""
    import cloudline as c, msm
    from concurrent.futures import ThreadPoolExecutor
    P = {n: centre(n, c.POS) for n in SITE}; Z = msm.chunk("static/HSURF.om", None); ij = {n: (int(round((a - 22.4) / .05)), int(round((b - 120) / .0625))) for n, (a, b) in P.items()}; print("OUT cells", {SITE[n][0]: (round(22.4 + i * .05 - P[n][0], 3), round(120 + j * .0625 - P[n][1], 3), float(Z[i, j])) for n, (i, j) in ij.items()})
    def one(k):
        A = {v: msm.chunk(v, k) for v in msm.BV}; t = pd.Timestamp(k * 114 * 3600, unit="s") + pd.to_timedelta(np.arange(114), unit="h"); return pd.concat([pd.DataFrame({**{v: A[v][i, j] for v in msm.BV}, "t": t, "no": n, "zs": float(Z[i, j])}) for n, (i, j) in ij.items()])
    with ThreadPoolExecutor(6) as ex: L = list(ex.map(one, range(4103, 4384) if part != "api" else range(4103, 4105)))
    D = pd.concat(L, ignore_index=True); T = D.temperature_2m; g = np.log((D.relative_humidity_2m / 100).clip(.01, 1)) + 17.625 * T / (243.04 + T); D["dew_point_2m"] = 243.04 * g / (17.625 - g); D["wind_speed_10m"] = np.hypot(D.wind_u_component_10m, D.wind_v_component_10m); D["k"] = 0; print("OUT bucket", len(D), str(D.t.min()), str(D.t.max()), "missing %.4f" % D.temperature_2m.isna().mean(), flush=True); W = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m"]; E = []
    if part == "bucket": Path("ms").mkdir(exist_ok=True); D[["t", "no", "k", "zs", *W]].to_pickle("ms/bucket.pkl"); return
    for no, a, b in ((101, "2016-01-01", "2018-12-31"), (58, "2023-01-01", "2023-05-20"), (59, "2023-01-01", "2023-05-20")):
        for s in pd.date_range(a, b, freq="MS"):
            e = min(s + pd.offsets.MonthEnd(0), pd.Timestamp(b)); t0 = time.time(); j = msm.call(*P[no], str(s)[:10], str(e)[:10], W)
            if j is None: print("OUT failed", no, s, flush=True); continue
            h = j[0]["hourly"]; E.append(pd.DataFrame({**{v: np.array(h[v], float) for v in W}, "t": pd.to_datetime(h["time"]), "no": no, "k": 0, "zs": float(j[0]["elevation"])})); print("OUT", SITE[no][0], str(s)[:7], "grid", round(j[0]["latitude"], 3), round(j[0]["longitude"], 3), j[0]["elevation"], "filled %.2f" % E[-1].temperature_2m.notna().mean(), "%.0f s" % (time.time() - t0), flush=True); time.sleep(2)
    if part == "api": Path("ms").mkdir(exist_ok=True); pd.concat(E).to_pickle("ms/api.pkl"); print("OUT api rows", sum(map(len, E))); return
    E = pd.concat(E); q = D.merge(E, on=["no", "t"], suffixes=("", "_api")); print("OUT both sources", len(q), {v: ("r %.3f" % q[v].corr(q[v + "_api"]), "difference %.2f" % (q[v] - q[v + "_api"]).mean()) for v in W}); D = pd.concat([D, E.merge(D[["no", "t"]], on=["no", "t"], how="left", indicator=True).query("_merge=='left_only'").drop(columns="_merge")], ignore_index=True)[["t", "no", "k", "zs", *W]]; Path("ms").mkdir(exist_ok=True); D.to_pickle("ms/msm.pkl"); print("OUT rows", len(D), D.groupby("no").t.agg(["min", "max", "size"]).to_string())


NAME = {60: "Yakushima", 58: "Aso", 59: "Kirishima", 101: "Kuju", 68: "Daisen"}
X0, XB = ["L0"], ["L0", "z", "low", "base", "rh", "rain", "wind", "sun", "sea"]


def sun(t, la, lo_):
    """Sine of the sun's height; t in UTC."""
    t = pd.DatetimeIndex(t); d = np.radians(-23.44) * np.cos(2 * np.pi * (t.dayofyear + 10) / 365.25); h = np.radians((t.hour + t.minute / 60 - 12) * 15 + lo_); return np.sin(np.radians(la)) * np.sin(d) + np.cos(np.radians(la)) * np.cos(d) * np.cos(h)


def join(D, S):
    """Photograph rows (cam, t0 in JST, h, p0) with the MSM values of the nearest cell."""
    import cloudline as c, realfog8 as r8
    P = {n: centre(n, c.POS) for n in sorted(D.cam.unique())}; q = S[S.k == 0].rename(columns={"no": "cam"}); q = q.assign(t0=q.t + pd.Timedelta("9h")).drop(columns=["t", "k"]); M = D.merge(q, on=["cam", "t0"]); M = M[M.temperature_2m.notna() & M.cloud_cover_low.notna()].copy(); sh = dict(zip(P, r8.sea([v[0] for v in P.values()], [v[1] for v in P.values()]))); la, lo_ = M.cam.map({n: v[0] for n, v in P.items()}).to_numpy(), M.cam.map({n: v[1] for n, v in P.items()}).to_numpy()
    M["L0"], M["z"], M["low"], M["base"], M["rh"], M["rain"], M["wind"], M["sun"], M["sea"] = lo(M.p0), M.h / 1000, M.cloud_cover_low / 100, np.clip((M.zs + 125 * (M.temperature_2m - M.dew_point_2m).clip(lower=0) - M.h) / 1000, -2, 3), M.relative_humidity_2m / 100, np.log1p(M.precipitation.clip(lower=0)), M.wind_speed_10m / 10, sun(M.t0 - pd.Timedelta("9h"), la, lo_), M.cam.map(sh); print("OUT sea share", {int(n): round(float(v), 2) for n, v in sh.items()}, "rows with weather", len(M), "of", len(D), "missing", M[XB].isna().sum().to_dict()); return M.dropna(subset=XB)


def fit(M, kind):
    """Hidden photographs count as fog with the weight r(d); every mountain has the same total weight."""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    w = (1 / M.groupby("cam").h.transform("size")).to_numpy(); w = w / w.mean(); r = M.seen.to_numpy(float); A = pd.concat([M, M]); y = np.r_[np.ones(len(M)), np.zeros(len(M))]; w = np.r_[w * r, w * (1 - r)]; k = w > 0; A, y, w = A[k], y[k], w[k]
    if kind == "A": m = LogisticRegression(C=1e3, max_iter=2000).fit(A[X0], y, w); return lambda D: m.predict_proba(D[X0])[:, 1]
    if kind == "B": m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(A[XB], y, logisticregression__sample_weight=w); f = lambda D: m.predict_proba(D[XB])[:, 1]; f.coef = dict(zip(XB, m[-1].coef_[0].round(2))); return f  # noqa: E731
    if kind == "C": m = H(max_depth=3, max_iter=200, learning_rate=.05, min_samples_leaf=500, random_state=1).fit(A[XB], y, w); return lambda D: m.predict_proba(D[XB])[:, 1]
    a, b = fit(M, "B"), fit(M, "C"); return lambda D: (a(D) + b(D)) / 2


def score(M, k):
    """Level, afternoon change, gradient, AUC, log loss of column k at each mountain."""
    import cloudline as c
    from sklearn.metrics import roc_auc_score as auc
    o = {}
    for n, g in M.groupby("cam"):
        s = c.shape(g.assign(hid=g.seen, fog=g[k])); q = g[g.t0.dt.month.between(5, 10)].groupby(g.t0.dt.hour)[["seen", k]].mean() * 100; p = np.clip(g[k], 1e-4, 1 - 1e-4); o[NAME[n]] = dict(top=s["hid_top"], topM=s["fog_top"], mid=s["hid_mid"], midM=s["fog_mid"], pm=q.seen[15] - q.seen[9], pmM=q[k][15] - q[k][9], ratio=s["fog_slope"] / s["hid_slope"], auc=auc(g.hid, g[k]), loss=float(-(g.seen * np.log(p) + (1 - g.seen) * np.log(1 - p)).mean()))
    return pd.DataFrame(o).T


def gates(Q):
    e = np.r_[(Q.topM - Q.top).abs(), (Q.midM - Q.mid).abs()]; return dict(level=round(float(e.mean()), 1), yakushima=round(float(max(abs(Q.topM - Q.top)["Yakushima"], abs(Q.midM - Q.mid)["Yakushima"])), 1), afternoon=round(float((Q.pmM - Q.pm).abs().mean()), 1), ratios=int(Q.ratio.between(.67, 1.5).sum()), daisen=round(float(Q.ratio["Daisen"]), 2), auc=round(float(Q.auc.mean()), 3), loss=round(float(Q.loss.mean()), 4))


def table():
    """The five mountains read automatically, with p0 (no level correction) and v1.1."""
    import cloudline as c
    from realfog6 import ramp
    R = [c.ratio("47821099999", range(2005, 2015)), c.ratio("47818099999", range(2013, 2023)), c.ratio("47690099999", range(2013, 2023))]; K = pd.read_pickle(G1("co2/**/matched2.pkl")); K["v11"] = K.fog; K["p0"] = si(lo(K.fog) - ramp(K.zm.to_numpy(float), "c")); D = pd.read_pickle(G1("dai/**/daisen.pkl")).assign(cam=68); M = pd.concat([K, D])[["cam", "pid", "t", "t0", "h", "d", "hid", "v11", "p0"]].reset_index(drop=True); w = M.t0.dt.month.between(5, 10).to_numpy(); d = M.d.to_numpy(float); M["seen"] = M.hid * np.where(M.cam == 68, np.mean([f(d, w) for f in R], 0), R[0](d, w)); return M


def train():
    """Leave one mountain out for the four fixed candidates."""
    M = join(table(), pd.read_pickle(G1("ms/**/msm.pkl"))); print("OUT photographs", M.groupby("cam").t.nunique().to_dict())
    for k in "ABCD":
        M[k] = 0.
        for n in M.cam.unique(): f = fit(M[M.cam != n], k); M.loc[M.cam == n, k] = f(M[M.cam == n])
    for k in ("v11", "p0", *"ABCD"): Q = score(M, k); print("OUT", k, gates(Q)); print(Q.round(2).to_string())
    print("OUT weights B, all mountains", fit(M, "B").coef); print("OUT MSM means by hour, May-Oct", {NAME[n]: g.groupby(g.t0.dt.hour)[["low", "base", "rh", "p0", "seen"]].mean().round(2).to_dict("index") for n, g in M[M.t0.dt.month.between(5, 10)].groupby("cam")}); Path("r9").mkdir(exist_ok=True); M.to_pickle("r9/train.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
