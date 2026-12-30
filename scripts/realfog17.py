"""Real fog, seventeenth stage: upper air of the 5 km model of JMA at the slopes of Kyushu (docs/REALFOG17_PLAN.md). get | test"""
import glob, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
UP = "https://openmeteo.s3.amazonaws.com/data/jma_msm_upper_level/"; LEV = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500); UV = ("relative_humidity", "temperature", "geopotential_height", "vertical_velocity", "wind_u_component", "wind_v_component"); SURF = ("temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover_low", "wind_u_component_10m", "wind_v_component_10m"); SLOPES = (60, 58, 59, 68); MORE = (93, 80, 74)


def om(url):
    import omfiles, tempfile, os
    for i in range(5):
        try: r = requests.get(url, timeout=120); r.raise_for_status(); break
        except requests.RequestException as e: err = e; time.sleep(4)
    else: print("OUT FAIL", url, str(err)[:80]); return None
    with tempfile.NamedTemporaryFile(suffix=".om", delete=False) as f: f.write(r.content)
    a = np.asarray(omfiles.OmFileReader(f.name)[:], np.float32); os.unlink(f.name); return a


def places():
    """Middle of the photographed slopes and the summits of the volcano cameras."""
    import cloudline as c
    mid = lambda n: (c.POS[n][0] + c.VIEW[n][1] * np.cos(np.radians(c.VIEW[n][0])) / 111200, c.POS[n][1] + c.VIEW[n][1] * np.sin(np.radians(c.VIEW[n][0])) / (111320 * np.cos(np.radians(c.POS[n][0]))))  # noqa: E731
    g = pd.read_pickle(G1("cs/**/st.pkl")); return [(str(n), *mid(n)) for n in (*SLOPES, *MORE)] + [(r.name_, r.lat, r.lon) for r in g.rename(columns={"name": "name_"}).itertuples()]


def get():
    """Profiles every 3 hours at the places (four cells around, bilinear), with the surface values of the 5 km grid."""
    import msm
    P = places(); la, lo = np.array([p[1] for p in P]), np.array([p[2] for p in P]); a = om(UP + "relative_humidity_850hPa/chunk_2060.om"); print("OUT upper grid", a.shape); ny, nx = (253, 241); a = a.reshape(ny, nx, -1); y, x = (la - 22.4) / .1, (lo - 120) / .125; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = (y - i)[:, None], (x - j)[:, None]
    def at(a): a = a.reshape(ny, nx, -1); return a[i, j] * (1 - fy) * (1 - fx) + a[i, j + 1] * (1 - fy) * fx + a[i + 1, j] * fy * (1 - fx) + a[i + 1, j + 1] * fy * fx
    J = [(v, p, k) for k in range(2043, 2083) for v in UV for p in LEV]
    with ThreadPoolExecutor(10) as ex: R = list(ex.map(lambda q: (lambda a: None if a is None else at(a))(om(f"{UP}{q[0]}_{q[1]}hPa/chunk_{q[2]}.om")), J))
    n = 80; X = np.full((40 * n, len(P), len(UV), len(LEV)), np.nan, np.float32)
    for (v, p, k), a in zip(J, R):
        if a is not None: q = a; X[(k - 2043) * n:(k - 2043) * n + q.shape[1], :, UV.index(v), LEV.index(p)] = q.T
    t = pd.Timestamp(2043 * n * 3 * 3600, unit="s") + pd.to_timedelta(np.arange(40 * n) * 3, unit="h"); Z = msm.chunk("static/HSURF.om", None); i, j = np.round((la - 22.4) / .05).astype(int), np.round((lo - 120) / .0625).astype(int); c0, c1 = int(t[0].timestamp() // 3600 // 114), int(t[-1].timestamp() // 3600 // 114); S = np.full((len(t), len(P), len(SURF)), np.nan, np.float32); h0 = np.array([v.timestamp() for v in t]) // 3600
    def sf(k):
        try: return k, {v: msm.chunk(v, k)[i, j] for v in SURF}
        except Exception as e: print("OUT no surface chunk", k, str(e)[:60]); return k, None
    with ThreadPoolExecutor(6) as ex:
        for k, A in ex.map(sf, range(c0, c1 + 1)):
            if A is None: continue
            m = np.flatnonzero(h0 // 114 == k)
            for b, v in enumerate(SURF): S[m, :, b] = A[v][:, (h0[m] - k * 114).astype(int)].T
    ok = np.isfinite(X[:, :, 0, 5]).all(1); Path("m3").mkdir(exist_ok=True); np.savez_compressed("m3/msm3.npz", x=X, t=t.to_numpy(), s=S, zs=Z[i, j], name=np.array([p[0] for p in P])); print("OUT hours", len(t), "with values", int(ok.sum()), str(t[ok][0]), str(t[ok][-1]), "model surface", dict(zip([p[0] for p in P], Z[i, j].round().tolist()))); print("OUT RH missing by level", np.isnan(X[ok][:, :, 0]).mean((0, 1)).round(3).tolist())


def profile(q, b, z):
    """MSM variables at elevation z above place b: humidity there, 300 m below, 500 m above, vertical motion, lifting level above the surface, low cloud, rain, wind. The heights in the files are in tens of metres."""
    Z, RH, W = q["x"][:, b, 2] * 10, q["x"][:, b, 0], q["x"][:, b, 3]; zz = np.asarray(z, float); at = lambda A, v: np.array([np.interp(v, Z[k][o], A[k][o]) if (o := np.isfinite(Z[k]) & np.isfinite(A[k])).sum() > 3 else np.nan for k in range(len(Z))])  # noqa: E731
    s = q["s"][:, b]; T, H = s[:, 0], np.clip(s[:, 1], 1, 100); g = np.log(H / 100) + 17.625 * T / (243.04 + T); Td = 243.04 * g / (17.625 - g); return pd.DataFrame(dict(rh=at(RH, zz), rh_lo=at(RH, zz - 300), rh_hi=at(RH, zz + 500), w=at(W, zz), lclz=np.clip((q["zs"][b] + 125 * (T - Td) - zz) / 1000, -3, 3), low=s[:, 3] / 100, rain=np.log1p(np.nan_to_num(s[:, 2])), wind=np.hypot(s[:, 4], s[:, 5]))).add_prefix("m_")


MF, EF = ["m_rh", "m_rh_lo", "m_rh_hi", "m_w", "m_lclz", "m_low", "m_rain", "m_wind"], ["E_rh", "E_rh_lo", "E_rh_hi", "E_lclz", "E_lcc", "E_rain", "E_ws"]


def test():
    """V1-V3 at four slopes in 2026, one left out in turn; the same learner with the variables of ERA5."""
    import realfog14, realfog10 as r10  # noqa: F401
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score as auc
    q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]); P = pd.read_pickle(G1("r14/**/ten.pkl")); P = P[P.cam.isin(SLOPES) & (P.t0 >= "2025-12-10")].copy(); P["t"] = (P.t0 - pd.Timedelta("9h")).astype("datetime64[ns]"); L = []
    for f in sorted(glob.glob("f16/**/*.npz", recursive=True)):
        e = np.load(f); k = e["t"].astype("datetime64[ns]") >= np.datetime64("2025-12-10")
        if not k.any(): continue
        n, m, v = e["x"][k].shape; d = pd.DataFrame(e["x"][k].reshape(-1, v), columns=["E_" + c_ for c_ in e["cols"]]); d["t"] = np.repeat(e["t"][k].astype("datetime64[ns]"), m); d["cam"], d["h"] = np.tile(e["no"], n), np.tile(e["h"], n); L.append(d)
    E = pd.concat(L).drop_duplicates(["cam", "h", "t"]); O = []
    for no in SLOPES:
        b = list(q["name"]).index(str(no))
        for h in np.sort(P.h[P.cam == no].unique()): d = profile(q, b, h); d["t"], d["cam"], d["h"] = t.astype("datetime64[ns]"), no, h; O.append(d)
    P = P[[c_ for c_ in P if not c_.startswith(("E_", "m_"))]]; print("OUT columns of the photographs", list(P)); B = P.merge(pd.concat(O), on=["cam", "h", "t"]).merge(E, on=["cam", "h", "t"]); B = B[B[[*MF, *EF]].notna().all(axis=1)].reset_index(drop=True); print("OUT photographs", B.groupby("cam").t.nunique().to_dict(), "of", P.groupby("cam").t.nunique().to_dict()); print("OUT mean at 9-15 h: fog seen, humidity at the slope in MSM and ERA5, share above 95 %"); d = B[B.t0.dt.hour.isin([9, 12, 15])]; print(d.assign(m95=d.m_rh > 95, e95=d.E_rh > 95, warm=d.t0.dt.month.between(5, 10)).groupby(["cam", "warm"])[["seen", "v11", "m_rh", "E_rh", "m95", "e95", "m_lclz", "E_lclz", "m_low", "E_lcc"]].mean().round(2).to_string())
    for c_ in ("m_rh", "E_rh"): u = pd.cut(d[c_], [0, 80, 90, 95, 98, 101]); print("OUT fog seen by humidity,", c_); print((100 * d.groupby([u, "cam"], observed=True).seen.mean().unstack()).round(0).to_string())
    def learn(A, C): w = 1 / A.groupby("cam").h.transform("size").to_numpy(); r = A.seen.to_numpy(); X = pd.concat([A, A])[C].to_numpy(float); y = np.r_[np.ones(len(A)), np.zeros(len(A))]; W = np.r_[w * r, w * (1 - r)]; W = W * len(W) / W.sum(); k = W > 0; return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(X[k], y[k], logisticregression__sample_weight=W[k])
    R = {}
    for tag, C in (("msm", MF), ("era5", EF)):
        B[tag] = np.nan
        for no in SLOPES: k = (B.cam == no).to_numpy(); B.loc[k, tag] = learn(B[~k], C).predict_proba(B.loc[k, C].to_numpy(float))[:, 1]
    for tag in ("v11", "era5", "msm"): T = r10.table(B[B.t0.dt.hour.isin([9, 12, 15])], tag); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; R[tag] = T; print("OUT", tag, "mean error %.1f AUC %.3f" % (T.error.mean(), T.auc.mean())); print(T.round(2).to_string())
    m, e = R["msm"], R["era5"]; print("OUT V1 Yakushima %.1f" % m.error["Yakushima"], bool(m.error["Yakushima"] <= 7), "V2", bool(m.error.mean() <= .8 * e.error.mean()), "V3", bool(m.auc.mean() >= e.auc.mean())); M = learn(B, MF); print("OUT weights, all four", dict(zip(MF, M[-1].coef_[0].round(2).tolist()))); import joblib; Path("m3").mkdir(exist_ok=True); joblib.dump(M, "m3/msm.joblib"); B.to_pickle("m3/rows.pkl")


def summits():
    """C1, C2: the frozen formula at the summits of the volcano cameras, 21-28 December 2026, with v1.1 where ERA5 has arrived."""
    import joblib, camera as cm, realfog8 as r8
    from realfog6 import ramp
    from sklearn.metrics import roc_auc_score as auc
    lo, si = r8.lo, r8.si; q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]); M = joblib.load(G1("m17/**/msm.joblib")); g = pd.read_pickle(G1("cs/**/st.pkl")).reset_index(drop=True); g["sea"] = r8.sea(g.lat, g.lon); K = cm.table(); K = K[K.state < 9].copy(); K["t"] = pd.to_datetime([f"2026-12-{d:02d}" for d in K.day]) + pd.to_timedelta(K.hour - 9, unit="h"); nm = list(q["name"]); O = []
    for r in g.itertuples():
        d = profile(q, nm.index(r.name), r.e); ok = d.notna().all(axis=1).to_numpy(); x = lo(M.predict_proba(d[ok].to_numpy(float))[:, 1]); k = K[K.m == r.name]; O.append(k.assign(e=r.e, sea=r.sea, msm=si(np.interp(k.t.astype("datetime64[s]").astype("int64"), t[ok].astype("datetime64[s]").astype("int64"), x))))
    W = pd.concat(O); P = r8.hourly(g, [pd.Timestamp(v) for v in sorted(K.t.unique())], joblib.load(G1("frozen/models.joblib"))); W = W.merge(P, on=["m", "t"], how="left"); W["v11"] = si(lo(W.p0) + ramp(W.e.to_numpy(float), "c")); W["rule"] = si(lo(W.p0) + ramp(W.e.to_numpy(float), "c") * r8.weight(W.sea)); W["full"], W["any"] = (W.state == 2).astype(float), (W.state > 0).astype(float); W["obs"] = (W.full + W["any"]) / 2; R = {}
    for tag, w, C in (("same hours as ERA5", W[W.p0.notna()], ("v11", "rule", "msm")), ("all days", W, ("msm",))):
        h = w.groupby("m").agg(n=("obs", "size"), days=("day", "nunique"), e=("e", "first"), sea=("sea", "first"), full=("full", "mean"), any=("any", "mean"), obs=("obs", "mean"), **{c: (c, "mean") for c in C}); print("OUT", tag, "hours", len(w), "days", sorted(w.day.unique().tolist())); print(h.assign(**{k: 100 * h[k] for k in ("full", "any", "obs", *C)}).round(1).sort_values("sea").to_string())
        for n_, k in (("islands", h.index.isin(r8.SEA)), ("mainland", ~h.index.isin(r8.SEA))):
            a, b = h[k], w[w.m.isin(h.index[k])]; y = b["any"].astype(int); R[tag, n_] = {c: (100 * abs(a[c] - a.obs).mean(), 100 * (a[c] - a.obs).mean(), auc(y, b[c])) for c in C}; print("OUT", tag, n_, "n", len(b), {c: "abs %.1f signed %.1f AUC %.3f" % v for c, v in R[tag, n_].items()})
    a, b = R["same hours as ERA5", "islands"], R["all days", "islands"]; print("OUT C1", bool(a["msm"][0] < a["v11"][0] and a["msm"][0] <= 10), "C2", bool(b["msm"][0] <= 10 and b["msm"][2] >= .85)); Path("m3s").mkdir(exist_ok=True); W.to_pickle("m3s/summits.pkl")


SF = ["e3", "e15", "ice", "top", "notop"]


def learner(A, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    w = 1 / A.groupby("cam").h.transform("size").to_numpy(); r = A.seen.to_numpy(); X = pd.concat([A, A])[C].to_numpy(float); y = np.r_[np.ones(len(A)), np.zeros(len(A))]; W = np.r_[w * r, w * (1 - r)]; W = W * len(W) / W.sum(); k = W > 0; return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(X[k], y[k], logisticregression__sample_weight=W[k])


def both():
    """W1-W4 (docs/REALFOG18_PLAN.md): the satellite and the upper air of the 5 km model together."""
    import joblib, camera as cm, realfog10 as r10, realfog8 as r8
    from sklearn.metrics import roc_auc_score as auc
    B = pd.read_pickle(G1("m17/**/rows.pkl")); B = B[B.t0.dt.hour.isin([9, 12, 15])].drop(columns=[c_ for c_ in ("L0", "z") if c_ in B]); S = pd.read_pickle(G1("sf/**/sat.pkl")); S = S[S.t0 >= "2025-12-10"]; o = []
    for (n, h), g in B.groupby(["cam", "h"]):
        q = S[S.no == n]; w = np.exp(-.5 * ((q.z - h) / 50) ** 2); a = q[SF].mul(w, axis=0).assign(w=w).groupby(q.t0).sum(); a = a[a.w > .5 * a.w.max()]; o.append(g.merge(a[SF].div(a.w, axis=0), left_on="t0", right_index=True))
    n0 = B.groupby("cam").t.nunique().to_dict(); B = pd.concat(o, ignore_index=True); print("OUT photographs with a satellite image", B.groupby("cam").t.nunique().to_dict(), "of", n0, str(B.t0.max())[:10]); R = {}
    for tag, C in (("msm", MF), ("sat", SF), ("both", MF + SF)):
        B[tag] = np.nan
        for no in SLOPES: k = (B.cam == no).to_numpy(); B.loc[k, tag] = learner(B[~k], C).predict_proba(B.loc[k, C].to_numpy(float))[:, 1]
    for tag in ("v11", "sat", "msm", "both"): T = r10.table(B, tag); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; R[tag] = T; print("OUT", tag, "mean error %.1f AUC %.3f" % (T.error.mean(), T.auc.mean())); print(T.round(2).to_string())
    b, m, v = R["both"], R["msm"], R["v11"]; print("OUT W1", bool(b.error.mean() < min(m.error.mean(), v.error.mean()) and b.error.mean() <= 5), "W2", bool((b.error[["Yakushima", "Aso", "Kirishima"]] <= 5).all()), "W3", bool(b.auc.mean() >= m.auc.mean() + .01)); M = {k: learner(B, C) for k, C in (("msm9", MF), ("both", MF + SF), ("sat", SF))}; print("OUT weights", dict(zip(MF + SF, M["both"][-1].coef_[0].round(2).tolist())))
    low = B[(B.ice < .5) & (B.e3 > .1)]; print("OUT when the satellite sees low cloud at the slope: fog seen %, model %"); print((100 * low.groupby("cam")[["seen", "hid", "both", "msm", "v11"]].mean()).round(0).assign(n=low.groupby("cam").t.nunique()).to_string())
    W = pd.read_pickle(G1("m3s/**/summits.pkl")); K = cm.table()[["m", "day", "hour", "bright", "top", "hid", "sat"]]; W = W.merge(K.rename(columns=dict(top="ctop", hid="hidden", sat="cls")), on=["m", "day", "hour"], suffixes=("", "_k")); br = (W["bright_k"] if "bright_k" in W else W["bright"]) * .005; hd = W["hidden"]; ct = W["ctop"].astype(float); W["e3"] = np.where(hd >= .5, 0, br.astype(float)); W["e15"], W["ice"], W["notop"], W["topk"] = W.e3, (hd >= .5).astype(float), (~(ct > 0)).astype(float), np.clip(np.where(ct > 0, (ct - W.e) / 1000, -1.5), -1.5, 8); print("OUT summit values: brightness", br.astype(float).describe().round(2).to_dict(), "cloud top", ct.describe().round(0).to_dict())
    q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]); nm = list(q["name"]); O = []
    for mm, g in W.groupby("m"):
        d = profile(q, nm.index(mm), g.e.iloc[0]); ok = d.notna().all(axis=1).to_numpy(); ts = lambda v: v.astype("datetime64[s]").astype("int64"); g = g.copy()  # noqa: E731
        for f in MF: g[f] = np.interp(ts(g.t), ts(t[ok]), d[f][ok])
        O.append(g)
    W = pd.concat(O); W["top_"] = W["topk"]; X = W[MF].assign(e3=W.e3, e15=W.e15, ice=W.ice, top=W.top_, notop=W.notop); X = X[MF + SF]; good = X.notna().all(axis=1).to_numpy(); W, X = W[good].copy(), X[good]
    for k, C in (("msm9", MF), ("sat", SF), ("both", MF + SF)): W[k] = M[k].predict_proba(X[C].to_numpy(float))[:, 1]
    h = W.groupby("m").agg(n=("obs", "size"), e=("e", "first"), obs=("obs", "mean"), any=("any", "mean"), msm9=("msm9", "mean"), sat=("sat", "mean"), both=("both", "mean")); print((h.assign(**{k: 100 * h[k] for k in ("obs", "any", "msm9", "sat", "both")})).round(1).to_string()); Q = {}
    for n_, k in (("islands", h.index.isin(r8.SEA)), ("mainland", ~h.index.isin(r8.SEA)), ("all", h.n > 0)):
        a, b = h[k], W[W.m.isin(h.index[k])]; y = b["any"].astype(int); Q[n_] = {c: (100 * abs(a[c] - a.obs).mean(), 100 * (a[c] - a.obs).mean(), auc(y, b[c])) for c in ("msm9", "sat", "both")}; print("OUT", n_, "n", len(b), {c: "abs %.1f signed %.1f AUC %.3f" % v_ for c, v_ in Q[n_].items()})
    lw = W[W.cls == 1]; print("OUT low cloud by the satellite at the summit: n", len(lw), "in cloud %.2f" % lw["any"].mean(), "AUC within these hours", {c: round(float(auc(lw["any"].astype(int), lw[c])), 3) for c in ("msm9", "sat", "both")}); hi = lw.both > lw.both.median(); print("OUT in cloud when the formula is above / below its middle: %.2f / %.2f" % (lw["any"][hi].mean(), lw["any"][~hi].mean())); print("OUT W4", bool(Q["all"]["both"][0] < Q["all"]["msm9"][0] and Q["all"]["both"][2] > Q["all"]["msm9"][2])); Path("m18").mkdir(exist_ok=True); joblib.dump(M, "m18/models.joblib"); B.to_pickle("m18/rows.pkl"); W.to_pickle("m18/summits.pkl")


def sure():
    """How sure is the split of the low-cloud hours at the summits (days drawn again), and does it hold inside each mountain?"""
    from sklearn.metrics import roc_auc_score as auc
    W = pd.read_pickle(G1("m18/**/summits.pkl")); L = W[W.cls == 1].copy(); L["y"] = L["any"].astype(int); C = ("e3", "sat", "msm9", "both"); rng = np.random.default_rng(5); D = {k: g for k, g in L.groupby("day")}; K = list(D); print("OUT low-cloud hours", len(L), "by day", {int(k): (len(g), round(float(g.y.mean()), 2)) for k, g in D.items()}); med = L.both.median(); B = []
    for _ in range(4000):
        g = pd.concat([D[K[i]] for i in rng.integers(0, len(K), len(K))])
        if g.y.nunique() < 2: continue
        B.append([*(auc(g.y, g[c_]) for c_ in C), g.y[g.both > med].mean(), g.y[g.both <= med].mean()])
    B = np.array(B); q = lambda v: np.nanquantile(v, [.025, .975]).round(2).tolist()  # noqa: E731
    print("OUT AUC (95 %)", {c_: (round(float(auc(L.y, L[c_])), 3), q(B[:, i])) for i, c_ in enumerate(C)}, "both minus brightness", q(B[:, 3] - B[:, 0]), "both minus satellite formula", q(B[:, 3] - B[:, 1]), "both minus model alone", q(B[:, 3] - B[:, 2])); print("OUT above the middle", q(B[:, 4]), "below", q(B[:, 5]), "difference", q(B[:, 4] - B[:, 5])); inn = {m: [round(float(auc(g.y, g[c_])), 2) for c_ in C] for m, g in L.groupby("m") if g.y.nunique() == 2 and len(g) >= 8}; print("OUT inside each mountain (brightness, satellite, model, both)", inn, "mean", np.mean(list(inn.values()), 0).round(3).tolist())
    for lo_, hi_ in ((0, .3), (.3, .5), (.5, .7), (.7, 1.01)): g = L[(L.both >= lo_) & (L.both < hi_)]; print("OUT formula %.1f-%.1f n %d in cloud %.2f fully hidden %.2f" % (lo_, hi_, len(g), g.y.mean(), g.full.mean()))
    A = W.assign(y=W["any"].astype(int)); print("OUT right or wrong at all hours: satellite class low = in cloud %.3f, formula above .5 %.3f, above .4 %.3f" % (((A.cls == 1) == A.y).mean(), ((A.both > .5) == A.y).mean(), ((A.both > .4) == A.y).mean()))


def more():
    """X1-X3 (docs/REALFOG19_PLAN.md): the same formula with Hotaka, Bandai and Rausu among the mountains it learns from."""
    import joblib, cloudline as c, realfog10 as r10, realfog8 as r8
    from sklearn.metrics import roc_auc_score as auc
    P = pd.read_pickle(G1("r14/**/ten.pkl")); A = (*SLOPES, *MORE); P = P[P.cam.isin(A) & (P.t0 >= "2025-12-10") & P.t0.dt.hour.isin([9, 12, 15])].copy(); P = P[[v for v in P if v not in SF and not v.startswith("m_")]]; P["t"] = (P.t0 - pd.Timedelta("9h")).astype("datetime64[ns]"); q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]).astype("datetime64[ns]"); nm = list(q["name"]); S = pd.read_pickle(G1("sf/**/sat.pkl")); S = S[S.t0 >= "2025-12-10"]; O = []
    for (n, h), g in P.groupby(["cam", "h"]):
        u = S[S.no == n]; w = np.exp(-.5 * ((u.z - h) / 50) ** 2); a = u[SF].mul(w, axis=0).assign(w=w).groupby(u.t0).sum(); a = a[a.w > .5 * a.w.max()]; d = profile(q, nm.index(str(n)), h); d["t"] = t; O.append(g.merge(a[SF].div(a.w, axis=0), left_on="t0", right_index=True).merge(d, on="t"))
    B = pd.concat(O, ignore_index=True); B = B[B[MF + SF].notna().all(axis=1)].reset_index(drop=True); print("OUT photographs", B.groupby("cam").t.nunique().to_dict(), "of", P.groupby("cam").t.nunique().to_dict()); R = {}; A = tuple(n for n in A if (B.cam == n).any())
    for tag, L in (("four", SLOPES), ("seven", A)):
        B[tag] = np.nan; T_ = B[B.cam.isin(L)]
        for no in A: k = (B.cam == no).to_numpy(); B.loc[k, tag] = learner(T_[T_.cam != no], MF + SF).predict_proba(B.loc[k, MF + SF].to_numpy(float))[:, 1]
    for tag in ("v11", "four", "seven"): T = r10.table(B, tag); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; R[tag] = T; print("OUT", tag); print(T.round(2).to_string())
    KY = ["Yakushima", "Aso", "Kirishima"]; e = {k: R[k].error[KY] for k in R}; print("OUT Kyushu, mean error", {k: round(float(v.mean()), 1) for k, v in e.items()}, "AUC", {k: round(float(R[k].auc[KY].mean()), 3) for k in R}); M = learner(B, MF + SF); print("OUT weights", dict(zip(MF + SF, M[-1].coef_[0].round(2).tolist()))); W = pd.read_pickle(G1("m18/**/summits.pkl")); X = W[MF].assign(e3=W.e3, e15=W.e15, ice=W.ice, top=W.top_, notop=W.notop)[MF + SF]; W["seven"] = M.predict_proba(X.to_numpy(float))[:, 1]; h = W.groupby("m")[["obs", "both", "seven"]].mean(); s = {k: (100 * abs(h[k] - h.obs).mean(), 100 * (h[k] - h.obs).mean(), auc(W["any"].astype(int), W[k])) for k in ("both", "seven")}; lw = W[W.cls == 1]; hi = lw.seven > lw.seven.median(); print((100 * h).round(1).to_string()); print("OUT summits", {k: "abs %.1f signed %.1f AUC %.3f" % v for k, v in s.items()}, "low-cloud hours AUC %.3f, in cloud above / below the middle %.2f / %.2f" % (auc(lw["any"].astype(int), lw.seven), lw["any"][hi].mean(), lw["any"][~hi].mean()))
    print("OUT X1", bool((e["seven"] <= 5).all()), "X2", bool(e["seven"].mean() < min(e["four"].mean(), 4.0, e["v11"].mean())), "X3", bool(s["seven"][0] <= 11.3 and s["seven"][2] >= .887)); Path("m19").mkdir(exist_ok=True); joblib.dump(M, "m19/model.joblib"); B.to_pickle("m19/rows.pkl"); W.to_pickle("m19/summits.pkl")


def newdays():
    """A1, A2 (docs/REALFOG21_PLAN.md): the frozen formula of the nineteenth stage on 29-30 December, read before any value was computed."""
    import joblib, camera as cm, realfog8 as r8
    from sklearn.metrics import roc_auc_score as auc
    M = joblib.load(G1("m19/**/model.joblib")); old = pd.read_pickle(G1("m19/**/summits.pkl")); med = old[old.cls == 1].seven.median(); g = pd.read_pickle(G1("cs/**/st.pkl")).set_index("name"); K = cm.table(lab="data/camera_labels_20261229_30.csv", sat="data/camera_satellite_20261229_30.json"); print("OUT mountain-hours", len(K), "unknown state", int((K.state == 9).sum())); K = K[K.state < 9].copy(); K["t"] = pd.to_datetime([f"2026-12-{d:02d}" for d in K.day]) + pd.to_timedelta(K.hour - 9, unit="h"); K["e"] = K.m.map(g.e); hd, ct = K.hid, K.top.astype(float); K["cls"] = K.sat; K["e3"] = np.where(hd >= .5, 0, K.bright * .005); q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]); nm = list(q["name"]); O = []; ts = lambda v: v.astype("datetime64[s]").astype("int64")  # noqa: E731
    for mm, k in K.groupby("m"):
        d = profile(q, nm.index(mm), k.e.iloc[0]); ok = d.notna().all(axis=1).to_numpy(); k = k.copy()
        for f in MF: k[f] = np.interp(ts(k.t), ts(t[ok]), d[f][ok])
        O.append(k)
    W = pd.concat(O); ct = W.top.astype(float); X = W[MF].assign(e3=W.e3, e15=W.e3, ice=(W.hid >= .5).astype(float), top=np.clip(np.where(ct > 0, (ct - W.e) / 1000, -1.5), -1.5, 8), notop=(~(ct > 0)).astype(float))[MF + SF]; W["seven"] = M.predict_proba(X.to_numpy(float))[:, 1]; W["full"], W["any"] = (W.state == 2).astype(float), (W.state > 0).astype(float); W["obs"] = (W.full + W["any"]) / 2; print(pd.crosstab(W.cls.map({0: "clear", 1: "low", 2: "hidden"}), W.state).to_string()); h = W.groupby("m").agg(n=("obs", "size"), any=("any", "mean"), obs=("obs", "mean"), new=("seven", "mean"), low=("cls", lambda v: (v == 1).mean())); print((h.assign(**{k: 100 * h[k] for k in ("any", "obs", "new", "low")})).round(0).to_string()); a = auc(W["any"].astype(int), W.seven); lw = W[W.cls == 1]; hi = lw.seven > med; r = lambda v: (len(v), round(float(v["any"].mean()), 2) if len(v) else None)  # noqa: E731
    print("OUT new days: n", len(W), "in cloud", int(W["any"].sum()), "AUC %.3f" % a, "level: mean abs over mountains %.1f, signed %.1f" % (100 * abs(h.new - h.obs).mean(), 100 * (h.new - h.obs).mean()), "| all hours: seen %.1f formula %.1f" % (100 * W.obs.mean(), 100 * W.seven.mean())); print("OUT low cloud: old middle %.3f, above (n, in cloud)" % med, r(lw[hi]), "below", r(lw[~hi]), "AUC inside", round(float(auc(lw["any"].astype(int), lw.seven)), 3) if lw["any"].nunique() == 2 else None, "brightness alone", round(float(auc(lw["any"].astype(int), lw.e3)), 3) if lw["any"].nunique() == 2 else None); print("OUT A1", bool(a >= .85), "A2", bool(hi.any() and (~hi).any() and lw["any"][hi].mean() - lw["any"][~hi].mean() >= .3)); print(W[(W["any"] > 0) | (W.seven > .4)][["m", "day", "hour", "state", "cls", "bright", "seven"]].round(2).to_string(index=False))
    A = pd.concat([old[["m", "day", "hour", "any", "obs", "cls", "seven", "e3"]], W[["m", "day", "hour", "any", "obs", "cls", "seven", "e3"]]]); L = A[A.cls == 1].copy(); L["y"] = L["any"].astype(int); D = {k: v for k, v in L.groupby("day")}; ks = list(D); rng = np.random.default_rng(7); B = []
    for _ in range(4000):
        v = pd.concat([D[ks[i]] for i in rng.integers(0, len(ks), len(ks))])
        if v.y.nunique() == 2: B.append([auc(v.y, v.seven), auc(v.y, v.e3), v.y[v.seven > med].mean(), v.y[v.seven <= med].mean()])
    B = np.array(B); qq = lambda v: np.nanquantile(v, [.025, .975]).round(2).tolist(); k = L.seven > med; print("OUT ten days, low-cloud hours", len(L), "in cloud %.2f" % L.y.mean(), "above %.2f" % L.y[k].mean(), qq(B[:, 2]), "below %.2f" % L.y[~k].mean(), qq(B[:, 3]), "AUC formula %.3f" % auc(L.y, L.seven), qq(B[:, 0]), "brightness %.3f" % auc(L.y, L.e3), qq(B[:, 1]), "difference", qq(B[:, 0] - B[:, 1])); y = A["any"].astype(int); print("OUT ten days, all", len(A), "AUC %.3f" % auc(y, A.seven), "right: low cloud = in cloud %.3f, formula above .4 %.3f" % (((A.cls == 1) == y).mean(), ((A.seven > .4) == y).mean())); Path("m21").mkdir(exist_ok=True); W.to_pickle("m21/newdays.pkl")


def debug():
    """The humidity read at the slopes is far below that of ERA5: which part of the reading is wrong?"""
    q = dict(np.load(G1("m3/**/msm3.npz"))); t = pd.DatetimeIndex(q["t"]); pd.set_option("display.width", 250); B = pd.read_pickle(G1("m17/**/rows.pkl"))
    for b in (0, 1, 7): print("OUT mean profile", q["name"][b]); print(pd.DataFrame({v: np.nanmean(q["x"][:, b, k], 0) for k, v in enumerate(UV)}, index=LEV).round(2).to_string())
    print("OUT one profile", t[1000]); print(pd.DataFrame(q["x"][1000, 0].T, index=LEV, columns=UV).round(2).to_string()); print("OUT surface", q["s"][1000, 0].round(2).tolist())
    x = q["x"][:, 0, 0, 5]; x = x[np.isfinite(x)]; print("OUT RH 900 at Yakushima: quantiles", np.quantile(x, [0, .1, .25, .5, .75, .9, 1]).round(1).tolist(), "24 values", x[:24].round(0).tolist()); T = q["x"][:, 0, 1, 0]; print("OUT T1000 against T2m, correlation by lag", {l: round(float(pd.Series(T).corr(pd.Series(q["s"][:, 0, 0]).shift(l))), 3) for l in range(-4, 5)}); print("OUT T1000 24 values", T[1000:1024].round(1).tolist(), "T2m", q["s"][1000:1024, 0, 0].round(1).tolist())
    H = q["x"][:, 0, 0, 0]; print("OUT RH1000 against RH2m, correlation by lag", {l: round(float(pd.Series(H).corr(pd.Series(q["s"][:, 0, 1]).shift(l))), 3) for l in range(-4, 5)}); print("OUT m_rh with E_rh", B.groupby("cam")[["m_rh", "E_rh"]].corr().iloc[::2, 1].round(2).to_dict())
    a = om(UP + "relative_humidity_1000hPa/chunk_2060.om"); z = om(UP + "geopotential_height_1000hPa/chunk_2060.om"); tt = om(UP + "temperature_1000hPa/chunk_2060.om"); print("OUT raw RH1000 shape", a.shape, "mean", np.nanmean(a).round(1), "min max", np.nanmin(a), np.nanmax(a)); [print("OUT", n_, "one time, every 25th row (south to north?) and 40th column\n", v[::25, ::40, 8].round(0)) for n_, v in (("RH", a), ("T", tt), ("Z", z))]


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
