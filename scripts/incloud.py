"""Share of daytime hours when a slope of Kyushu is inside the cloud (docs/INCLOUD_PLAN.md). ky YEAR | airports | fetch | fit | build"""
import io, sys, glob, re, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
BOX = (27.0, 35.0, 128.5, 132.5); HO = {23: 8, 1: 10.5, 3: 12, 6: 15}
H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im")


def pixels():
    import slope_japan as sj
    q = np.load("p/px.npz"); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); k = (la > BOX[0]) & (la < BOX[1]) & (lo > BOX[2]) & (lo < BOX[3]); return q, np.flatnonzero(k), la, lo


def ky(year):
    """Kyushu part of the daily daytime classes (V1.3.1), one file per year."""
    import slope_v1 as sv
    q, k, la, lo = pixels(); C = np.array_split(np.arange(len(q["z"])), sv.NCH); Y, T = [], []
    for f in sorted(glob.glob(f"y/**/m_{year}-*.npz", recursive=True)):
        m = re.search(r"m_(\d{4}-\d\d)", f)[1]; t = np.load(f)["t"]; o = np.full((len(t), len(k)), 255, np.uint8)
        for c, ix in enumerate(C):
            g = np.isin(k, ix, assume_unique=True)
            if g.any(): o[:, g] = np.load(str(Path(f).parent / f"c{c}_{m}.npz"))["y"][:, k[g] - ix[0]]
        Y.append(o); T.append(t)
    Path("ky").mkdir(exist_ok=True); Y, T = np.concatenate(Y), np.concatenate(T); np.savez_compressed(f"ky/ky_{year}.npz", y=Y, t=T, k=k); print("OUT", year, Y.shape, "low %.3f hidden %.3f snow %.3f unknown %.3f" % tuple(float((Y == c).mean()) for c in (1, 2, 3, 255)))


def airports():
    import requests
    r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation"), a=str(f["properties"].get("archive_begin"))[:10], b=str(f["properties"].get("archive_end"))[:10], online=f["properties"].get("online")) for f in r.json()["features"]]); S = S[S.lat.between(26, 35.2) & S.lon.between(127, 133.5)]; R = []
    for s in S.station:
        for y in (2021, 2025):
            p = [("station", s), ("data", "metar"), ("data", "skyc1"), ("data", "skyl1"), ("year1", y), ("month1", 7), ("day1", 1), ("year2", y), ("month2", 7), ("day2", 31), ("tz", "UTC"), ("format", "onlycomma"), ("missing", "M"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
            try: r = requests.get(H[0] + "/cgi-bin/request/asos.py", params=p, timeout=200); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str)
            except Exception as e: print("OUT fail", s, y, str(e)[:60]); continue  # noqa: BLE001
            t = pd.to_datetime(a.valid, errors="coerce") if len(a) else pd.Series([], dtype="datetime64[ns]"); h = t[t.dt.minute == 0].dt.hour if len(a) else t; R.append(dict(station=s, y=y, n=len(a), h23=int((h == 23).sum()), h1=int((h == 1).sum()), h3=int((h == 3).sum()), h6=int((h == 6).sum()), h18=int((h == 18).sum()), sky=round(float(a.skyc1.notna().mean()), 2) if len(a) else 0)); time.sleep(2)
    print("OUT\n" + S.round(2).to_string()); print("OUT\n" + pd.DataFrame(R).to_string())



AP = ("RJFF", "RJFK", "RJFM", "RJFO", "RJFR", "RJFS", "RJFT", "RJFU", "RJFY", "RJFG", "RJFC", "RJFE", "RJDT", "RJDB", "RJDC", "RJOM", "RJKA", "RJKI", "RJOW"); ELEV = {"RJFG": 234.0}
XN = ["c+100", "c-200", "c-500", "lcl", "rain"]


def iem(s, d0, d1):
    import requests
    p = [("station", s), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4")], ("year1", d0.year), ("month1", d0.month), ("day1", d0.day), ("year2", d1.year), ("month2", d1.month), ("day2", d1.day), ("tz", "UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
    for k in range(7):
        try: r = requests.get(H[k % 2] + "/cgi-bin/request/asos.py", params=p, timeout=300); r.raise_for_status(); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str); break
        except Exception as x: print("OUT retry", s, d0.date(), str(x)[:80], flush=True); time.sleep(15 * (k + 1))  # noqa: BLE001
    else: raise SystemExit("no METAR " + s)
    if len(a): a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.t.dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5, 6, 7])]
    time.sleep(3); return a


def fetch():
    import requests
    Path("ap").mkdir(exist_ok=True); r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation")) for f in r.json()["features"]]); S = S[S.station.isin(AP)].copy(); S["elev"] = pd.to_numeric(S.elev); S["elev"] = S.station.map(ELEV).fillna(S.elev); S.to_pickle("ap/st.pkl"); L = []
    for s in AP:
        for y in range(2020, 2027): d0, d1 = pd.Timestamp(y, 7, 31) if y == 2020 else pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1) if y < 2026 else pd.Timestamp(2026, 12, 29); L.append(iem(s, d0, d1))
    a = pd.concat([x for x in L if len(x)], ignore_index=True); a.to_pickle("ap/metar.pkl"); print("OUT airport reports", len(a)); print("OUT\n" + a.groupby(["station", a.t.dt.year]).size().unstack().to_string())


def tables(a, S, times, tol="30min"):
    """For every airport and time: cover and height above sea level of up to four layers, condensation height, rain, valid."""
    clr = a.metar.str.contains(r"\b(?:CAVOK|SKC|NCD|CLR|NSC)\b", na=False); C, Z = [], []; el = a.station.map(S.set_index("station").elev).to_numpy(float)
    for i in range(1, 5): c = a[f"skyc{i}"].map(dict(FEW=1.5, SCT=3.5, BKN=6, OVC=8, VV=8)); h = pd.to_numeric(a[f"skyl{i}"], errors="coerce") * .3048; g = c.notna() & h.notna(); C.append(np.where(g, c, 0) / 8); Z.append(np.where(g, h + el, 1e5))
    C, Z = np.stack(C, 1), np.stack(Z, 1); td = a.metar.str.extract(r"\s(M?\d{2})/(M?\d{2})\s"); T, D = (pd.to_numeric(td[k].str.replace("M", "-"), errors="coerce").to_numpy() for k in (0, 1)); lcl = el + 125 * np.maximum(T - D, 0); body = a.metar.str.split(r"\b(?:BECMG|TEMPO|RMK|NOSIG)\b", regex=True).str[0]; rain = body.str.contains(r"\s[-+]?(?:VC)?(?:SH|TS|FZ)?(?:RA|DZ|SN|SG|PL|GS|GR)[A-Z]*\s", na=False).to_numpy(); ok = clr.to_numpy() | (C.max(1) > 0) | a.skyc1.isin(["CLR", "SKC", "NSC", "NCD"]).to_numpy(); O = {}
    times, ta, st = np.asarray(times).astype("datetime64[ns]"), a.t.to_numpy().astype("datetime64[ns]"), a.station.to_numpy()
    for s in np.unique(st):
        m = np.flatnonzero((st == s) & ok & np.isfinite(lcl)); t = ta[m]; o = np.argsort(t); m, t = m[o], t[o]
        if not len(m): continue
        j = np.searchsorted(t, times); j = np.where((j == len(t)) | ((j > 0) & (np.abs(times - t[np.maximum(j - 1, 0)]) <= np.abs(t[np.minimum(j, len(t) - 1)] - times))), j - 1, j); v = np.abs(t[j] - times) <= np.timedelta64(pd.Timedelta(tol)); O[s] = dict(v=v, C=C[m[j]], Z=Z[m[j]], lcl=lcl[m[j]], rain=rain[m[j]].astype(float))
    return O


def weights(S, la, lo): q = np.hypot((S.lat - la) * 111.2, (S.lon - lo) * 111.2 * np.cos(np.radians(la))).to_numpy(); return pd.Series(np.where(q <= 120, 1 / np.maximum(q, 5) ** 2, 0), index=S.station)


def feats(O, w, z, need=.5):
    """The five variables of the plan and the share of airports with 3/8 or more at or below z (rule B)."""
    n = len(next(iter(O.values()))["v"]); X, V, B = np.zeros((n, 5)), np.zeros(n), np.zeros(n)
    for s, o in O.items():
        k = float(w.get(s, 0))
        if k == 0: continue
        u = k * o["v"]; V += u
        for i, d in enumerate((100, -200, -500)): X[:, i] += u * np.where(o["Z"] <= z + d, o["C"], 0).max(1)
        X[:, 3] += u * np.clip((z - np.nan_to_num(o["lcl"], nan=z)) / 1000, -2, 1.5); X[:, 4] += u * o["rain"]; B += u * ((o["C"] >= .43) & (o["Z"] <= z)).any(1)
    ok = V > need * w.sum(); return np.where(ok[:, None], X / np.maximum(V, 1e-12)[:, None], np.nan), np.where(ok, B / np.maximum(V, 1e-12), np.nan)


def model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))


def fit():
    import pickle, contact_camera as cc, camera as cm
    from sklearn.metrics import roc_auc_score as auc, log_loss as ll
    a = pd.read_pickle("ch/metar.pkl"); S = pd.read_pickle("ap/st.pkl"); a = a[a.station.isin(S.station)].reset_index(drop=True); d = pd.read_pickle("ch/hill.pkl"); D = {}; rng = np.random.default_rng(0)
    for n, s in {"阿蘇山": 47821, "雲仙岳": 47818}.items():
        g = d[(d.s == s) & d.vis.notna() & (d.t.dt.minute == 0) & d.t.dt.hour.isin([0, 3, 6])].drop_duplicates("t").sort_values("t"); la, lo, z = float(g.LATITUDE.iloc[-1]), float(g.LONGITUDE.iloc[-1]), float(g.ELEVATION.astype(float).median()); w = weights(S, la, lo); X, B = feats(tables(a, S, g.t.to_numpy()), w, z); k = np.isfinite(B); j = g.t + pd.Timedelta("9h"); D[n] = dict(X=X[k], B=B[k], y=(g.vis.to_numpy() < 1000).astype(int)[k], mo=j.dt.month.to_numpy()[k], h=j.dt.hour.to_numpy()[k], yr=j.dt.year.to_numpy()[k], t=g.t.to_numpy()[k], la=la, lo=lo, z=z); print("OUT", n, "hours", int(k.sum()), "elevation %.0f" % z, "airports", {x: round(float(v / w.sum()), 2) for x, v in w[w > 0].items()})
    ok = {}
    for tr, te in (("雲仙岳", "阿蘇山"), ("阿蘇山", "雲仙岳")):
        A, E = D[tr], D[te]; p = model().fit(A["X"], A["y"]).predict_proba(E["X"])[:, 1]; b = model().fit(A["B"][:, None], A["y"]).predict_proba(E["B"][:, None])[:, 1]; f = pd.DataFrame(dict(y=E["y"], p=p, b=b, r=(E["B"] >= .5) * 1, mo=E["mo"], h=E["h"])); c = f.groupby(["mo", "h"]).mean(); r = {x: float(c.y.corr(c[x])) for x in ("p", "b", "r")}; bi = {x: float((c[x] - c.y).mean()) for x in ("p", "b", "r")}; u = pd.Series(E["t"]).dt.to_period("M"); ix = {q: np.flatnonzero(u == q) for q in u.unique()}; e = lambda q, i=slice(None): -(E["y"][i] * np.log(np.clip(q[i], 1e-5, 1)) + (1 - E["y"][i]) * np.log(np.clip(1 - q[i], 1e-5, 1))); dl = e(p) - e(b); bs = [np.concatenate([dl[ix[q]] for q in rng.choice(list(ix), len(ix))]).mean() for _ in range(1000)]  # noqa: E731
        print("OUT D1 fitted on", tr, "tested on", te, "n", len(p), "in cloud %.3f, probability %.3f, share formula %.3f, rule %.3f" % (f.y.mean(), p.mean(), b.mean(), f.r.mean()), "log loss %.4f / %.4f, difference %.4f (%.4f to %.4f)" % (ll(E["y"], p), ll(E["y"], b), dl.mean(), *np.quantile(bs, [.025, .975])), "AUC %.3f / %.3f" % (auc(E["y"], p), auc(E["y"], b)), "month x hour correlation", {k_: round(v, 2) for k_, v in r.items()}, "bias", {k_: round(v, 3) for k_, v in bi.items()}); m = f.groupby("mo")[["y", "p", "r"]].mean(); print("OUT   by month correlation %.2f" % m.y.corr(m.p), (100 * m).round(0).astype(int).T.to_dict("list")); ok["D1 " + te] = r["p"] >= .8 and abs(bi["p"]) <= .05 and dl.mean() < 0; hh = f.groupby(["h"])[["y", "p"]].mean(); print("OUT   by hour", hh.round(3).T.to_dict("list")); se = f.assign(w=f.mo.between(5, 10)).groupby("w")[["y", "p"]].mean(); print("OUT   cold, warm", se.round(3).T.to_dict("list"))
    X, y = np.concatenate([D[n]["X"] for n in D]), np.concatenate([D[n]["y"] for n in D]); wt = np.concatenate([np.full(len(D[n]["y"]), 1 / len(D[n]["y"])) for n in D]); M = model(); M.fit(X, y, logisticregression__sample_weight=wt / wt.mean()); print("OUT coefficients", dict(zip(XN, M[-1].coef_[0].round(2))), "intercept %.2f" % M[-1].intercept_[0]); T = cm.table(); T["t"] = pd.to_datetime([f"2026-12-{q:02d}" for q in T.day]) + pd.to_timedelta(T.hour - 9, unit="h"); c = pd.read_pickle("ap/metar.pkl"); c = c[c.t >= "2026-12-20"].reset_index(drop=True); T["t"] = T.t.astype("datetime64[ns]"); U = np.unique(T.t.to_numpy()); O = tables(c, S, U); T["p"], T["b"] = np.nan, np.nan
    for m, (la, lo) in cc.LP.items(): X, B = feats(O, weights(S, la, lo), cc.ZS[m]); q = T.m == m; i = np.searchsorted(U, T.t[q].to_numpy()); T.loc[q, "b"] = B[i]; pp = np.full(len(B), np.nan); g = np.isfinite(B); pp[g] = M.predict_proba(X[g])[:, 1] if g.any() else 0; T.loc[q, "p"] = pp[i]
    K = T[(T.state < 9) & T.p.notna()].copy(); K["y"] = (K.state > 0) * 1; print("OUT D2 cameras n", len(K), "mountains", K.m.nunique(), "AUC probability %.3f, rule share %.3f" % (auc(K.y, K.p), auc(K.y, K.b)), "in cloud %.3f, fully hidden %.3f, mean probability %.3f" % (K.y.mean(), (K.state == 2).mean(), K.p.mean())); g = K.groupby("m").agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"), b=("b", lambda v: (v >= .5).mean()), z=("z", "first")); print(g.round(2).to_string()); rc = float(g.y.corr(g.p, method="spearman")); print("OUT   mountains rank correlation %.2f" % rc, "by probability", K.groupby(pd.cut(K.p, [0, .05, .1, .2, .3, .5, .7, 1])).y.agg(["size", "mean"]).round(2).to_dict("list")); K["q"] = K.p * (K.sat > 0); print("OUT   with kiri not clear: AUC %.3f" % auc(K.y, K.q)); ok["D2"] = auc(K.y, K.p) >= .834 and rc >= .6
    for th in (.2, .3, .4, .5): x = ((K.p >= th) & (K.sat > 0)).to_numpy(); print("OUT   threshold", th, "kappa %.3f hit %.2f false %.2f" % (cc.kap(K.y.to_numpy(), x), x[K.y == 1].mean(), 1 - K.y[x].mean()))
    q, k, la, lo = pixels(); E = D["雲仙岳"]; P = M.predict_proba(E["X"])[:, 1]; n0 = np.argsort(np.hypot(la[k] - E["la"], (lo[k] - E["lo"]) * .84))[:9]; print("OUT pixels at 雲仙岳, elevation", q["z"][k][n0].round(0).tolist()); Y, TT = [], []
    for f in sorted(glob.glob("ky/**/ky_*.npz", recursive=True)): r = np.load(f); Y.append(r["y"][:, n0]); TT.append(pd.to_datetime(r["t"], format="ISO8601").tz_localize(None).to_numpy().astype("datetime64[ns]"))
    Y, TT = np.concatenate(Y), np.concatenate(TT); s = pd.DataFrame(dict(t=TT, low=(Y == 1).mean(1), hid=(Y == 2).mean(1), un=(Y == 255).mean(1))).set_index("t"); f = pd.DataFrame(dict(t=E["t"].astype("datetime64[ns]"), y=E["y"], p=P, b=E["B"], yr=E["yr"])).set_index("t").join(s, how="inner"); f = f[f.un < .5].reset_index(); f["lp"] = np.log(np.clip(f.p, 1e-4, .9999) / np.clip(1 - f.p, 1e-4, .9999)); f["clear"] = 1 - f.low - f.hid; print("OUT D3 hours at 雲仙岳 with kiri", len(f), "years", sorted(f.yr.unique()), "in cloud %.3f" % f.y.mean(), "when kiri low %.3f (n %d), hidden %.3f (n %d), clear %.3f (n %d)" % tuple(v for q_ in (f.low >= .5, f.hid >= .5, f.clear >= .5) for v in (f.y[q_].mean(), q_.sum()))); p0, p1 = np.zeros(len(f)), np.zeros(len(f))
    for u in f.yr.unique(): tr = f.yr != u; p0[~tr] = model().fit(f.loc[tr, ["lp"]], f.y[tr]).predict_proba(f.loc[~tr, ["lp"]])[:, 1]; p1[~tr] = model().fit(f.loc[tr, ["lp", "low", "hid"]], f.y[tr]).predict_proba(f.loc[~tr, ["lp", "low", "hid"]])[:, 1]
    e = lambda q: -(f.y * np.log(np.clip(q, 1e-5, 1)) + (1 - f.y) * np.log(np.clip(1 - q, 1e-5, 1))).to_numpy(); dl = e(p1) - e(p0); u = f.t.dt.to_period("M"); ix = {q_: np.flatnonzero(u == q_) for q_ in u.unique()}; bs = [np.concatenate([dl[ix[q_]] for q_ in rng.choice(list(ix), len(ix))]).mean() for _ in range(2000)]; lo_, hi_ = np.quantile(bs, [.025, .975]); print("OUT D3 log loss %.4f -> %.4f, difference %.4f (%.4f to %.4f)" % (e(p0).mean(), e(p1).mean(), dl.mean(), lo_, hi_), "AUC %.3f -> %.3f" % (auc(f.y, p0), auc(f.y, p1))); ok["D3"] = hi_ < 0; M2 = model().fit(f[["lp", "low", "hid"]], f.y); print("OUT D3 coefficients", dict(zip(("logit p", "low", "hidden"), (M2[-1].coef_[0] / M2[0].scale_).round(2)))); print("OUT gate", {k_: bool(v) for k_, v in ok.items()}); Path("md").mkdir(exist_ok=True); pickle.dump(dict(M=M, M2=M2, ok=ok), open("md/model.pkl", "wb"))



DZ = (-200, -100, 0, 100, 200)


def linear(M):
    """The fitted model written as constant + sum of coefficient times variable."""
    c = M[-1].coef_[0] / M[0].scale_; return float(M[-1].intercept_[0] - (c * M[0].mean_).sum()), c


def build(year):
    """Monthly sums of the probability of being inside the cloud, for each pixel and five elevations around it, one year."""
    import pickle
    P = pickle.load(open(glob.glob("md/**/model.pkl", recursive=True)[0], "rb")); b0, c = linear(P["M"]); a0, c2 = linear(P["M2"]); use2 = bool(P["ok"]["D3"]); print("OUT gate", P["ok"], "kiri in the formula", use2); q, k, la, lo = pixels(); z, la, lo = q["z"][k].astype(np.float32), la[k], lo[k]; S = pd.read_pickle("ap/st.pkl"); a = pd.read_pickle("ap/metar.pkl"); a = a[a.t.dt.year.isin([int(year), int(year) + 1])].reset_index(drop=True); g = np.load(glob.glob(f"ky/**/ky_{year}.npz", recursive=True)[0]); T = pd.to_datetime(g["t"], format="ISO8601").tz_localize(None); Y = g["y"]; sel = np.flatnonzero(np.isin(T.hour, (1, 3, 6))); O = tables(a, S, T[sel].to_numpy()); names = list(O); s_ = S.set_index("station").loc[names]
    W = np.stack([(lambda d: np.where(d <= 120, 1 / np.maximum(d, 5) ** 2, 0))(np.hypot((r.lat - la) * 111.2, (r.lon - lo) * 111.2 * np.cos(np.radians(la)))) for r in s_.itertuples()]).astype(np.float32); allw = np.stack([(lambda d: np.where(d <= 120, 1 / np.maximum(d, 5) ** 2, 0))(np.hypot((r.lat - la) * 111.2, (r.lon - lo) * 111.2 * np.cos(np.radians(la)))) for r in S.itertuples()]).sum(0).astype(np.float32); G = np.arange(-300, 2400, 10.); zi = np.clip(np.round((z + 300) / 10).astype(int), 30, len(G) - 31); F, N, L = np.zeros((12, 3, len(DZ), len(z)), np.float32), np.zeros((12, 3, len(z)), np.uint16), np.zeros((12, 3, len(z)), np.uint16); HH = {1: 0, 3: 1, 6: 2}
    for n, i in enumerate(sel):
        num, den = np.zeros((len(DZ), len(z)), np.float32), np.zeros(len(z), np.float32); y = Y[i]
        if (y < 255).mean() < .1: continue
        for m, o in enumerate(O.values()):
            if not o["v"][n]: continue
            C, Z = o["C"][n], o["Z"][n]; f = sum(c[j] * np.where(Z[None] <= G[:, None] + d, C[None], 0).max(1) for j, d in enumerate((100, -200, -500))) + c[3] * np.clip((G - o["lcl"][n]) / 1000, -2, 1.5) + c[4] * o["rain"][n]; f = f.astype(np.float32); den += W[m]
            for e, d in enumerate(DZ): num[e] += W[m] * f[zi + d // 10]
        ok = (den > .5 * allw) & (allw > 0) & (y < 255); lp = b0 + num / np.maximum(den, 1e-9); lp = a0 + c2[0] * np.clip(lp, -9.2, 9.2) + c2[1] * (y == 1) + c2[2] * (y == 2) if use2 else lp; p = 1 / (1 + np.exp(-lp)); p = p if use2 else p * ((y == 1) | (y == 2)); mo = (T[i] + pd.Timedelta("9h")).month - 1; h = HH[T[i].hour]; F[mo, h] += np.where(ok, p, 0); N[mo, h] += ok; L[mo, h] += ok & (y == 1)
    Path("ic").mkdir(exist_ok=True); np.savez_compressed(f"ic/ic_{year}.npz", F=F.astype(np.float32), N=N, L=L, k=k); print("OUT", year, "times", len(sel), "mean probability %.3f" % (F[:, :, 2].sum() / N.sum()))



def recheck():
    """Rule B on the camera truth again: right elevation of Tanegashima airport, and other settings (sensitivity only)."""
    import camera as cm, contact_camera as cc
    T = cm.table(); T["t"] = (pd.to_datetime([f"2026-12-{q:02d}" for q in T.day]) + pd.to_timedelta(T.hour - 9, unit="h")).astype("datetime64[ns]"); a, S = pd.read_pickle("ap/metar.pkl"), pd.read_pickle("ap/st.pkl"); a = a[a.t >= "2026-12-20"].reset_index(drop=True); U = np.unique(T.t.to_numpy()); O = tables(a, S, U); O0 = tables(a, S.assign(elev=np.where(S.station == "RJFG", 95., S.elev)), U); rng = np.random.default_rng(0)
    def share(O, m, cov=.43, rad=120, pw=2, add=0):
        la, lo = cc.LP[m]; q = np.hypot((S.lat - la) * 111.2, (S.lon - lo) * 111.2 * np.cos(np.radians(la))).to_numpy(); w = pd.Series(np.where(q <= rad, 1 / np.maximum(q, 5) ** pw, 0), index=S.station); V = sum(w.get(s, 0) * o["v"] for s, o in O.items()); B = sum(w.get(s, 0) * o["v"] * ((o["C"] >= cov) & (o["Z"] <= cc.ZS[m] + add)).any(1) for s, o in O.items()); return np.where(V > 0, B / np.maximum(V, 1e-12), np.nan)
    K = T[T.state < 9].copy(); i = np.searchsorted(U, K.t.to_numpy()); y = (K.state > 0).to_numpy() * 1; day = K.day.to_numpy(); kh, k = (K.sat > 0).to_numpy(), (K.sat == 1).to_numpy()
    for n, (o, kw) in {"as planned, elevation of the table": (O0, {}), "elevation of Tanegashima corrected": (O, {}), "from 6/8": (O, dict(cov=.7)), "from 1/8": (O, dict(cov=.1)), "80 km": (O, dict(rad=80)), "150 km": (O, dict(rad=150)), "weight 1/d": (O, dict(pw=1)), "summit +150 m": (O, dict(add=150)), "summit -150 m": (O, dict(add=-150))}.items():
        A = {m: share(o, m, **kw) for m in cc.LP}; p = np.array([A[m][j] for m, j in zip(K.m, i)]); g = np.isfinite(p); r = (p >= .5) & g; r2 = r & kh; u = np.unique(day); ix = {d: np.flatnonzero((day == d) & g) for d in u}; bs = [np.concatenate([ix[d] for d in rng.choice(u, len(u))]) for _ in range(2000)]; d_ = [cc.kap(y[q], r2[q]) - cc.kap(y[q], k[q]) for q in bs]; print("OUT %-36s n %d mountains %d; K %.3f, B %.3f, B and not clear %.3f, minus K %+.3f (%+.3f to %+.3f), hit %.2f false %.2f" % (n, g.sum(), K.m[g].nunique(), cc.kap(y[g], k[g]), cc.kap(y[g], r[g]), cc.kap(y[g], r2[g]), cc.kap(y[g], r2[g]) - cc.kap(y[g], k[g]), *np.quantile(d_, [.025, .975]), r2[g][y[g] == 1].mean(), 1 - y[g][r2[g]].mean()))



def bright(year):
    """Kyushu part of the stored reflectance codes (ground position), one file per year."""
    import subprocess, shutil, slope_v1 as sv
    q, k, la, lo = pixels(); C = np.array_split(np.arange(len(q["z"])), sv.NCH); A, T, Sa = [], [], []
    for m in range(1, 13):
        shutil.rmtree("dl", ignore_errors=True); r = subprocess.run(["gh", "run", "download", "51806351919", "-n", f"pp0-{year}-{m:02d}", "-D", "dl"], capture_output=True, text=True)
        if r.returncode: print("OUT none", year, m, r.stderr[:80].replace("\n", " ")); continue
        mo = f"{year}-{m:02d}"; g = np.load(next(Path("dl").rglob(f"m_{mo}.npz"))); o = np.full((len(g["t"]), len(k)), 255, np.uint8)
        for c, ix in enumerate(C):
            w = np.isin(k, ix, assume_unique=True)
            if w.any(): o[:, w] = np.load(next(Path("dl").rglob(f"c{c}_{mo}.npz")))["a"][:, k[w] - ix[0]]
        A.append(o); T.append(g["t"]); Sa.append(g["s"])
    Path("kb").mkdir(exist_ok=True); A, T, Sa = np.concatenate(A), np.concatenate(T), np.concatenate(Sa); np.savez_compressed(f"kb/kb_{year}.npz", a=A, t=T, s=Sa); print("OUT", year, A.shape, "missing %.3f snow %.3f" % ((A == 255).mean(), (A == 253).mean()))


def excess(a, hod, mon, sat):
    """Code minus the clear-sky code of the same satellite, hour and season (12th percentile, as in the product); nan where missing or snow."""
    o = np.full(a.shape, np.nan, np.float32)
    for s in np.unique(sat):
        for h in np.unique(hod):
            for m in range(1, 13):
                w = (sat == s) & (hod == h) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = (sat == s) & (hod == h) & (mon == m)
                if w.sum() < 25 or not u.any(): continue
                b = np.sort(np.where(a[w] >= 251, 255, a[w]), 0); n = (b < 255).sum(0); clr = b[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), np.arange(a.shape[1])].astype(np.float32); o[u] = np.where((a[u] < 251) & (n >= 25), a[u] - clr, np.nan)
    return o


def brightfit():
    import pickle
    from sklearn.metrics import roc_auc_score as auc
    rng = np.random.default_rng(0); P_ = pickle.load(open(glob.glob("md/**/model.pkl", recursive=True)[0], "rb")); M = P_["M"]; q, k, la, lo = pixels(); d = pd.read_pickle("ch/hill.pkl"); g = d[(d.s == 47818) & d.vis.notna() & (d.t.dt.minute == 0) & d.t.dt.hour.isin([3, 6]) & (d.t >= "2020-08-01")].drop_duplicates("t").sort_values("t"); sla, slo, z = float(g.LATITUDE.iloc[-1]), float(g.LONGITUDE.iloc[-1]), float(g.ELEVATION.astype(float).median()); n0 = np.argsort(np.hypot(la[k] - sla, (lo[k] - slo) * .84))[:9]
    A, T, Sa, Y, TY = [], [], [], [], []
    for f in sorted(glob.glob("kb/**/kb_*.npz", recursive=True)): r = np.load(f); A.append(r["a"][:, n0]); T.append(r["t"]); Sa.append(r["s"])
    for f in sorted(glob.glob("ky/**/ky_*.npz", recursive=True)): r = np.load(f); Y.append(r["y"][:, n0]); TY.append(r["t"])
    A, T, Sa, Y, TY = (np.concatenate(x) for x in (A, T, Sa, Y, TY)); T = pd.to_datetime(T, format="ISO8601").tz_localize(None); TY = pd.to_datetime(TY, format="ISO8601").tz_localize(None); E = excess(A, np.asarray(T.hour), np.asarray((T + pd.Timedelta("9h")).month), Sa); e = pd.Series(np.where(np.isfinite(E).sum(1) >= 5, np.nanmean(E, 1), np.nan), index=T.to_numpy().astype("datetime64[ns]")); s = pd.DataFrame(dict(low=(Y == 1).mean(1), hid=(Y == 2).mean(1), un=(Y == 255).mean(1)), index=TY.to_numpy().astype("datetime64[ns]")); a = pd.read_pickle("ch/metar.pkl"); S = pd.read_pickle("ap/st.pkl"); a = a[a.station.isin(S.station) & (a.t >= "2020-07-31")].reset_index(drop=True); X, B = feats(tables(a, S, g.t.to_numpy()), weights(S, sla, slo), z); ok = np.isfinite(B); p = np.full(len(B), np.nan); p[ok] = M.predict_proba(X[ok])[:, 1]
    f = pd.DataFrame(dict(y=(g.vis.to_numpy() < 1000) * 1, p=p), index=g.t.to_numpy().astype("datetime64[ns]")).join(s, how="inner").join(e.rename("e"), how="inner"); print("OUT hours", len(f), "with brightness", int(f.e.notna().sum()), "with airports", int(f.p.notna().sum())); f = f[(f.un < .5) & f.e.notna() & f.p.notna()].copy(); f["lp"] = np.log(np.clip(f.p, 1e-4, .9999) / np.clip(1 - f.p, 1e-4, .9999)); f["yr"] = f.index.year; f["mo"] = (f.index + pd.Timedelta("9h")).month; f["e2"] = np.maximum(f.e, 0); print("OUT compared", len(f), "in cloud", int(f.y.sum()), "%.3f" % f.y.mean())
    V = dict(cls=["low", "hid"], e=["e2"], cls_e=["low", "hid", "e2"], P=["lp"], P_cls=["lp", "low", "hid"], P_e=["lp", "e2"], P_cls_e=["lp", "low", "hid", "e2"]); R = {}
    for n, c in V.items():
        o = np.zeros(len(f))
        for u in f.yr.unique(): tr = (f.yr != u).to_numpy(); o[~tr] = model().fit(f.loc[tr, c], f.y[tr]).predict_proba(f.loc[~tr, c])[:, 1]
        R[n] = o
    y = f.y.to_numpy(); u = f.index.to_period("M"); ix = {q_: np.flatnonzero(u == q_) for q_ in u.unique()}; bs = [np.concatenate([ix[q_] for q_ in rng.choice(list(ix), len(ix))]) for _ in range(2000)]; ls = lambda o: -(y * np.log(np.clip(o, 1e-5, 1)) + (1 - y) * np.log(np.clip(1 - o, 1e-5, 1)))  # noqa: E731
    for n, o in R.items(): print("OUT %-8s AUC %.3f log loss %.4f" % (n, auc(y, o), ls(o).mean()))
    da = [auc(y[i], R["e"][i]) - auc(y[i], R["cls"][i]) for i in bs if 0 < y[i].sum() < len(i)]; dl = ls(R["P_e"]) - ls(R["P"]); db = [dl[i].mean() for i in bs]; dc = ls(R["P_cls_e"]) - ls(R["P_cls"]); dd = [dc[i].mean() for i in bs]; e1, e2 = auc(y, R["e"]) - auc(y, R["cls"]), dl.mean(); q1, q2, q3 = np.quantile(da, [.025, .975]), np.quantile(db, [.025, .975]), np.quantile(dd, [.025, .975]); print("OUT E1 AUC difference %+.3f (%+.3f to %+.3f)" % (e1, *q1), "E2 log loss difference %+.4f (%+.4f to %+.4f)" % (e2, *q2), "with class %+.4f (%+.4f to %+.4f)" % (dc.mean(), *q3), "gate", bool(q1[0] > 0), bool(q2[1] < 0))
    f["b"] = pd.cut(f.e, [-99, 10, 20, 40, 60, 80, 100, 130, 260]); print("OUT by brightness"); print(f.groupby("b", observed=True).y.agg(["size", "mean"]).round(3).T.to_string()); f["w"] = f.mo.between(5, 10); print(f.groupby(["w", "b"], observed=True).y.agg(["size", "mean"]).round(3).unstack(0).to_string()); print("OUT among low"); x = f[f.low >= .5]; print(x.groupby("b", observed=True).y.agg(["size", "mean"]).round(3).T.to_string()); print("OUT among hidden"); x = f[f.hid >= .5]; print(x.groupby("b", observed=True).y.agg(["size", "mean"]).round(3).T.to_string())



def combined():
    """Airport probability with cloud brightness: fitted at Unzendake only, tested on the camera mountains (docs/INCLOUD2_PLAN.md)."""
    import pickle, camera as cm, contact_camera as cc
    from sklearn.metrics import roc_auc_score as auc
    rng = np.random.default_rng(0); M = pickle.load(open(glob.glob("md/**/model.pkl", recursive=True)[0], "rb"))["M"]; q, k, la, lo = pixels(); d = pd.read_pickle("ch/hill.pkl"); g = d[(d.s == 47818) & d.vis.notna() & (d.t.dt.minute == 0) & d.t.dt.hour.isin([3, 6]) & (d.t >= "2020-08-01")].drop_duplicates("t").sort_values("t"); sla, slo, z = float(g.LATITUDE.iloc[-1]), float(g.LONGITUDE.iloc[-1]), float(g.ELEVATION.astype(float).median()); n0 = np.argsort(np.hypot(la[k] - sla, (lo[k] - slo) * .84))[:9]; A, T, Sa, Y, TY = [], [], [], [], []; lg = lambda p: np.log(np.clip(p, 1e-4, .9999) / np.clip(1 - p, 1e-4, .9999))  # noqa: E731
    for f in sorted(glob.glob("kb/**/kb_*.npz", recursive=True)): r = np.load(f); A.append(r["a"][:, n0]); T.append(r["t"]); Sa.append(r["s"])
    for f in sorted(glob.glob("ky/**/ky_*.npz", recursive=True)): r = np.load(f); Y.append(r["y"][:, n0]); TY.append(r["t"])
    A, T, Sa, Y, TY = (np.concatenate(x) for x in (A, T, Sa, Y, TY)); T = pd.to_datetime(T, format="ISO8601").tz_localize(None); TY = pd.to_datetime(TY, format="ISO8601").tz_localize(None); E = excess(A, np.asarray(T.hour), np.asarray((T + pd.Timedelta("9h")).month), Sa); ns = lambda x: x.to_numpy().astype("datetime64[ns]"); e = pd.DataFrame(dict(e=np.where(np.isfinite(E).sum(1) >= 3, np.nanmedian(E, 1), np.nan), sn=(A == 253).mean(1), mi=(A == 255).mean(1)), index=ns(T)); s = pd.DataFrame(dict(low=(Y == 1).mean(1), hid=(Y == 2).mean(1), un=(Y == 255).mean(1)), index=ns(TY)); a = pd.read_pickle("ch/metar.pkl"); S = pd.read_pickle("ap/st.pkl"); a = a[a.station.isin(S.station) & (a.t >= "2020-07-31")].reset_index(drop=True); X, B = feats(tables(a, S, g.t.to_numpy()), weights(S, sla, slo), z); ok = np.isfinite(B); p = np.full(len(B), np.nan); p[ok] = M.predict_proba(X[ok])[:, 1]
    f = pd.DataFrame(dict(y=(g.vis.to_numpy() < 1000) * 1, p=p), index=ns(g.t)).join(s, how="inner").join(e, how="inner"); f = f[(f.un < .5) & (f.mi < .5) & f.p.notna()].copy(); f["ice"] = ((f.sn >= .5) & (f.hid >= .5)) * 1.; f["e2"] = np.where(f.ice == 1, 0, np.nan_to_num(np.maximum(f.e, 0))); f["lp"] = lg(f.p); f["yr"] = f.index.year; print("OUT Unzendake hours", len(f), "in cloud", int(f.y.sum()), "ice cloud hours", int(f.ice.sum()), "in cloud then %.2f" % f.y[f.ice == 1].mean(), "snow mark without high cloud", int(((f.sn >= .5) & (f.hid < .5)).sum())); C = {"P": ["lp"], "e": ["e2", "ice"], "P+e": ["lp", "e2", "ice"]}; y = f.y.to_numpy(); R = {}; ls = lambda y, o: -(y * np.log(np.clip(o, 1e-5, 1)) + (1 - y) * np.log(np.clip(1 - o, 1e-5, 1)))  # noqa: E731
    for n, c in C.items():
        o = np.zeros(len(f))
        for u in f.yr.unique(): tr = (f.yr != u).to_numpy(); o[~tr] = model().fit(f.loc[tr, c], f.y[tr]).predict_proba(f.loc[~tr, c])[:, 1]
        R[n] = o; print("OUT Unzendake, year left out: %-4s AUC %.3f log loss %.4f" % (n, auc(y, o), ls(y, o).mean()))
    u = f.index.to_period("M"); ix = {q_: np.flatnonzero(u == q_) for q_ in u.unique()}; dl = ls(y, R["P+e"]) - ls(y, R["P"]); bs = [np.concatenate([dl[ix[q_]] for q_ in rng.choice(list(ix), len(ix))]).mean() for _ in range(2000)]; qc = np.quantile(bs, [.025, .975]); print("OUT (c) log loss difference %+.4f (%+.4f to %+.4f)" % (dl.mean(), *qc)); G = {n: model().fit(f[c], f.y) for n, c in C.items()}; print("OUT coefficients per unit", dict(zip(C["P+e"], (G["P+e"][-1].coef_[0] / G["P+e"][0].scale_).round(3))), "constant %.2f" % linear(G["P+e"])[0])
    K = cm.table(); K["t"] = (pd.to_datetime([f"2026-12-{q_:02d}" for q_ in K.day]) + pd.to_timedelta(K.hour - 9, unit="h")).astype("datetime64[ns]"); a = pd.read_pickle("ap/metar.pkl"); a = a[a.t >= "2026-12-20"].reset_index(drop=True); U = np.unique(K.t.to_numpy()); O = tables(a, S, U); K["p"] = np.nan
    for m, (la_, lo_) in cc.LP.items():
        X, B = feats(O, weights(S[S.station != "RJFC"], la_, lo_), cc.ZS[m]); pp = np.full(len(B), np.nan); w = np.isfinite(B)
        if w.any(): pp[w] = M.predict_proba(X[w])[:, 1]
        j = K.m == m; K.loc[j, "p"] = pp[np.searchsorted(U, K.t[j].to_numpy())]
    K["ice"] = ((K.snow >= .5) | ((K.bright == -99) & (K.hid >= .5))) * 1.; K["ice"] = K.ice * (K.hid >= .3); K["e2"] = np.where(K.ice == 1, 0, np.maximum(K.bright, 0)); W = K[(K.state < 9) & K.p.notna()].copy(); W["lp"] = lg(W.p); y = (W.state > 0).to_numpy() * 1; print("OUT cameras n", len(W), "mountains", W.m.nunique(), "ice cloud hours", int(W.ice.sum()))
    for n, c in C.items(): W[n] = G[n].predict_proba(W[c])[:, 1]; print("OUT cameras %-4s AUC %.3f; mean %.3f against %.3f in cloud and %.3f fully hidden" % (n, auc(y, W[n]), W[n].mean(), y.mean(), (W.state == 2).mean()))
    dy = W.day.to_numpy(); ix = {q_: np.flatnonzero(dy == q_) for q_ in np.unique(dy)}; bs = [np.concatenate([ix[q_] for q_ in rng.choice(list(ix), len(ix))]) for _ in range(3000)]; da = [auc(y[i], W["P+e"].to_numpy()[i]) - auc(y[i], W["P"].to_numpy()[i]) for i in bs if 0 < y[i].sum() < len(i)]; qa = np.quantile(da, [.025, .975]); h = W.assign(y=y).groupby("m").agg(n=("y", "size"), y=("y", "mean"), P=("P", "mean"), e=("e", "mean"), Pe=("P+e", "mean")); print(h.round(2).to_string()); rc = {c: round(float(h.y.corr(h[c], method="spearman")), 2) for c in ("P", "e", "Pe")}; print("OUT (a) AUC difference %+.3f (%+.3f to %+.3f)" % (auc(y, W["P+e"]) - auc(y, W["P"]), *qa), "(b) mountains rank correlation", rc)
    for th in (.1, .2, .3, .4, .5): x = (W["P+e"] >= th).to_numpy(); print("OUT   threshold", th, "kappa %.3f hit %.2f false %.2f" % (cc.kap(y, x), x[y == 1].mean(), 1 - y[x].mean()))
    print("OUT by probability", W.assign(y=y).groupby(pd.cut(W["P+e"], [0, .02, .05, .1, .2, .4, .6, 1])).y.agg(["size", "mean"]).round(2).to_dict("list")); ok = dict(a=bool(qa[0] > 0), b=rc["Pe"] >= .6, c=bool(qc[1] < 0)); print("OUT gate", ok); Path("md2").mkdir(exist_ok=True); pickle.dump(dict(M=M, G=G["P+e"], ok=ok), open("md2/model2.pkl", "wb"))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"ky": lambda: ky(a[0]), "airports": airports, "fetch": fetch, "fit": fit, "build": lambda: build(a[0]), "recheck": recheck, "bright": lambda: bright(a[0]), "brightfit": brightfit, "combined": combined}[c]()
