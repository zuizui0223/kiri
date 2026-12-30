"""Accuracy at mountains never used, and what research the data can carry (docs/REALFOG25_PLAN.md).  new | use | learn"""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c, realfog10 as r10, realfog11 as r11, realfog14 as r14
G1, lo, si = c.G1, r11.lo, r11.si; N15 = {98: "Tateyama", 97: "Hiuchi", 92: "Hiuchigatake", 83: "Tateyama 2010-13"}; r14.NM.update(N15); r14.H.update({98: 720, 97: 720, 92: 540, 83: 720}); r14.FACE.update({98: 272, 97: 124, 92: 141, 83: 255}); r10.NM.update(r14.NM); NM = r14.NM


def ci(g, f, n=300, seed=3):
    d = g.t0.dt.normalize(); D = {k: v for k, v in g.groupby(d)}; K = list(D); r = np.random.default_rng(seed); return np.quantile([f(pd.concat([D[K[i]] for i in r.integers(0, len(K), len(K))])) for _ in range(n)], [.025, .975])


def new(use="98,97,92"):
    """A: v1.1 at the three slopes at the hours of the photographs; the range given for places without photographs."""
    R = r14.ratios(); P = pd.read_pickle(G1("dr15/**/patches.pkl")); P["p_old"] = P.p; X = r14.npz("cv/**/m_*.npz"); M = pd.concat([r14.rows(int(n), P, X, R) for n in use.split(",")], ignore_index=True); Q = M[M.t0.dt.hour.isin([9, 12, 15])]; print("OUT photographs at 9, 12, 15 h", {NM[n]: int(v) for n, v in Q.groupby("cam").t.nunique().items()}, "distance", {NM[n]: round(v, 1) for n, v in M.groupby("cam").d.median().items()}); T = r10.table(Q, "v11"); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; print(T.round(2).to_string())
    for n, g in Q.groupby("cam"): f = lambda v: 100 * (v.v11.mean() - v.seen.mean()); a, b = ci(g, f); print("OUT", NM[n], "all bands: photographs %.1f v1.1 %.1f, difference %.1f (95 %% %.1f to %.1f); hidden before the distance correction %.1f" % (100 * g.seen.mean(), 100 * g.v11.mean(), f(g), a, b, 100 * g.hid.mean()))  # noqa: E731
    F = {n: r11.fit(g) for n, g in M[M.t0.dt.hour.isin(r11.HR)].groupby("cam")}; a = {n: r11.level(F[n], M[M.cam == n]) for n in F}; print("OUT shift in log-odds", {NM[n]: round(v, 2) for n, v in a.items()}, "| inside 0.40:", sum(abs(v) <= .40 for v in a.values()), "inside 0.88:", sum(abs(v) <= .88 for v in a.values()), "of", len(a)); by = 100 * Q.groupby(["cam", Q.t0.dt.month])[["seen", "v11"]].mean(); print("OUT by month"); print(by.unstack(0).round(0).to_string()); print("OUT A: error <= 10", {i: bool(v <= 10) for i, v in T.error.items()}, "mean %.1f" % T.error.mean(), "AUC >= .80", {i: bool(v >= .8) for i, v in T.auc.items()}, "ratio", {i: bool(.67 <= v <= 1.5) for i, v in T.ratio.items()}); Path("r25").mkdir(exist_ok=True); M.to_pickle("r25/new.pkl"); pickle.dump(dict(F=F, A=a), open("r25/new_fit.pkl", "wb"))


ALL = (60, 58, 59, 101, 68, 100, 99, 93, 97, 92); FAR = (80, 74); GRP = {100: 68}


def base_maps():
    """What a place without photographs gets: v1.1 with the island-wide correction of Yakushima, by hour (Nov-Apr, May-Oct) and by month, in shares; v1.1 itself; elevation of the pixels."""
    import rasterio
    o = {}
    for tag, d in (("base", "v11"), ("old", "v11true")):
        for k in ("fog_by_hour_nov-apr", "fog_by_hour_may-oct", "fog_by_month", "fog"):
            with rasterio.open(G1(f"{d}/**/RealFog_Japan_v1.1_{k}.tif")) as f: a = f.read().astype(np.float32); a[a == 65535] = np.nan; o[tag, k] = a * 1e-4; tr = f.transform
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 600].reset_index(drop=True); return o, G


def centre(n): a, d, R = c.VIEW[n]; y, x = c.POS[n]; return y + d * np.cos(np.radians(a)) / 111200, x + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(y))), R


def at(G, n, h):
    """Pixels of the photographed slope n and their weights for the band h."""
    y, x, R = centre(n); k = np.flatnonzero(np.hypot((G.la - y) * 111200, (G.lo - x) * 111320 * np.cos(np.radians(y))) <= R); w = np.exp(-.5 * ((G.z.to_numpy()[k] - h) / 50) ** 2); return G.i.to_numpy()[k].astype(int), G.j.to_numpy()[k].astype(int), w / w.sum()


def photos():
    M = pd.concat([pd.read_pickle(G1("r14/**/ten.pkl")), pd.read_pickle(G1("r25/**/new.pkl"))], ignore_index=True); M["warm"], M["hr"], M["mon"], M["year"] = M.t0.dt.month.between(5, 10), M.t0.dt.hour, M.t0.dt.month, M.t0.dt.year; return M


def stations(o, G):
    """Mountain stations of Japan above 600 m: observed and mapped share by month (all hours)."""
    st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); st = st[(st.CTRY == "JA") & (st.e >= 600)]; ob = pd.concat([pd.read_pickle(G1("t5/**/new.pkl"))[["s", "t", "any"]], pd.read_pickle(G1("f6/**/any_pred.pkl"))[["s", "t", "any"]]]).drop_duplicates(["s", "t"]); ob["m"] = (ob.t + pd.Timedelta("9h")).dt.month; R = []
    for s in st.itertuples():
        d = np.hypot((G.la - s.lat) * 111.2, (G.lo - s.lon) * 91).to_numpy(); k = np.flatnonzero(d <= 2.5); q = ob[ob.s == s.s].groupby("m")["any"].agg(["mean", "size"])
        if not len(k) or len(q) < 12 or q["size"].min() < 100 or "SEFURI" in s.name: continue
        k = k[np.argmin(abs(G.z.to_numpy()[k] - s.e) + 60 * d[k])]; R.append(dict(name=s.name, z=s.e, obs=100 * q["mean"].to_numpy(), map=100 * o["base", "fog_by_month"][:, int(G.i.iloc[k]), int(G.j.iloc[k])]))
    return R


def use():
    """B: how right the map is for each kind of comparison, where no photograph was used."""
    o, G = base_maps(); M = photos(); D = M[M.hr.isin([9, 12, 15])]; H = {False: o["base", "fog_by_hour_nov-apr"], True: o["base", "fog_by_hour_may-oct"]}; MO = o["base", "fog_by_month"]; R = []
    for (n, w, h, hr), g in D.groupby(["cam", "warm", "h", "hr"]): i, j, v = at(G, n, h); R.append(dict(cam=n, warm=w, h=h, hr=hr, n=g.t.nunique(), photo=100 * g.seen.mean(), map=100 * float(H[w][hr // 3, i, j] @ v)))
    R = pd.DataFrame(R); W = R[R.warm]; P = W.groupby(["cam", "h"])[["photo", "map"]].mean().reset_index(); S = []
    for n, g in P.groupby("cam"): hs = np.sort(g.h.unique()); b = {"top": hs[-2:], "mid": np.array_split(hs, 3)[1]}; S += [dict(cam=n, part=k, z=v.mean(), **g[g.h.isin(v)][["photo", "map"]].mean()) for k, v in b.items()]
    S = pd.DataFrame(S); S["name"] = S.cam.map(NM); N = S[~S.cam.isin(FAR)]; print("OUT slopes, May-Oct 9-15 h (%)"); print(S.round(0).to_string(index=False)); T = N.groupby("cam")[["z", "photo", "map"]].mean(); st = stations(o, G); ST = pd.DataFrame([dict(name=v["name"], z=v["z"], photo=v["obs"][4:10].mean(), map=v["map"][4:10].mean()) for v in st]); print("OUT stations, May-Oct all hours (%)"); print(ST.round(1).to_string(index=False)); lin = lambda x, y: np.polyfit(x, y, 1)  # noqa: E731
    def between(t, tag):
        r = np.corrcoef(t.photo, t["map"])[0, 1]; e = np.sqrt(((t["map"] - t.photo) ** 2).mean()); sd = t.photo.std(); ry, rx = t.photo - np.polyval(lin(t.z, t.photo), t.z), t["map"] - np.polyval(lin(t.z, t["map"]), t.z); q = np.corrcoef(ry, rx)[0, 1]; L = {"mean": [], "elevation": [], "map": [], "map + elevation": []}; t = t.reset_index(drop=True)
        for k in range(len(t)):
            a = t.drop(k); b = t.loc[k]; L["mean"].append(a.photo.mean() - b.photo); L["elevation"].append(np.polyval(lin(a.z, a.photo), b.z) - b.photo); L["map"].append(b["map"] - b.photo); A = np.c_[np.ones(len(a)), a.z, a["map"]]; L["map + elevation"].append(np.r_[1, b.z, b["map"]] @ np.linalg.lstsq(A, a.photo, rcond=None)[0] - b.photo)
        print("OUT between places,", tag, "n", len(t), "r %.2f" % r, "root mean square error %.1f, spread of the observed %.1f" % (e, sd), "| after elevation r %.2f" % q, "| error with one left out:", {k: round(float(np.sqrt(np.mean(np.square(v)))), 1) for k, v in L.items()})
    between(T, "photographed slopes"); between(T.drop(index=[60]), "without Yakushima"); between(ST, "stations"); between(pd.concat([T.reset_index()[["z", "photo", "map"]], ST[["z", "photo", "map"]]]), "slopes and stations"); g = [(NM[n], np.polyfit(v.h, v.photo, 1)[0] * 100, np.polyfit(v.h, v["map"], 1)[0] * 100) for n, v in P[~P.cam.isin(FAR)].groupby("cam")]; print("OUT within one mountain, points per 100 m (photographs, map)", [(a, round(b, 1), round(d, 1)) for a, b, d in g], "correlation over the bands", {NM[n]: round(float(np.corrcoef(v.photo, v["map"])[0, 1]), 2) for n, v in P[~P.cam.isin(FAR)].groupby("cam")}); C = []
    for n, g in D[~D.cam.isin(FAR)].groupby("cam"):
        a = g.groupby(["mon", "hr"]).seen.mean().unstack().mean(1); k = g.groupby("mon").t.nunique(); a = a[k[a.index] >= 15]; hs = np.sort(g.h.unique()); V = np.array([MO[:, i, j] @ v for i, j, v in (at(G, n, h) for h in hs)]).mean(0) * 100; b = V[a.index - 1]; C.append(dict(name=NM[n], months=len(a), r=np.corrcoef(a, b)[0, 1], rw=np.corrcoef(a[a.index.isin(range(5, 11))], V[[m - 1 for m in a.index if 5 <= m <= 10]])[0, 1], err=np.abs((a - a.mean()) - (b - b.mean())).mean(), spread=a.std()))
    C = pd.DataFrame(C); print("OUT months within one slope (r: all months, rw: May-Oct, error of the monthly departures, spread)"); print(C.round(2).to_string(index=False)); print("OUT months at the stations", [(v["name"], round(float(np.corrcoef(v["obs"], v["map"])[0, 1]), 2)) for v in st if v["obs"].mean() > 2]); y = W[~W.cam.isin(FAR)].groupby(["cam", "hr"])[["photo", "map"]].mean().unstack(); print("OUT 9 to 15 h, May-Oct (photographs, map)", {NM[n]: (round(y.loc[n, ("photo", 15)] - y.loc[n, ("photo", 9)], 1), round(y.loc[n, ("map", 15)] - y.loc[n, ("map", 9)], 1)) for n in y.index}); Z = R[~R.cam.isin(FAR)]; print("OUT all cells: mean absolute error %.1f" % (Z["map"] - Z.photo).abs().groupby(Z.cam).mean().mean())
    Path("r25").mkdir(exist_ok=True); R.to_csv("r25/cells.csv", index=False)


def puzzle():
    """Z1, Z2 and the range (docs/REALFOG26_PLAN.md)."""
    o, G = base_maps(); M = photos(); D = M[M.hr.isin([9, 12, 15])].copy(); a = np.load(G1("k21o/**/improved.npz")); from scipy.spatial import cKDTree; tr = cKDTree(np.c_[a["la"], a["lo"]]); K = {}; V1 = {False: o["old", "fog_by_hour_nov-apr"], True: o["old", "fog_by_hour_may-oct"]}; mod = {60: 1, 58: 2, 59: 3, 101: 0}; from realfog6 import ramp
    for n in mod:
        for h in np.sort(D.h[D.cam == n].unique()):
            y, x, R = centre(n); k = np.flatnonzero(np.hypot((G.la - y) * 111200, (G.lo - x) * 111320 * np.cos(np.radians(y))) <= R); w = np.exp(-.5 * ((G.z.to_numpy()[k] - h) / 50) ** 2); w /= w.sum(); q = tr.query(np.c_[G.la.iloc[k], G.lo.iloc[k]])[1]; i, j = G.i.iloc[k].astype(int), G.j.iloc[k].astype(int)
            for wm in (False, True):
                for hh, hr in enumerate((9, 12, 15)): v = V1[wm][hr // 3, i, j]; s_ = a["shift"][mod[n], int(wm), hh, q]; r = ramp(G.z.to_numpy()[k].astype(float), "c"); K[n, h, wm, hr] = [float(si(lo(v) + d) @ w) for d in (0, -r, s_, s_ / 2)]
    NMK = ("v1.1", "no level", "new formula", "half way")
    def errs(g):
        o_ = []
        for (wm, hr), q in g.groupby(["warm", "hr"]):
            if q.t.nunique() < 8: continue
            hs = np.sort(q.h.unique())
            for b in (hs[-2:], np.array_split(hs, 3)[1]): y = q[q.h.isin(b)].groupby("h").seen.mean().mean(); o_.append([100 * abs(np.mean([K[q.cam.iloc[0], h, wm, hr][c_] for h in b]) - y) for c_ in range(4)])
        return np.mean(o_, 0)
    T, ch = [], {}
    for n in mod:
        g = D[D.cam == n]; full = errs(g); ch[n] = NMK[int(np.argmin(full))]; Y = []
        for yr in sorted(g.year.unique()):
            te = g[g.year == yr]
            if te.t.nunique() < 40 or g.year.nunique() < 2: continue
            k = int(np.argmin(errs(g[g.year != yr]))); e = errs(te); Y.append([e[0], e[2], e[k], k, yr])
        T.append(dict(name=NM[n], **{c_: v for c_, v in zip(NMK, full.round(1))}, chosen=ch[n], years=len(Y), y_v11=np.mean([v[0] for v in Y]), y_new=np.mean([v[1] for v in Y]), y_puzzle=np.mean([v[2] for v in Y]), picks=[NMK[v[3]] for v in Y]))
    T = pd.DataFrame(T); print("OUT Kyushu, error of every method with all years, the choice, and one year left out"); print(T.round(1).to_string(index=False)); m = T[["y_v11", "y_new", "y_puzzle"]].mean(); print("OUT Z1", m.round(2).to_dict(), bool(m.y_puzzle < min(m.y_v11, m.y_new))); F = pickle.load(open(G1("r14/**/fit.pkl"), "rb"))["A"]; F.update(pickle.load(open(G1("r25/**/new_fit.pkl"), "rb"))["A"]); print("OUT shifts of the hourly v1.1", {NM[n]: round(v, 2) for n, v in F.items()}); E = {}
    for n in (93, 97, 92, 80):
        g = D[(D.cam == n) & D.warm]; oth = [F[k] for k in (93, 97, 92) if k != n]
        def er(s_): v = si(lo(g.v11) + s_); hs = np.sort(g.h.unique()); return np.mean([100 * abs(v[g.h.isin(b)].groupby(g.h).mean().mean() - g[g.h.isin(b)].groupby("h").seen.mean().mean()) for b in (hs[-2:], np.array_split(hs, 3)[1])])
        E[n] = (er(0), er(np.mean(oth)), np.mean(oth)); print("OUT high Honshu,", NM[n], "v1.1 %.1f with the mean shift of the others (%.2f) %.1f" % (E[n][0], E[n][2], E[n][1]))
    e0, e1 = np.mean([E[n][0] for n in (93, 97, 92)]), np.mean([E[n][1] for n in (93, 97, 92)]); print("OUT Z2 %.1f -> %.1f" % (e0, e1), bool(e1 <= .8 * e0)); from scipy.stats import t as tt; A = dict(F); A[60] = float(np.nan); B = []; sh = np.load(G1("yk/**/arrays.npz"))["shift"][1].mean((0, 1)).mean(); A[60] = F[60] - sh; print("OUT Yakushima shift %.2f, after the correction %.2f" % (F[60], A[60])); U = {n: A[n] for n in (60, 58, 59, 101, 99, 93, 97, 92)}; U[68] = (A[68] + A[100]) / 2; v = np.array(list(U.values())); s0 = np.sqrt((v ** 2).mean()); print("OUT range: shifts", {NM[n]: round(x, 2) for n, x in U.items()}, "size %.2f" % s0, "68 %% +-%.2f, 95 %% +-%.2f" % (s0 * tt.ppf(.84, len(v)), s0 * tt.ppf(.975, len(v))), "mean %.2f" % v.mean()); I = []
    for n in U: r = np.array([x for k, x in U.items() if k != n]); s1 = np.sqrt((r ** 2).mean()); I.append((abs(U[n]) <= s1 * tt.ppf(.84, len(r)), abs(U[n]) <= s1 * tt.ppf(.975, len(r))))
    print("OUT one mountain left out: inside 68 %%: %d, inside 95 %%: %d of %d" % (*np.sum(I, 0), len(I)))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
