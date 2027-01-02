"""Stage 32: the puzzle, mountain by mountain (docs/REALFOG32_PLAN.md). stations | night | order | (assembly in v12base.py)"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); si = lambda x: 1 / (1 + np.exp(-x)); ramp = lambda z: .755 * np.clip((np.asarray(z, float) - 400) / 600, 0, 1)  # noqa: E731,E702


def table():
    """Every mountain station with the prediction of v1.1's formula learned without that mountain, with the level of Japan where it applies."""
    A = pd.read_pickle(G1("f6/**/any_pred.pkl")); A["s"] = A.s.astype(str); g = pd.concat([pd.read_pickle(f) for f in (*glob.glob("p3s/**/st.pkl", recursive=True), *glob.glob("p5/**/st.pkl", recursive=True), *glob.glob("p6/**/st.pkl", recursive=True))]); g["s"] = g.s.astype(str); g = g.drop_duplicates("s").set_index("s"); A["e"], A["ja"] = A.s.map(g.e), A.s.map(g.CTRY).eq("JA"); j = A.t + pd.Timedelta("9h"); A["h"], A["y"], A["half"] = j.dt.hour, j.dt.year, np.where(j.dt.month.between(5, 10), "May-Oct", "Nov-Apr"); A["obs"] = A["any"].astype(float); A["p"] = np.where(A.ja, si(lo(A.p0) + ramp(A.e.fillna(0))), A.p0); return A, g


def err(x, c, k=30): q = x.groupby(["half", "h"]).agg(n=("obs", "size"), o=("obs", "mean"), p=(c, "mean")); q = q[q.n >= k]; return 100 * (q.p - q.o).abs().mean()


def delta(x): m = x.groupby("half")[["obs", "p"]].mean(); return (lo(m.obs) - lo(m.p)).to_dict()


def move(x, d): m = x.groupby(["half", "h"]).p.transform("mean"); return x.p * si(lo(m) + x.half.map(d).astype(float)) / m


def stations():
    A, g = table(); R = {}
    for s, x in A[A.ja].groupby("s"):
        n = str(g.name.get(s)); e = float(g.e.get(s, np.nan)); c = x.groupby("half").obs.agg(["size", "sum"])
        if not e >= 600 or len(c) < 2 or (c["size"] < 150).any() or (c["sum"] < 5).any(): print("OUT not used:", n, "height", e, c.to_dict("index")); continue
        r = []
        for a in (1, 0): tr, te = x[x.y % 2 == a], x[x.y % 2 != a]; r.append((err(te, "p", 15), err(te.assign(q=move(te, delta(tr))), "q", 15)))
        ok = all(b < a for a, b in r) and np.mean([a - b for a, b in r]) >= .3; d = delta(x); m = 100 * x.groupby("half")[["obs", "p"]].mean(); print("OUT S", n, "%.0f m" % e, "years %d-%d" % (x.y.min(), x.y.max()), "hours", len(x), "| observed and v1.1:", {k: (round(v.obs, 1), round(v.p, 1)) for k, v in m.iterrows()}, "| shift", {k: round(v, 2) for k, v in d.items()}, "| other years: " + "; ".join("%.2f -> %.2f" % v for v in r), "PASS" if ok else "FAIL"); R[s] = dict(name=n, e=e, lat=float(g.lat[s]), lon=float(g.lon[s]), d=d, ok=bool(ok), err=[list(v) for v in r])
    Path("o32").mkdir(exist_ok=True); json.dump(R, open("o32/stations.json", "w"))


def night():
    A, g = table(); f = A.groupby("s").obs.mean(); A = A[A.s.isin(f.index[f >= .03])]; q = A.groupby(["s", "half", "h"]).agg(n=("obs", "size"), o=("obs", "sum"), p=("p", "mean")).reset_index(); q = q[q.n >= 30]; q["o"] = (q.o + .5) / (q.n + 1); q["day"] = q.h.isin([9, 12, 15]); d = q[q.day].groupby(["s", "half"]).agg(k=("h", "size"), o=("o", "mean"), p=("p", "mean")); d = d[d.k >= 2]; d["d"] = lo(d.o) - lo(d.p); N = q[~q.day].merge(d[["d"]].reset_index(), on=["s", "half"]); N["r"] = lo(N.o) - lo(N.p); N["w"] = 1 / N.groupby(["s", "half"]).h.transform("size"); fit = lambda x: float((x.w * x.d * x.r).sum() / (x.w * x.d ** 2).sum()); N["q"] = np.nan  # noqa: E731
    for s in N.s.unique(): te = N.s == s; N.loc[te, "q"] = si(lo(N.p[te]) + fit(N[~te]) * N.d[te])
    N["e0"], N["e1"] = 100 * (N.p - N.o).abs(), 100 * (N.q - N.o).abs(); m = N.groupby(["s", "half"])[["e0", "e1", "d"]].mean().reset_index(); k = fit(N); N1 = m.e1.mean() <= .9 * m.e0.mean(); N2 = (m.e1 < m.e0).mean() >= .6; print("OUT N stations", m.s.nunique(), "station x half-years", len(m), "| k %.2f" % k, "| night error %.2f -> %.2f points" % (m.e0.mean(), m.e1.mean()), bool(N1), "| better in %.0f %%" % (100 * (m.e1 < m.e0).mean()), bool(N2)); rng = np.random.default_rng(0); S = N.s.unique(); b = [fit(pd.concat([N[N.s == s] for s in rng.choice(S, len(S))])) for _ in range(500)]; print("OUT k 95 %", np.quantile(b, [.025, .975]).round(2).tolist()); print("OUT by hour\\n" + N.groupby("h").agg(n=("r", "size"), d=("d", "mean"), r=("r", "mean"), e0=("e0", "mean"), e1=("e1", "mean")).round(2).to_string()); J = N[N.s.map(g.CTRY).eq("JA")].assign(name=lambda v: v.s.map(g.name)); print("OUT Japan\\n" + J.groupby(["name", "half"])[["d", "r", "e0", "e1"]].mean().round(2).to_string()); print("OUT half-years", m.groupby("half")[["e0", "e1"]].mean().round(2).to_dict("index")); Path("o32").mkdir(exist_ok=True); json.dump(dict(k=k, ok=bool(N1 and N2)), open("o32/night.json", "w"))


def order():
    """R: the stable pairs of the other session (kyu50, year left out) on the 500 m cells of RealFog."""
    import rasterio
    from pyproj import Transformer
    P = pd.read_csv(G1("k50/**/predictions.csv")); print("OUT columns", list(P.columns), len(P)); print(P.head(3).to_string()); w = pd.read_csv(G1("candidate/**/windows.csv")).set_index("site"); P = P[P["mode"] == "loyo"].melt(id_vars=["panel", "site", "year", "cell", "obs"], value_vars=["v12", "stable_pairs"], var_name="model", value_name="pred").drop_duplicates(["site", "year", "cell", "model"]).reset_index(drop=True)
    with rasterio.open(G1("candidate/**/*.tif")) as g: r = P.site.map(w.row).astype(int) + P.cell.astype(int) // 201; c = P.site.map(w.col).astype(int) + P.cell.astype(int) % 201; X, Y = g.xy(r.to_numpy(), c.to_numpy()); la = Transformer.from_crs(g.crs, 4326, always_xy=True).transform(np.array(X), np.array(Y)); z = g.read(4)[r.to_numpy(), c.to_numpy()]
    P["i"], P["j"], P["z"] = np.floor((46 - la[1]) / .005).astype(int), np.floor((la[0] - 122) / .005).astype(int), z; col = [v for v in ("panel", "site", "year", "model", "i", "j") if v in P]; q = P.groupby(col).agg(n=("cell", "size"), obs=("obs", "mean"), pred=("pred", "mean"), z=("z", "mean")).reset_index(); q = q[q.n >= 3]; R = []
    for (s, y, m), x in q.groupby(["site", "year", "model"]):
        x = x.drop_duplicates(["i", "j"]); a, b = np.triu_indices(len(x), 1); o, p, h = x.obs.to_numpy(), x.pred.to_numpy(), x.z.to_numpy(); k = (abs(h[a] - h[b]) <= 50) & (abs(o[a] - o[b]) > 1e-9); t = (p[a] - p[b])[k] * (o[a] - o[b])[k]; R.append(dict(site=s, year=y, model=m, cells=len(x), pairs=int(k.sum()), mae=(abs(o - p)).mean() * (100 if o.max() <= 1 else 1), rank=100 * np.where(abs(t) < 1e-12, .5, t > 0).mean() if k.any() else np.nan))
    R = pd.DataFrame(R).pivot(index=["site", "year"], columns="model", values=["cells", "pairs", "mae", "rank"]); print(R.round(2).to_string()); ok = {}
    for s, x in R.groupby(level=0): a, b = x["mae"], x["rank"]; y = (a.stable_pairs <= a.v12 + 1e-9) & (b.stable_pairs >= b.v12 - 1e-9); ok[s] = bool(a.stable_pairs.mean() < a.v12.mean() and b.stable_pairs.mean() > b.v12.mean() and y.mean() >= 2 / 3); print("OUT R", s, "years", len(x), "error %.2f -> %.2f" % (a.v12.mean(), a.stable_pairs.mean()), "rank %.1f -> %.1f" % (b.v12.mean(), b.stable_pairs.mean()), "years not worse %.2f" % y.mean(), "PASS" if ok[s] else "FAIL")
    Path("o32").mkdir(exist_ok=True); json.dump(ok, open("o32/order.json", "w"))


def dawn():
    """Not for the decision: photographs at 6 and 18 h (May-October), v1.1 and v1.1 with the day shift of the same slope (other years) times k."""
    import realfog11 as m
    k = json.load(open(G1("o32/**/night.json")))["k"]; D = pd.concat([pd.read_pickle(G1(f)) for f in ("r14/**/ten.pkl", "r25/**/new.pkl", "r27/**/new.pkl")], ignore_index=True); D = D[D.t0.dt.month.between(5, 10) & ~D.cam.isin([80, 74])]; D["hr"], D["y"] = D.t0.dt.hour, D.t0.dt.year; print("OUT photographs by hour", D.drop_duplicates(["cam", "t0"]).hr.value_counts().sort_index().to_dict()); R = []
    for n, g in D.groupby("cam"):
        for y, te in g[g.hr.isin([6, 18])].groupby("y"):
            tr = g[g.hr.isin([9, 12, 15]) & (g.y != y)]
            if not len(tr) or te.t0.nunique() < 10: continue
            F = m.fit(tr); h = np.clip(te.h.to_numpy(float), *F["r"]); d = np.mean([m.delta(F["p"], True, q, h, F["mid"]) for q in (9, 12, 15)], 0); te = te.assign(new=si(lo(te.v11) + k * d), d=d); R.append(te.groupby(["hr", "h"]).agg(n=("seen", "size"), o=("seen", "mean"), p=("v11", "mean"), q=("new", "mean"), d=("d", "mean")).reset_index().assign(cam=n, y=y))
    R = pd.concat(R); R = R[R.n >= 10]; R["e0"], R["e1"] = 100 * (R.p - R.o).abs(), 100 * (R.q - R.o).abs(); q = R.groupby(["hr", "cam"])[["o", "p", "q", "d", "e0", "e1"]].mean(); q[["o", "p", "q"]] *= 100; print("OUT by hour and camera\n" + q.round(2).to_string()); print("OUT 6 and 18 h: " + str(q.groupby("hr")[["e0", "e1"]].mean().round(2).to_dict("index")))


CAMS = {60: "Yakushima", 58: "Aso", 59: "Kirishima", 101: "Kuju", 68: "Karasugasen", 100: "Daisenji", 99: "Hiruzen", 93: "Hotaka", 97: "Hiuchi", 92: "Hiuchigatake", 83: "Tateyama"}


def photos():
    D = pd.concat([pd.read_pickle(G1(f)) for f in ("r14/**/ten.pkl", "r25/**/new.pkl", "r27/**/new.pkl")], ignore_index=True); D = D[D.cam.isin(CAMS)].drop_duplicates(["cam", "t0", "h"]).copy(); D["hr"], D["y"], D["warm"] = D.t0.dt.hour, D.t0.dt.year, D.t0.dt.month.between(5, 10); return D


def direct():
    """D: 6 and 18 h fitted to their own photographs, against the day shift times k; the year scored is left out."""
    import realfog11 as m
    k = json.load(open(G1("o32/**/night.json")))["k"]; D = photos(); D = D[D.warm]; print("OUT photographs at 6 and 18 h by month", D[D.hr.isin([6, 18])].drop_duplicates(["cam", "t0"]).t0.dt.month.value_counts().sort_index().to_dict()); R = []
    for n, g in D.groupby("cam"):
        for y, te in g[g.hr.isin([6, 18])].groupby("y"):
            tr = g[g.y != y]; day = tr[tr.hr.isin([9, 12, 15])]
            if not len(day) or not tr.hr.isin([6, 18]).any() or te.t0.nunique() < 10: continue
            F, F5 = m.fit(day), m.fit(tr); h = np.clip(te.h.to_numpy(float), *F["r"]); a = k * np.mean([m.delta(F["p"], True, q, h, F["mid"]) for q in (9, 12, 15)], 0); b = m.delta(F5["p"], True, te.hr.to_numpy(), np.clip(te.h.to_numpy(float), *F5["r"]), F5["mid"]); R.append(te.assign(ext=si(lo(te.v11) + a), own=si(lo(te.v11) + b)).groupby(["hr", "h"]).agg(n=("seen", "size"), o=("seen", "mean"), v11=("v11", "mean"), ext=("ext", "mean"), own=("own", "mean")).reset_index().assign(cam=CAMS[n], y=y))
    R = pd.concat(R); R = R[R.n >= 10]; E = R[["hr", "cam", "y"]].copy()
    for c in ("v11", "ext", "own"): E[c] = 100 * (R[c] - R.o).abs()
    q = E.groupby(["hr", "cam", "y"])[["v11", "ext", "own"]].mean().groupby(["hr", "cam"]).mean(); print("OUT\n" + q.round(2).to_string()); m_ = q.groupby("hr").mean(); ok = bool((m_.own < m_.ext).all()); print("OUT D", m_.round(2).to_dict("index"), ok); json.dump(dict(ok=ok), open("o32/direct.json", "w"))


LAY = ("fog_by_hour_nov-apr", "fog_by_hour_may-oct", "fog_without_rain_by_hour_nov-apr", "fog_without_rain_by_hour_may-oct", "fog_by_month", "fog_without_rain_by_month", "fog", "fog_without_rain"); SEA = ((0, "nov-apr"), (1, "may-oct")); WARM, COLD = np.arange(4, 10), np.r_[0:4, 10:12]; DAY, NIGHT = [3, 4, 5], [0, 1, 2, 6, 7]; q4 = lambda v: np.round(np.clip(v, 0, 1), 4)  # noqa: E731


def grid(): G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 600].reset_index(drop=True); return G, G.i.to_numpy(int), G.j.to_numpy(int), G.z.to_numpy(float)


def load(pat): import v12base as b; return {k: b.rd(G1(pat.format(k))) for k in LAY}


def put(A, i, j, sh):
    """Add shifts in log-odds (half-year: 8 hours x pixels) and carry them to rain-free fog, months, half-years and year."""
    g = lambda t: A[t][0][:, i, j].astype(float) * 1e-4; M, D = g("fog_by_month"), g("fog_without_rain_by_month"); N = M.copy(); ch = np.zeros(len(i), bool)  # noqa: E731
    for h, s in SEA:
        old, dry = g("fog_by_hour_" + s), g("fog_without_rain_by_hour_" + s); new = np.where(sh[h] == 0, old, q4(si(lo(old) + sh[h]))); c = (new != old).any(0); ch |= c; A["fog_by_hour_" + s][0][:, i, j] = np.rint(new * 1e4); A["fog_without_rain_by_hour_" + s][0][:, i, j] = np.rint(np.where(new == old, dry, np.minimum(new, q4(dry * np.divide(new, old, out=np.ones_like(old), where=old > 0)))) * 1e4); ix = WARM if h else COLD; x = M[ix]; goal = np.clip(x.mean(0) + (new - old).mean(0), 1e-4, 1 - 1e-4); a, b = np.full(len(i), -20.), np.full(len(i), 20.)
        for _ in range(45): m = (a + b) / 2; low = si(lo(x) + m).mean(0) < goal; a, b = np.where(low, m, a), np.where(low, b, m)
        N[ix] = np.where(c, q4(si(lo(x) + m)), x)
    E = np.where(N == M, D, np.minimum(N, q4(D * np.divide(N, M, out=np.ones_like(M), where=M > 0)))); A["fog_by_month"][0][:, i, j] = np.rint(N * 1e4); A["fog_without_rain_by_month"][0][:, i, j] = np.rint(E * 1e4)
    for t, v in (("fog", N), ("fog_without_rain", E)): x = g(t); A[t][0][:, i, j] = np.rint(np.where(ch, q4(np.stack([v[WARM].mean(0), v[COLD].mean(0), v.mean(0)])), x) * 1e4)
    return ch


def save(A, name):
    import rasterio as rio
    for k, (x, pr, de, sc, tg, _) in A.items():
        with rio.open(name.format(k), "w", **pr) as f:
            f.write(x); f.scales = sc; f.update_tags(**{a: b for a, b in tg.items() if a != "AREA_OR_POINT"})
            for n, t in enumerate(de, 1):
                if t: f.set_band_description(n, t)


def reach(G, z, S): d = 111.2 * np.hypot(G.la.to_numpy() - S["lat"], (G.lo.to_numpy() - S["lon"]) * np.cos(np.radians(S["lat"]))); return np.clip((5 - d) / 2, 0, 1) * np.clip((400 - abs(z - S["e"])) / 200, 0, 1)


def outside():
    """Published fog frequencies at mountains no piece has used (docs/REALFOG33_PLAN.md) against the map v1.1; Akagi as a piece. Positions are read from the tables and scripts of the other branch."""
    import re
    G, i, j, z = grid(); T = load("v11true/**/RealFog_Japan_v1.1_{}.tif"); C = pd.read_csv(G1("rf55/**/catalog.csv")).set_index("site"); num = lambda t, k: float(eval(re.search(k + r"=([0-9+/.*()]+)", t)[1])); rk = next(l for l in open("rfs/rf65.py") if "Rokko_2005" in l and "lat=" in l); vc = next(l for l in open("rfs/rf65.py") if "Akagi_1994_visitor" in l and "lat=" in l); ya = next(l for l in open("rfs/rf68.py") if "Yashima_9JST" in l and "lat=" in l); su = open("rfs/rf72b.py").read(); P = dict(Oyama=(C.lat["Tanzawa_Oyama"], C.lon["Tanzawa_Oyama"]), Akagi=(C.lat["Akagi"], C.lon["Akagi"]), Akagi_visitor=(num(vc, "lat"), num(vc, "lon")), Rokko=(num(rk, "lat"), num(rk, "lon")), Yashima=(num(ya, "lat"), num(ya, "lon")), Sugadaira=(num(su, "LAT"), num(su, "LON")))  # noqa: E731
    r, c = (lambda n: int((46 - P[n][0]) / .005)), (lambda n: int((P[n][1] - 122) / .005)); zz = {(a, b): v for a, b, v in zip(i, j, z)}; g = lambda k, n: T[k][0][:, r(n), c(n)].astype(float) * 1e-4; W = np.array([31, 30, 31, 31, 30, 31, 30]); may_nov = lambda n: float(np.average(g("fog_by_month", n)[4:11], weights=W)); M = {}  # noqa: E731
    for n in P: assert (r(n), c(n)) in zz, n; print("OUT", n, "pixel height %.0f m" % zz[r(n), c(n)], "| fog May-Oct, Nov-Apr, year", (100 * g("fog", n)).round(1).tolist())
    M["Oyama"] = [(.300, g("fog", "Oyama")[2])]; M["Rokko"] = [(.1615, g("fog", "Rokko")[2])]; M["Yashima"] = [(.2992, g("fog_by_hour_may-oct", "Yashima")[3]), (.1244, g("fog_by_hour_nov-apr", "Yashima")[3])]; M["Sugadaira"] = [(.0226, g("fog_without_rain", "Sugadaira")[2])]; M["Akagi"] = [(.1434, may_nov("Akagi")), (.157, (may_nov("Akagi") + may_nov("Akagi_visitor")) / 2)]; H = {n: float(np.mean([lo(o) - lo(m) for o, m in v])) for n, v in M.items()}
    for n, v in M.items(): print("OUT outside", n, "observed and map", [(round(100 * o, 1), round(100 * float(m), 1)) for o, m in v], "difference %.2f" % H[n])
    (o2, m2), (o1, m1) = M["Akagi"]; d1, d2 = float(lo(o1) - lo(m1)), float(lo(o2) - lo(m2)); a, b = abs(m2 - o2), abs(si(lo(m2) + d1) - o2); e, f = abs(m1 - o1), abs(si(lo(m1) + d2) - o1); ok = bool(b <= a / 2 and f <= e / 2); print("OUT X Akagi: shift from 1994-98 on 2009-16: %.1f -> %.1f points; the other way %.1f -> %.1f" % (100 * a, 100 * b, 100 * e, 100 * f), ok); d = (d1 + d2) / 2; mo = pd.read_csv("rfs/akagi.csv").groupby("month")["observed"].mean(); q = g("fog_by_month", "Akagi")[mo.index.to_numpy() - 1]; print("OUT   months of 2009-16, mean absolute difference %.1f -> %.1f points (May to October %.1f -> %.1f)" % tuple(100 * v for v in (abs(q - mo).mean(), abs(si(lo(q) + d) - mo).mean(), abs(q - mo)[:6].mean(), abs(si(lo(q) + d) - mo)[:6].mean())))
    B = pd.read_csv(G1("rf60/**/observed_vs_frozen.csv")); B = B[(B.endpoint == "lowvis") & (B.panel == "1991_2020_normals")]; print("OUT stations of the other branch, year: observed, map", {n: (round(100 * x.observed.mean(), 2), round(100 * x.v12.mean(), 2), len(x)) for n, x in B.groupby("name")}); BA = {n.title(): float(lo(x.observed.mean()) - lo(x.v12.mean())) for n, x in B.groupby("name") if n.upper().startswith(("MATSU", "SUWA", "KAWAGU"))}; print("OUT basins, difference", {n: round(v, 2) for n, v in BA.items()}); json.dump(dict(habit=H, basin=BA, obs={n: [(float(o), float(m)) for o, m in v] for n, v in M.items()}, akagi=dict(name="Akagi", lat=float(P["Akagi"][0]), lon=float(P["Akagi"][1]), e=1500., d={"May-Oct": d}, ok=ok)), open("o32/outside.json", "w"))


def under():
    """Before the photographs: the Aso half-way piece carried to the night, then the stations that passed."""
    G, i, j, z = grid(); T, A = load("v11true/**/RealFog_Japan_v1.1_{}.tif"), load("v11/RealFog_Japan_v1.1_{}.tif"); k = json.load(open(G1("o32/**/night.json")))["k"]; S = json.load(open(G1("o32/**/stations.json"))); pc = np.load("yk/pieces.npz"); aso = pc["aso"] > 0; assert (pc["i"] == i).all() and (pc["j"] == j).all(); sh, W = {}, np.zeros(len(z)); g = lambda D, h: lo(D["fog_by_hour_" + h][0][:, i, j] * 1e-4)  # noqa: E731
    tab, _ = table(); hb = [0, 3, 6, 9, 12, 15, 18, 21]
    for s, v in S.items():                                                                     # the third condition of S, on the map itself
        d = 111.2 * np.hypot(G.la - v["lat"], (G.lo - v["lon"]) * np.cos(np.radians(v["lat"]))); q = np.flatnonzero(d <= 2.5); q = q[np.argsort(abs(z[q] - v["e"]) + 40 * d.to_numpy()[q])[:5]]; u = tab[(tab.s == s) & (tab.y >= 1991)]; u = u if len(u) and (u.groupby("half").size().reindex(["May-Oct", "Nov-Apr"]).fillna(0) >= 150).all() else tab[tab.s == s]; v["since"] = int(u.y.min()); u = u.groupby(["half", "h"]).obs.agg(["mean", "size"]); u = u[u["size"] >= 30]["mean"]; e0, e1 = [], []
        for h, r in SEA:
            o = u.loc["May-Oct" if h else "Nov-Apr"]; pk = [hb.index(t) for t in o.index]; f0 = g(A, r)[pk][:, q].mean(1); w = g(T, r)[pk][:, q].mean(1); e0.append(100 * abs(si(f0) - o).mean()); e1.append(100 * abs(si(w + v["d"]["May-Oct" if h else "Nov-Apr"]) - o).mean())
        v["habit"] = float(np.mean([lo(u.loc["May-Oct" if h else "Nov-Apr"].mean()) - lo(si(g(T, r)[[hb.index(t) for t in u.loc["May-Oct" if h else "Nov-Apr"].index]][:, q]).mean()) for h, r in SEA])); v["map"] = [float(np.mean(e0)), float(np.mean(e1))]; print("OUT S3", v["name"], "since", v["since"], "map against the station, half-year x hour: %.2f -> %.2f" % tuple(v["map"]), "| other years", v["ok"]); v["ok"] = bool(v["ok"] and v["map"][1] < v["map"][0])
    json.dump(S, open(G1("o32/**/stations.json"), "w")); U = json.load(open("o32/outside.json"))["akagi"]; EX = np.zeros(len(z))
    for h, s in SEA:
        cur = g(A, s) - g(T, s); x = np.zeros((8, len(z))); 
        for v in S.values():
            if v["ok"]: w = reach(G, z, v); x += w * (v["d"]["May-Oct" if h else "Nov-Apr"] - cur - x); W = np.maximum(W, w)
        if U["ok"] and h: w = reach(G, z, U); x += w * (U["d"]["May-Oct"] - cur - x); EX = w
        sh[h] = x
    print("OUT published piece", U["name"], U["ok"], "pixels", int((EX > 0).sum()), "full", int((EX >= 1).sum()))
    for v in S.values():
        w = reach(G, z, v); print("OUT station piece", v["name"], "used" if v["ok"] else "not used", "pixels", int((w > 0).sum()), "full", int((w >= 1).sum()))
    ch = put(A, i, j, sh); save(A, "v11/RealFog_Japan_v1.1_{}.tif"); np.savez_compressed("o32/under.npz", i=i, j=j, station=W, aso=aso, outside=EX); print("OUT under: pixels changed", int(ch.sum()), "| Aso outside the station, night untouched", bool((sh[1][NIGHT][:, aso & (W == 0)] == 0).all()))


def over():
    """After the photographs of 9, 12 and 15 h: 6 and 18 h from their own photographs (May-October), the other night hours from the day shift times k, the order within the slope where it passed; layers of method and range; checks."""
    import cloudline as c, realfog11 as m, rasterio as rio, v12base as b
    from scipy.stats import t as tt
    G, i, j, z = grid(); la, ln = G.la.to_numpy(), G.lo.to_numpy(); T, B, A = load("v11true/**/RealFog_Japan_v1.1_{}.tif"), load("v11/RealFog_Japan_v1.1_{}.tif"), load("rc12/RealFog_Japan_v1.2-rc1_{}.tif"); k = json.load(open(G1("o32/**/night.json")))["k"]; own = json.load(open(G1("o32/**/direct.json")))["ok"]; S = json.load(open(G1("o32/**/stations.json"))); X0 = json.load(open("o32/outside.json")); g = lambda D, h: lo(D["fog_by_hour_" + h][0][:, i, j] * 1e-4); D = photos(); sh, den, s5 = {}, np.zeros(len(z)), np.zeros((2, len(z))); lev, yr = {}, {}  # noqa: E731
    for n, nm in CAMS.items():
        a, d, _ = c.VIEW[n]; y, x = c.POS[n]; x += d * np.sin(np.deg2rad(a)) / (111320 * np.cos(np.deg2rad(y))); y += d * np.cos(np.deg2rad(a)) / 111200; q = D[D.cam == n]; F = m.fit(q[q.hr.isin([9, 12, 15])]); lev[nm] = m.level(F, q[q.hr.isin([9, 12, 15])]); w5 = q[q.warm]; F5 = m.fit(w5); r = F5["r"]; near = m.near(np.hypot(111.2 * (la - y), 111.32 * np.cos(np.deg2rad(y)) * (ln - x))) * ((z >= r[0] - 25) & (z < r[1] + 25)); den += near
        for e, hr in enumerate((6, 18)): s5[e] += near * m.delta(F5["p"], True, hr, np.clip(z, *r), F5["mid"])
        o = q[q.hr.isin([9, 12, 15])].groupby(["y", "warm", "hr", "h"])[["seen", "v11"]].mean().reset_index(); v = o.groupby("y")[["seen", "v11"]].mean(); yr[nm] = (lo(v.seen) - lo(v.v11)).to_numpy()
    s5 /= np.maximum(1, den); near = np.minimum(1, den); w0 = b.rd("rc12/RealFog_Japan_v1.2-rc1_photo_weight.tif"); PW = np.where(w0[0] == 65535, 0, w0[0])[:, i, j] * 1e-4; yq = np.load("yk/rc.npz"); YK = np.zeros(A["fog"][0].shape[1:], bool); YK[yq["r"], yq["c"]] = True; YK = YK[i, j]
    for h, s in SEA:
        inc, tot = g(A, s) - g(B, s), g(A, s) - g(T, s); x = np.zeros((8, len(z))); wp = PW[0 if h else 1]; x[NIGHT] = np.where(YK, k * inc[DAY].mean(0), wp * (k * tot[DAY].mean(0) - tot[NIGHT]))
        if h and own: x[2], x[6] = near * (s5[0] - tot[2]), near * (s5[1] - tot[6])
        sh[h] = x
    put(A, i, j, sh); O = Path("v13"); O.mkdir(exist_ok=True); save(A, "v13/RealFog_Japan_v1.3-rc2_{}.tif"); un = np.load("o32/under.npz"); yq = np.load("yk/rc.npz"); yk = np.zeros(A["fog"][0].shape[1:], bool); yk[yq["r"], yq["c"]] = True; yk = yk[i, j]; w0 = b.rd("rc12/RealFog_Japan_v1.2-rc1_photo_weight.tif"); pw = np.where(w0[0] == 65535, 0, w0[0])[:, i, j].max(0) * 1e-4; code = np.ones(len(z), np.uint8) + 2 * (pw > 0) + 4 * yk + 8 * un["aso"] + 16 * (un["station"] > 0) + 32 * (un["outside"] > 0)
    sl = {n: lev[n] for n in ("Yakushima", "Kirishima", "Kuju", "Hotaka", "Hiuchi", "Hiuchigatake", "Tateyama")}; st_ = {v["name"]: v["habit"] for v in S.values()}; ou = X0["habit"]; off = {**sl, "Daisen": float(np.mean([lev[n] for n in ("Karasugasen", "Daisenji", "Hiruzen")])), "Aso": float(np.mean([lev["Aso"], next(v for n, v in st_.items() if n.startswith("ASO"))])), **{n: v for n, v in st_.items() if not n.startswith("ASO")}, **X0["basin"], **ou}; rms = lambda v: float(np.sqrt(np.mean(np.square(list(v))))); inside = lambda ns, q, pool=None: [abs(off[n]) <= tt.ppf(q, len(pool or off) - 1) * rms(v for m_, v in (pool or off).items() if m_ != n) for n in ns]  # noqa: E731
    s0 = rms(off.values()); n_ = len(off); i68, i95 = inside(off, .84), inside(off, .975); u68, u95 = inside(ou, .84), inside(ou, .975); print("OUT habits of the mountains in v1.1 (log-odds)", {n: round(v, 2) for n, v in off.items()}); print("OUT mountains %d, size %.2f; without the basins %.2f, the five published alone %.2f" % (n_, s0, rms(v for n, v in off.items() if n not in X0["basin"]), rms(ou.values()))); G1_, G2_ = np.mean(i68) >= .6 and np.mean(i95) >= .9, sum(u68) >= 3 and sum(u95) >= 4; print("OUT G1 inside two thirds %d, 95 %% %d of %d" % (sum(i68), sum(i95), n_), bool(G1_)); print("OUT G2 published alone: two thirds %d, 95 %% %d of 5" % (sum(u68), sum(u95)), dict(zip(ou, u68)), bool(G2_)); dof = n_
    if not G2_: s0, dof = rms(ou.values()), len(ou)
    s1 = .27; print("OUT used: size %.2f, degrees of freedom %d, multiplier %.2f and %.2f; fitted places %.2f" % (s0, dof, tt.ppf(.84, dof), tt.ppf(.975, dof), s1)); p2 = np.where(w0[0] == 65535, 0, w0[0])[:, i, j] * 1e-4; w = np.stack([np.max([p2[0], un["station"], un["outside"]], 0), np.maximum(p2[1], un["station"])]); w = np.concatenate([w, w.mean(0)[None]]); sd = np.sqrt((w * s1) ** 2 + ((1 - w) * s0) ** 2); f = A["fog"][0][:, i, j] * 1e-4; f0 = tt.ppf(.84, dof); pr = {**A["fog"][1], "count": 6}; x = np.full((6, *yk_shape(A)), 65535, np.uint16)
    for n in range(3): x[2 * n][i, j], x[2 * n + 1][i, j] = np.rint(1e4 * si(lo(f[n]) - f0 * sd[n])), np.rint(1e4 * si(lo(f[n]) + f0 * sd[n]))
    with rio.open("v13/RealFog_Japan_v1.3-rc2_range68.tif", "w", **pr) as r_: r_.write(x); r_.scales = [1e-4] * 6; [r_.set_band_description(n + 1, t) for n, t in enumerate(("May-Oct low", "May-Oct high", "Nov-Apr low", "Nov-Apr high", "year low", "year high"))]
    for nm, v, de in (("uncertainty_logodds", sd, "one standard deviation of the habit of the mountain, log-odds"), ("local_weight", w, "strength of local photographs or station, 0-1")):
        x = np.full((3, *yk_shape(A)), 65535, np.uint16); x[:, i, j] = np.rint(v * 1e4)
        with rio.open(f"v13/RealFog_Japan_v1.3-rc2_{nm}.tif", "w", **{**pr, "count": 3}) as r_: r_.write(x); r_.scales = [1e-4] * 3; r_.update_tags(DESCRIPTION=de); [r_.set_band_description(n + 1, t) for n, t in enumerate(("May-Oct", "Nov-Apr", "year"))]
    f1 = b.rd(G1("v11true/**/RealFog_Japan_v1.1_flag.tif")); x = np.zeros(yk_shape(A), np.uint8); x[i, j] = code
    with rio.open("v13/RealFog_Japan_v1.3-rc2_method.tif", "w", **{**f1[1], "dtype": "uint8", "nodata": 0}) as r_: r_.write(x, 1); r_.set_band_description(1, "sum of 1 v1.1, 2 photographs, 4 Yakushima, 8 Aso, 16 station, 32 published fog sensor (Akagi)")
    with rio.open("v13/RealFog_Japan_v1.3-rc2_flag.tif", "w", **f1[1]) as r_: r_.write(f1[0]); [r_.set_band_description(n + 1, t) for n, t in enumerate(f1[2]) if t]
    np.savez_compressed("o32/over.npz", code=code, w=w, sd=sd); json.dump(dict(k=k, s0=s0, s1=s1, f68=f0, f95=float(tt.ppf(.975, dof)), off=off), open("v13/pieces.json", "w"), ensure_ascii=False, indent=1)


def yk_shape(A): return A["fog"][0].shape[1:]


def audit():
    import rasterio as rio, v12base as b
    G, i, j, z = grid(); T, V, A = load("v11true/**/RealFog_Japan_v1.1_{}.tif"), load("pub/**/RealFog_Japan_v1.2_{}.tif"), load("v13/RealFog_Japan_v1.3-rc2_{}.tif"); o = np.load("o32/over.npz"); code = o["code"]; x = {k: A[k][0][:, i, j] for k in LAY}; miss = all(np.array_equal(A[k][0] == 65535, T[k][0] == 65535) for k in LAY); dry = all((x[k.replace("fog", "fog_without_rain", 1)] <= x[k]).all() for k in ("fog", "fog_by_month", "fog_by_hour_may-oct", "fog_by_hour_nov-apr")); m = x["fog_by_month"] * 1e-4; t = x["fog"] * 1e-4; con = max(abs(t[0] - m[WARM].mean(0)).max(), abs(t[1] - m[COLD].mean(0)).max(), abs(t[2] - m.mean(0)).max()); ch = np.any([(x[k] != T[k][0][:, i, j]).any(0) for k in LAY], 0); hm = {s: abs(x["fog_by_hour_" + s].mean(0) * 1e-4 - m[WARM if h else COLD].mean(0) - (T["fog_by_hour_" + s][0][:, i, j].mean(0) * 1e-4 - T["fog_by_month"][0][WARM if h else COLD][:, i, j].mean(0) * 1e-4)).max() for h, s in SEA}; Q3 = bool(miss and dry and con < 2e-4 and not (ch & (code == 1)).any()); print("OUT Q3", Q3, "missing the same", miss, "rain-free below fog", dry, "season and year against months %.5f" % con, "hours against months, added difference", {k: round(float(v), 4) for k, v in hm.items()}, "changed", int(ch.sum()), "of", len(z), "outside the pieces", int((ch & (code == 1)).sum())); print("OUT against the published v1.2: pixels changed", int((x["fog"] != V["fog"][0][:, i, j]).any(0).sum())); print("OUT method", {int(a): int(n) for a, n in zip(*np.unique(code, return_counts=True))}); print("OUT hours out of range", {k: (int(v.min()), int(v.max())) for k, v in x.items()})
    O1 = load("rc1/**/RealFog_Japan_v1.3-rc1_{}.tif"); m1 = b.rd(G1("rc1/**/RealFog_Japan_v1.3-rc1_method.tif"))[0][0][i, j]; df = np.any([(x[k] != O1[k][0][:, i, j]).any(0) for k in LAY], 0); od = (m1 & 32) > 0; ak = (code & 32) > 0; print("OUT Q5", bool(not (df & ~od & ~ak).any()), "pixels different from rc1", int(df.sum()), "order within the slope", int((df & od).sum()), "of", int(od.sum()), "Akagi", int((df & ak).sum()), "of", int(ak.sum()), "elsewhere", int((df & ~od & ~ak).sum()))
    sc = {n: pd.read_csv(f"{n}/scores.csv").set_index(["mode", "site"]) for n in ("rcP", "rcC", "rc12")}; Q = pd.DataFrame({"v1.1": sc["rcC"].base * np.nan, "published v1.2": sc["rcP"].rc, "stage 27": sc["rcC"].rc, "new": sc["rc12"].rc}); Q["v1.1"] = pd.read_csv("rcA.csv").set_index(["mode", "site"]).base; print(Q.loc[["year", "camera"]].round(2).to_string()); c, y = Q.loc["camera"], Q.loc["year"]; ky = ["Yakushima", "Aso", "Kirishima", "Kuju"]; p8 = sc["rcP"].loc["year"].index; print("OUT Q1 camera left out, eleven slopes: stage 27 %.2f new %.2f" % (c["stage 27"].mean(), c.new.mean()), bool(c.new.mean() <= c["stage 27"].mean() + .1)); print("OUT Q2 the four of Kyushu: stage 27 %.2f new %.2f" % (c["stage 27"][ky].mean(), c.new[ky].mean()), bool(c.new[ky].mean() <= c["stage 27"][ky].mean() + .1)); print("OUT Q4 year left out, eight slopes: published %.2f new %.2f, v1.1 %.2f" % (y["published v1.2"][p8].mean(), y.new[p8].mean(), y["v1.1"][p8].mean()), bool(y.new[p8].mean() <= y["published v1.2"][p8].mean() + .005)); Q.reset_index().to_csv("v13/scores_photographs.csv", index=False)
    S = json.load(open(G1("o32/**/stations.json"))); tab, _ = table(); hb = [0, 3, 6, 9, 12, 15, 18, 21]; rows = []
    for s, v in S.items():
        d = 111.2 * np.hypot(G.la - v["lat"], (G.lo - v["lon"]) * np.cos(np.radians(v["lat"]))); q = np.flatnonzero(d <= 2.5); q = q[np.argsort(abs(z[q] - v["e"]) + 40 * d.to_numpy()[q])[:5]]; u = tab[tab.s == s].groupby(["half", "h"]).obs.agg(["mean", "size"]); u = u[u["size"] >= 30]
        for h, r in (("May-Oct", "may-oct"), ("Nov-Apr", "nov-apr")):
            l = u.loc[h].index.tolist(); pk = [hb.index(a) for a in l]; f = lambda D: float(D["fog_by_hour_" + r][0][pk][:, i[q], j[q]].mean() / 100); rows.append(dict(station=v["name"][:12], half=h, observed=100 * u.loc[h]["mean"].mean(), v11=f(T), v12=f(V), new=f(A), used=v["ok"]))  # noqa: E731
    print("OUT stations against the map, same hours of the day (the years differ)\n" + pd.DataFrame(rows).round(1).to_string(index=False)); pd.DataFrame(rows).round(2).to_csv("v13/scores_stations.csv", index=False); BX = dict(屋久島=(30.1, 30.5, 130.3, 130.72), 霧島=(31.8, 32.02, 130.72, 131.0), 阿蘇=(32.7, 33.0, 130.9, 131.22), 九重=(33.0, 33.18, 131.12, 131.4), 雲仙=(32.68, 32.85, 130.2, 130.4), 九州山地=(32.0, 32.68, 130.75, 131.25), 祖母傾大崩=(32.6, 32.95, 131.28, 131.7), 大隅=(31.1, 31.6, 130.72, 131.1), 脊振=(33.35, 33.5, 130.2, 130.5), 英彦山=(33.4, 33.55, 130.85, 131.05), 伊吹山=(35.35, 35.5, 136.33, 136.5), 剣山=(33.78, 33.95, 133.95, 134.25), 軽井沢=(36.28, 36.42, 138.5, 138.72), 大山=(35.3, 35.43, 133.45, 133.65), 赤城山=(36.48, 36.62, 139.1, 139.28)); W = []
    for n, (a, b_, c_, d_) in BX.items():
        for u, v in ((600, 1000), (1000, 4000)):
            k = (G.la.between(a, b_) & G.lo.between(c_, d_)).to_numpy() & (z >= u) & (z < v)
            if k.sum() >= 5: y_ = lambda D: [round(float(D["fog"][0][e][i[k], j[k]].mean() / 100), 1) for e in (0, 1)]; W.append([n, f"{u}-", int(k.sum()), *y_(T), *y_(V), *y_(A), round(float((o["w"][0][k] > 0).mean() * 100)), round(float(np.median(o["sd"][0][k])), 2)])  # noqa: E731
    W = pd.DataFrame(W, columns=["山", "標高", "画素", "v1.1暖", "v1.1寒", "v1.2暖", "v1.2寒", "新暖", "新寒", "正解の近く%", "幅"]); print("OUT by mountain (percent of hours)\n" + W.to_string(index=False)); W.to_csv("v13/by_mountain.csv", index=False)


def figure():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, v12base as b; from matplotlib import font_manager as fm; from matplotlib.colors import ListedColormap; from matplotlib.patches import Patch
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]; N, _, _, _, _, tr = b.rd("v13/RealFog_Japan_v1.3-rc2_fog.tif"); V = b.rd(G1("pub/**/RealFog_Japan_v1.2_fog.tif"))[0]; M = b.rd("v13/RealFog_Japan_v1.3-rc2_method.tif")[0][0]; w, e, s, n = 130.05, 131.75, 30.15, 33.5; a, c, l, r = [int(round(v)) for v in ((n - tr.f) / tr.e, (s - tr.f) / tr.e, (w - tr.c) / tr.a, (e - tr.c) / tr.a)]; nan = lambda x: np.where(x == 65535, np.nan, x / 100.); x, y = nan(N[2][a:c, l:r]), nan(V[2][a:c, l:r]); m = M[a:c, l:r]; kw = dict(extent=(w, e, s, n), interpolation="nearest", aspect=1 / np.cos(np.radians(31.8))); fig, ax = plt.subplots(1, 3, figsize=(13, 8.6), constrained_layout=True)  # noqa: E731
    q = ax[0].imshow(x, cmap="viridis", vmin=0, vmax=45, **kw); ax[0].set_title("次の版の候補の霧（1年平均）", loc="left", fontsize=12); fig.colorbar(q, ax=ax[0], shrink=.5, pad=.01).set_label("霧の時間の割合（%）", fontsize=9); q = ax[1].imshow(x - y, cmap="RdBu_r", vmin=-10, vmax=10, **kw); ax[1].set_title("公開中のv1.2との差", loc="left", fontsize=12); fig.colorbar(q, ax=ax[1], shrink=.5, pad=.01).set_label("ポイント", fontsize=9); k = np.select([m == 0, (m & 16) > 0, (m & 2) > 0, (m & 4) > 0, (m & 8) > 0], [np.nan, 4, 3, 1, 2], 0.); ax[2].imshow(k, cmap=ListedColormap(["#d4d4cf", "#2a78d6", "#1baf7a", "#e34948", "#eda100"]), vmin=-.5, vmax=4.5, **kw); ax[2].set_title("使った部品", loc="left", fontsize=12); ax[2].legend(handles=[Patch(color=c_, label=t) for c_, t in (("#d4d4cf", "v1.1のまま（正解がない）"), ("#2a78d6", "屋久島の式"), ("#1baf7a", "阿蘇の式"), ("#e34948", "写真に合わせた"), ("#eda100", "観測局に合わせた"))], fontsize=10, loc="center", bbox_to_anchor=(.5, .2))
    for t in ax: t.tick_params(labelsize=8)
    fig.savefig("v13/pieces_v1.3-rc2.png", dpi=110)


def asocheck():
    """The stations against the map: v1.1, with the Aso half-way piece by day, with that piece also by night, and v1.1 with the station shift; by hour. 1991 or later, as the map."""
    G, i, j, z = grid(); T, C, N = load("v11true/**/RealFog_Japan_v1.1_{}.tif"), load("rcC/RealFog_Japan_v1.2-rc1_{}.tif"), load("v13/RealFog_Japan_v1.3-rc2_{}.tif"); S = json.load(open(G1("o32/**/stations.json"))); tab, _ = table(); hb = [0, 3, 6, 9, 12, 15, 18, 21]; g = lambda D, h: D["fog_by_hour_" + h][0][:, i, j] * 1e-4  # noqa: E731
    for s, v in S.items():
        if not v["name"].startswith(("ASO", "UNZ")): continue
        d = 111.2 * np.hypot(G.la - v["lat"], (G.lo - v["lon"]) * np.cos(np.radians(v["lat"]))); q = np.flatnonzero(d <= 2.5); q = q[np.argsort(abs(z[q] - v["e"]) + 40 * d.to_numpy()[q])[:5]]; print("OUT", v["name"], "pixels, height", z[q].round(0).tolist()); R = []
        for h, r in SEA:
            n = "May-Oct" if h else "Nov-Apr"; u = tab[(tab.s == s) & (tab.half == n) & (tab.y >= 1991)].groupby("h")[["obs", "p"]].agg(["mean", "size"]); u = u[u["obs"]["size"] >= 30]
            for t in u.index: l = hb.index(t); R.append(dict(half=n, h=t, n=int(u["obs"]["size"][t]), obs=u["obs"]["mean"][t], same_time=u["p"]["mean"][t], v11=g(T, r)[l, q].mean(), day_piece=g(C, r)[l, q].mean(), new=g(N, r)[l, q].mean(), station=si(lo(g(T, r)[l, q].mean()) + v["d"][n])))
        R = pd.DataFrame(R); c = ["obs", "same_time", "v11", "day_piece", "new", "station"]; R[c] *= 100; print(R.round(1).to_string(index=False)); day = R.h.isin([9, 12, 15]); print("OUT   mean absolute difference, day:", {x: round(float((R[x] - R.obs)[day].abs().mean()), 2) for x in c[1:]}, "other hours:", {x: round(float((R[x] - R.obs)[~day].abs().mean()), 2) for x in c[1:]}, "mean difference, day:", {x: round(float((R[x] - R.obs)[day].mean()), 2) for x in c[1:]}, "other hours:", {x: round(float((R[x] - R.obs)[~day].mean()), 2) for x in c[1:]})


if __name__ == "__main__": [globals()[a]() for a in sys.argv[1:]]
