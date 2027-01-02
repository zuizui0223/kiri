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
    D = pd.concat([pd.read_pickle(G1(f)) for f in ("r14/**/ten.pkl", "r25/**/new.pkl", "r27/**/new.pkl")], ignore_index=True); D = D[D.cam.isin(CAMS)].copy(); D["hr"], D["y"], D["warm"] = D.t0.dt.hour, D.t0.dt.year, D.t0.dt.month.between(5, 10); return D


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


if __name__ == "__main__": [globals()[a]() for a in sys.argv[1:]]
