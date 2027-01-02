"""Stage 31: is RealFog too high on the lower mountains of mainland Kyushu, and does one shift taken at Unzen (680 m) help. docs/REALFOG31_PLAN.md"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))); si = lambda x: 1 / (1 + np.exp(-x)); ramp = lambda z: .755 * np.clip((np.asarray(z, float) - 400) / 600, 0, 1); line = lambda z, d: d * np.clip((1000 - np.asarray(z, float)) / 320, 0, 1)  # noqa: E731,E702


def table(s, z):
    N = pd.read_pickle(G1("f6/**/any_pred.pkl")).rename(columns={"p0": "p"}); N["s"] = N.s.astype(str); x = N[N.s.str.startswith(s[:5])].copy(); print("OUT rows", len(x), x.s.unique().tolist(), "snow", x.snow.value_counts(dropna=False).to_dict() if "snow" in x else None, "columns", [c for c in x.columns if len(c) < 8][:60]); x = x[x.snow.fillna(False).astype(bool) == False] if "snow" in x else x; j = x.t + pd.Timedelta("9h"); x["h"], x["half"], x["y"] = j.dt.hour, np.where(j.dt.month.between(5, 10), "May-Oct", "Nov-Apr"), j.dt.year; x["raw"] = x.p; x["v11"] = si(lo(x.p) + float(ramp(z))); x["obs"] = x["any"].astype(float); return x


def err(x, c): g = x.groupby(["half", "h"]).agg(n=("obs", "size"), o=("obs", "mean"), p=(c, "mean")); g = g[g.n >= 30]; return 100 * (g.p - g.o).abs().mean()


def delta(x): m = x.groupby("half")[["obs", "v11"]].mean().mean(); return float(lo(m.obs) - lo(m.v11))


def shift(x, d): m = x.groupby(["half", "h"]).v11.transform("mean"); return x.v11 * si(lo(m) + d) / m                   # the map holds means by half-year and hour, so the shift acts on those means


def unzen():
    x = table("47818099999", 680); print("OUT hours", len(x), "years", x.y.min(), x.y.max(), "| hours JST", sorted(x.h.unique())); x["era"] = np.where(x.y <= 2009, "to 2009", "from 2010"); g = x.groupby(["era", "half"]).agg(n=("obs", "size"), obs=("obs", "mean"), raw=("raw", "mean"), v11=("v11", "mean")); print("OUT\n" + (100 * g.assign(n=g.n / 100)).round(1).to_string()); e = 100 * (g.v11 - g.obs).groupby("era").mean(); A1 = bool(len(e) == 2 and (e >= 1).all()); print("OUT A1 excess (points)", e.round(2).to_dict(), A1)
    y = x.groupby("y").agg(n=("obs", "size"), obs=("obs", "mean"), raw=("raw", "mean"), v11=("v11", "mean")); print("OUT by year\n" + (100 * y.assign(n=y.n / 100)).round(1).to_string()); print("OUT by hour\n" + (100 * x.groupby(["half", "h"])[["obs", "raw", "v11"]].mean()).round(1).to_string()); z = x[x.y.between(1991, 2020)]; d = delta(z); print("OUT B shift from Unzen 1991-2020 %.3f log-odds" % d, "error %.2f -> %.2f" % (err(z, "v11"), err(z.assign(q=shift(z, d)), "q"))); ok = []
    for a, b in ((1, 0), (0, 1)): tr, te = z[z.y % 2 == a], z[z.y % 2 == b]; q = delta(tr); r = (err(te, "v11"), err(te.assign(q=shift(te, q)), "q")); ok.append(r[1] < r[0]); print("OUT B1 learned on", "odd" if a else "even", "years: shift %.3f, error in the others %.2f -> %.2f" % (q, *r))
    print("OUT B1", all(ok)); w = pd.read_pickle(G1("ch/**/hill.pkl")); w = w[w.s.astype(str).str.startswith("47818") & w.vis.notna()]; w["y"] = (w.t + pd.Timedelta("9h")).dt.year; w["hh"] = (w.t + pd.Timedelta("9h")).dt.hour; w["f"] = w.vis < 1000; print("OUT all reports in the NOAA archive, by year: number, hours of the day reported, share below 1 km, most common distance above 10 km"); print(w.groupby("y").agg(n=("f", "size"), hours=("hh", "nunique"), fog=("f", "mean"), night=("hh", lambda v: float(((v < 7) | (v > 18)).mean())), fine=("vis", lambda v: int(((v % 1000) != 0)[v >= 1000].sum())), vmax=("vis", "max")).round(3).to_string()); w = w[w.hh.isin([9, 12, 15])]; print("OUT same at 9, 12, 15 h\n" + (100 * w.groupby("y").f.mean()).round(1).to_string()); Path("o31").mkdir(exist_ok=True); Path("o31/d.txt").write_text(str(d))


def photo():
    import rasterio
    from pyproj import Transformer
    d = float(Path("o31/d.txt").read_text()); q = pd.read_csv(G1("test37/**/predictions.csv")); print("OUT columns", list(q.columns), q.model.unique().tolist()); q = q[(q.site == "Aso") & (q.model == "v12") & q.period.astype(str).str.isnumeric()]; w = pd.read_csv(G1("candidate/**/windows.csv")).set_index("site").loc["Aso"]
    with rasterio.open(G1("candidate/**/*.tif")) as g: r, c = int(w.row) + q.cell.to_numpy() // 201, int(w.col) + q.cell.to_numpy() % 201; X, Y = g.xy(r, c); la = Transformer.from_crs(g.crs, 4326, always_xy=True).transform(np.array(X), np.array(Y))
    with rasterio.open(G1("v11/**/*_fog_by_hour_may-oct.tif")) as g: a = g.read([4, 5, 6]).astype(float); a[a == 65535] = np.nan; i, j = zip(*[g.index(x, y) for x, y in zip(*la)]); q["v11"] = (a[:, i, j] * 1e-4).mean(0); q["bands"] = str(g.descriptions[3:6])
    print("OUT bands", q.bands.iloc[0]); q["new"] = si(lo(q.v11) + line(q.dsm, d)); q["band"] = pd.cut(q.dsm, [600, 700, 800, 900, 1000, 1200, 1400, 1700]); c = q.groupby("cell").agg(dsm=("dsm", "first"), obs=("obs", "mean"), v11=("v11", "first"), new=("new", "first"), v12=("pred", "mean"), band=("band", "first"), years=("period", "nunique")); print("OUT Aso cells by height (percent)\n" + (100 * c.groupby("band", observed=True)[["obs", "v11", "new", "v12"]].mean()).round(1).assign(n=c.groupby("band", observed=True).size()).to_string()); k = c[c.dsm < 1000]; e = [100 * (k[v] - k.obs).abs().mean() for v in ("v11", "new")]; print("OUT C cells below 1,000 m", len(k), "years", sorted(q.period.unique()), "error %.2f -> %.2f" % tuple(e), "bias %.2f -> %.2f" % tuple(100 * (k[v] - k.obs).mean() for v in ("v11", "new")), bool(e[1] <= e[0] + .5))


def pixel():
    """Post hoc: what the published map v1.2 says at the Unzen station, at the reported (rounded) position and at pixels of the height of the station, by half-year and hour, against the station in 2005-2020 and against the formula at the same hours."""
    import rasterio
    x = table("47818099999", 680); x = x[x.y.between(2005, 2020)]; S = pd.concat([pd.read_pickle(f) for f in glob.glob("p[36]*/**/st.pkl", recursive=True) + glob.glob("p5/**/st.pkl", recursive=True)]); S["s"] = S.s.astype(str); q = S[S.s == "47818099999"].iloc[0]; G = pd.read_pickle(G1("land/**/jp.pkl")); d = 111.2 * np.hypot(G.la - q.lat, (G.lo - q.lon) * np.cos(np.radians(q.lat))); A = {}
    for h, k in (("nov-apr", "Nov-Apr"), ("may-oct", "May-Oct")):
        with rasterio.open(G1(f"new/**/RealFog_Japan_v1.2_fog_by_hour_{h}.tif")) as g: a = g.read().astype(float); a[a == 65535] = np.nan; A[k] = a * .01
    def val(m): i, j = G.i.to_numpy(int)[m], G.j.to_numpy(int)[m]; return {k: np.nanmean(a[:, i, j], 1) for k, a in A.items()}
    n0 = int(np.argmin(d)); near = np.flatnonzero(d <= 2.5); best = near[np.argsort(abs(G.z.to_numpy()[near] - 680) + 40 * d.to_numpy()[near])[:5]]; ring = np.flatnonzero((d <= 5) & G.z.between(640, 720)); print("OUT height of the pixel at the reported position %.0f m; of the matching pixels" % G.z.iloc[n0], G.z.iloc[best].round(0).tolist(), "; pixels at 640-720 m within 5 km", len(ring)); hb = [0, 3, 6, 9, 12, 15, 18, 21]; o = x.groupby(["half", "h"])[["obs", "v11"]].mean() * 100; V = {"reported": val([n0]), "matching": val(best), "ring": val(ring)}
    for n, v in V.items(): o[n] = [v[k][hb.index(h)] for k, h in o.index]
    print("OUT\n" + o.round(1).to_string()); print("OUT mean\n" + o.groupby("half").mean().round(1).to_string()); print("OUT mean difference from the station (points): " + str({c: round(float((o[c] - o.obs).mean()), 2) for c in o if c != "obs"}), "mean absolute", {c: round(float((o[c] - o.obs).abs().mean()), 2) for c in o if c != "obs"})


if __name__ == "__main__": globals()[sys.argv[1]]()
