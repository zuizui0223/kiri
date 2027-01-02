"""Stage 38 (docs/REALFOG38_PLAN.md) truth: NJIAS and the others against measured and photographed fog. Stewartia (docs/STEWARTIA_FOG_PLAN.md) stew: the species told apart. Statistics only, no positions, no NJIAS values."""
import glob, sys, types
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
import stage35 as s
from stage35 import lo, si, at, rho, loo
import stage32 as s3, cloudline as cl
NLA, NLO = np.round(np.arange(24, 46.001, .04), 2), np.round(np.arange(122, 147.001, .04), 2); G1 = s3.G1


def njias():
    """share of the 9 h scenes with the fog mark (1 or 2), the sure mark (2), any cloud: May to October"""
    F = [f for f in sorted(glob.glob("n/*.npz")) if 5 <= int(Path(f).stem[4:6]) <= 10]; a = np.zeros((4, len(NLA), len(NLO)))
    for f in F: q = np.load(f); v, c = q["f"], q["c"]; ok = (c >= 0) & (c <= 3); a += np.stack([ok, ok & (v >= 1) & (v <= 2), ok & (v == 2), ok & (c >= 2)])    # -99 of the fog mark is a clear pixel: not fog
    print("OUT NJIAS scenes at 9 h, May to October", len(F), "| share without a value %.3f" % (1 - a[0].mean() / len(F))); return np.where(a[0] >= 100, a[1:] / np.maximum(a[0], 1), np.nan)[:, ::-1], rio.transform.Affine(.04, 0, NLO[0] - .02, 0, -.04, NLA[-1] + .02)


def layer(f, b):
    with rio.open(G1(f"z21/**/{f}")) as g: b = b if isinstance(b, int) else list(g.descriptions).index(b) + 1; v = g.read([b]).astype(float); v[np.isin(v, [g.nodata, -32768, 65535])] = np.nan; return v * 1e-4, g.transform, g.descriptions[b - 1]


def table(tag, D, cols, ours="RealFog v1.1"):
    y = D.obs.to_numpy(float); g = np.random.default_rng(38); J = [j for j in g.integers(0, len(y), (5000, len(y))) if len(set(j)) >= 4]; E, R = {}, {}; print("OUT ==", tag, "places", len(y))
    for c in cols: x = D[c].to_numpy(float); x = x / 1000 if c == "elevation" else lo(x); E[c], R[c] = loo(x, y), rho(x, y); print("OUT  ", c, "| rank %.2f" % R[c], "| error after the same conversion %.2f" % E[c].mean(), "| as it is %.1f" % (100 * abs(D[c] - y).mean()) if c != "elevation" else "")
    for c in cols:
        if c != ours: e = [(E[ours] - E[c])[j].mean() for j in J]; z = [rho(D[ours].to_numpy()[j], y[j]) - rho(D[c].to_numpy()[j], y[j]) for j in J[:2000]]; print("OUT   RealFog minus", c, "| error %.2f (%.2f to %.2f) | rank %.2f (%.2f to %.2f)" % (E[ours].mean() - E[c].mean(), *np.quantile(e, [.025, .975]), R[ours] - R[c], *np.nanquantile(z, [.025, .975])))
    return {c: (R[c], float(E[c].mean())) for c in cols}


def truth():
    NJ, tn = njias(); EE, te = s.earthenv(); w8, t8, d8 = layer("kiri_slope_cloud_500m.tif", "warm_0800"); wa, ta, da = layer("kiri_slope_cloud_500m.tif", "warm"); print("OUT layers", d8, da); G, i, j, z = s3.grid(); dem = np.full((1, int(max(i)) + 50, int(max(j)) + 50), np.nan); dem[0, i, j] = z; td = rio.transform.Affine(.005, 0, 122, 0, -.005, 46); P = s.b.places(); L = []
    for n, (o, m) in s.A.items(): la, ln = P[n][0] if n != "Aso" else P["ASO"][0]; e = at(EE, te, la, ln, 0); q = at(NJ, tn, la, ln, 0); L.append(dict(place=n, obs=o / 100, elevation=float(at(dem, td, la, ln, 0)[0]), **{"NJIAS fog": q[0], "NJIAS fog, sure": q[1], "NJIAS all cloud": q[2], "EarthEnv": float(np.mean(e[4:11] if n == "Akagi" else e)), "kiri low cloud seen": float(at(wa, ta, la, ln, 0)[0]), "RealFog v1.1": m / 100}))
    D = pd.DataFrame(L); cols = ["elevation", "NJIAS fog", "NJIAS fog, sure", "NJIAS all cloud", "EarthEnv", "kiri low cloud seen", "RealFog v1.1"]; print("OUT without a value", D.place[D[cols].isna().any(axis=1)].tolist()); D = D.dropna(); S = dict(A=table("A all measured", D, cols), B=table("B not used for v1.1", D[~D.place.isin(s.LEVEL)], cols))
    F = s3.photos(); F = F[F.warm & (F.hr == 9)]; L = []
    for n, nm in s3.CAMS.items(): q = F[F.cam == n].groupby("h")[["seen", "v11"]].mean(); a, d, r = cl.VIEW[n]; y, x = cl.POS[n]; x += d * np.sin(np.deg2rad(a)) / (111320 * np.cos(np.deg2rad(y))); y += d * np.cos(np.deg2rad(a)) / 111200; km = max(1., r / 2000); v = at(NJ, tn, y, x, 0); L.append(dict(place=nm, obs=q.seen.mean(), elevation=float(np.mean(q.index)), **{"NJIAS fog": v[0], "NJIAS fog, sure": v[1], "NJIAS all cloud": v[2], "EarthEnv": float(at(EE, te, y, x, km)[4:10].mean()), "kiri low cloud, 8 h": float(at(w8, t8, y, x, km)[0]), "RealFog v1.1": q.v11.mean()}))
    D = pd.DataFrame(L); cols = ["elevation", "NJIAS fog", "NJIAS fog, sure", "NJIAS all cloud", "EarthEnv", "kiri low cloud, 8 h", "RealFog v1.1"]; print("OUT C: observed and RealFog at 9 h " + D[["place", "obs", "RealFog v1.1"]].round(3).to_string(index=False).replace("\n", "\nOUT ")); print("OUT without a value", D.place[D[cols].isna().any(axis=1)].tolist()); k = [c for c in cols if "kiri" not in c]; S["C"] = table("C photographed slopes at 9 h, without the low cloud of kiri", D.dropna(subset=k), k); table("C with the low cloud of kiri", D.dropna(), cols); print("OUT range of the NJIAS fog mark over the slopes, ratio to the observed fog: median %.2f" % float((D["NJIAS fog"] / D.obs).median())); print("OUT decision RealFog better than NJIAS fog in B and C:", {p: bool(S[p]["RealFog v1.1"][0] > S[p]["NJIAS fog"][0] and S[p]["RealFog v1.1"][1] < S[p]["NJIAS fog"][1]) for p in "BC"})


def stew():
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.metrics import roc_auc_score
    R = pd.read_csv(G1("rec/**/points.csv")); print("OUT columns", list(R.columns), "species", R.species.value_counts().to_dict()); R = R[R.species.isin(["pseudocamellia", "monadelpha"])].copy(); yk = R.lat.between(30.1, 30.5) & R.lon.between(130.3, 130.7); R["sp"] = np.where(R.species.eq("pseudocamellia"), "ナツツバキ", np.where(yk, "ヤクシマヒメシャラ", "ヒメシャラ")); R["i"], R["j"] = np.floor((46 - R.lat) / .005).astype(int), np.floor((R.lon - 122) / .005).astype(int); R = R.drop_duplicates(["sp", "i", "j"]).reset_index(drop=True)
    L = np.load(G1("lay/**/layers.npz")); ix = {(a, b): k for k, (a, b) in enumerate(zip(L["i"].astype(int), L["j"].astype(int)))}; k = np.array([ix.get(q, -1) for q in zip(R.i, R.j)]); R = R[k >= 0].reset_index(drop=True); k = k[k >= 0]
    for c in ("z", "tas_jja", "tas_djf", "pr_jja", "pr_djf"): R[c] = L[c][k]
    EE, te = s.earthenv(); e = np.stack([at(EE, te, a, b, 0) for a, b in zip(R.lat, R.lon)]); R["ee_w"], R["ee_c"] = e[:, 4:10].mean(1), e[:, [10, 11, 0, 1, 2, 3]].mean(1)
    for c, f, b in (("k_day", "kiri_slope_cloud_500m.tif", 1), ("k_win", "kiri_slope_cloud_500m_nov_apr_day.tif", 3), ("k_night", "kiri_slope_cloud_500m_night.tif", 3)): v, t, _ = layer(f, b); R[c] = [at(v, t, a, o, 0)[0] for a, o in zip(R.lat, R.lon)]
    with rio.open(G1("new/**/RealFog_Japan_v1.3-rc2_fog.tif")) as g: v = g.read().astype(float); v[v == 65535] = np.nan; v = v[:, R.i, R.j] * 1e-4; R["fog_w"], R["fog_c"] = v[0], v[1]
    sets = {"EarthEnv": ["ee_w", "ee_c"], "kiri 低い雲": ["k_day", "k_win", "k_night"]}
    if glob.glob("n/*.npz"): N, tn = njias(); R["nj"] = [at(N, tn, a, o, 0)[0] for a, o in zip(R.lat, R.lon)]; sets["NJIAS"] = ["nj"]
    R["z2"] = (R.z / 1000) ** 2; from pyproj import Transformer; x, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(R.lon.to_numpy(), R.lat.to_numpy()); R["block"] = np.floor(x / 5e4).astype(int) * 100000 + np.floor(y / 5e4).astype(int); base, ele = ["tas_jja", "tas_djf", "pr_jja", "pr_djf", "z", "z2"], ["z", "z2"]; print("OUT 500 m cells", R.sp.value_counts().to_dict(), "of 600 m and more", R[R.fog_w.notna()].sp.value_counts().to_dict(), "| missing winter layer", int(R.k_win.isna().sum())); g = np.random.default_rng(39)
    def cv(D, c):
        p = np.zeros(len(D)); y = D.y.to_numpy()
        for b in D.block.unique(): te_ = (D.block == b).to_numpy(); p[te_] = make_pipeline(StandardScaler(), LogisticRegression(C=1., class_weight="balanced", max_iter=2000)).fit(D.loc[~te_, c], y[~te_]).predict_proba(D.loc[te_, c])[:, 1]
        return p
    def test(tag, D, S, cols):
        D = D.dropna(subset=sum(S.values(), []) + cols).reset_index(drop=True); D["y"] = D.sp.eq("ヒメシャラ").astype(int); y = D.y.to_numpy(); w = np.where(y == 1, .5 / y.mean(), .5 / (1 - y.mean())); ll = lambda p: -w * (y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))); p0 = cv(D, cols); u, inv = np.unique(D.block, return_inverse=True); print("OUT ==", tag, "ナツツバキ", int((1 - y).sum()), "ヒメシャラ", int(y.sum()), "blocks", len(u), "| base loss %.3f AUC %.3f" % (ll(p0).mean(), roc_auc_score(y, p0)))  # noqa: E731
        for n, c in S.items(): p = cv(D, cols + c); d = ll(p) - ll(p0); s_ = np.bincount(inv, d); m = np.bincount(inv); J = g.integers(0, len(u), (2000, len(u))); q = np.quantile(s_[J].sum(1) / m[J].sum(1), [.025, .975]); print("OUT   +", n, "| loss %.3f (%.3f to %.3f)" % (d.mean(), *q), "| AUC %.3f" % roc_auc_score(y, p), "GAIN" if q[1] < 0 else "")
    M = R[R.sp != "ヤクシマヒメシャラ"]; H = {**sets, "霧 RealFog": ["fog_w", "fog_c"]}; both = M.groupby("block").sp.nunique(); both = M[M.block.isin(both.index[both == 2])]
    test("S1 all heights, climate and height first", M, sets, base); test("S1 600 m and more", M, H, base); test("S2 all heights, height only first", M, sets, ele); test("S2 600 m and more, height only first", M, H, ele); test("S3 blocks with both species", both, sets, base); test("S3 600 m and more", both, H, base)
    R["band"] = (R.z // 300 * 300).astype(int); c = ["tas_djf", "pr_jja", "ee_w", "k_day", "k_win", "k_night", "fog_w", "fog_c"] + (["nj"] if "nj" in R else []); show = [v for v in c if v != "nj"]; T = R.groupby(["band", "sp"]).agg(n=("z", "size"), **{v: (v, "median") for v in show}); print("OUT S4 medians by height " + T.round(3).to_string().replace("\n", "\nOUT "))


if __name__ == "__main__": {"truth": truth, "stew": stew}[sys.argv[1]]()
