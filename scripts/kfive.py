"""K5 (docs/REALFOG24_PLAN.md): the photograph fit of RealFog Japan v1.2 at the summits of the volcano cameras.  kfive.py FIRST LAST LABELS.csv [LABELS.csv ...]"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, joblib
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera as cm, realfog8 as r8
from realfog6 import ramp
from sklearn.metrics import roc_auc_score as auc
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]; MAIN = ("新燃岳", "韓国岳", "高千穂峰", "阿蘇・高岳", "阿蘇・杵島岳と烏帽子岳", "九重山")  # noqa: E731


def states(files, gap=20):
    """One state for every mountain and hour, with the rules of camera.table but without the satellite."""
    t = pd.concat([pd.read_csv(f, parse_dates=["time_jst"]) for f in files]).drop_duplicates(["camera", "time_jst"]); t["hr"] = (t.time_jst + pd.Timedelta("30min")).dt.floor("h"); t["gap"] = (t.time_jst - t.hr).abs(); t = t[t.gap <= pd.Timedelta(minutes=gap)].sort_values("gap").drop_duplicates(["camera", "hr"]); R = []
    for m, (a, b) in cm.CAM.items():
        for h, g in t[t.camera.isin({*a, *b})].groupby("hr"): g.name = (m, h); R.append(dict(m=m, jst=h, state=cm.state(g)))
    return pd.DataFrame(R)


def shifts():
    """Difference of the two published maps at the summit pixels (log-odds, November to April) at 9, 12 and 15 h."""
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 600]; o = {}
    with rasterio.open(G1("old/**/RealFog_Japan_v1.1_fog_by_hour_nov-apr.tif")) as a, rasterio.open(G1("new/**/RealFog_Japan_v1.[23]*_fog_by_hour_nov-apr.tif")) as b: A, B = a.read([4, 5, 6]).astype(float), b.read([4, 5, 6]).astype(float); assert a.transform == b.transform
    for m, L in cm.SUM.items():
        k = np.zeros(len(G), bool)
        for y, x in L:
            d = np.hypot((G.la - y) * 111.2, (G.lo - x) * 111.2 * np.cos(np.radians(y))).to_numpy() <= 2
            if d.any(): k |= d & (G.z.to_numpy() >= G.z[d].max() - 250)
        i, j = G.i[k].astype(int), G.j[k].astype(int); o[m] = (r8.lo(B[:, i, j] * 1e-4) - r8.lo(A[:, i, j] * 1e-4)).mean(1) if k.any() else np.zeros(3)
    return o


def main(first, last, *files):
    K = states(files); K = K[(K.state < 9) & (K.jst >= first) & (K.jst < pd.Timestamp(last) + pd.Timedelta("1D"))].copy(); K["t"] = K.jst - pd.Timedelta("9h"); g = pd.read_pickle(G1("cs/**/st.pkl")).reset_index(drop=True); D = shifts(); print("OUT shift in log-odds at 9, 12, 15 h", {m: v.round(2).tolist() for m, v in D.items() if np.abs(v).max() > 0}); print("OUT readings", len(K), str(K.jst.min()), str(K.jst.max())); P = r8.hourly(g, sorted(pd.Timestamp(v) for v in K.t.unique()), joblib.load(G1("frozen/models.joblib"))); W = K.merge(P, on=["m", "t"]).merge(g[["name", "e"]].rename(columns={"name": "m"}), on="m"); W["day"] = W.jst.dt.date; W["v11"] = r8.si(r8.lo(W.p0) + ramp(W.e.to_numpy(float), "c")); W["d"] = [np.interp(h, (9, 12, 15), D[m]) for m, h in zip(W.m, W.jst.dt.hour)]; W["v12"] = r8.si(r8.lo(W.v11) + W.d); W["full"], W["any"] = (W.state == 2) * 1., (W.state > 0) * 1.; W["obs"] = (W.full + W["any"]) / 2; h = W.groupby("m").agg(n=("obs", "size"), days=("day", "nunique"), any=("any", "mean"), obs=("obs", "mean"), v11=("v11", "mean"), v12=("v12", "mean")); h["changed"] = [np.abs(D[m]).max() > 0 for m in h.index]; h[["any", "obs", "v11", "v12"]] *= 100; print("OUT days with ERA5", sorted(map(str, W.day.unique()))); print(h.round(1).to_string()); q = h[h.changed & h.index.isin(MAIN)]; w = W[W.m.isin(q.index)]; e = {k: float((q[k] - q.obs).abs().mean()) for k in ("v11", "v12")}; y = w["any"].astype(int); print("OUT target summits", list(q.index), "hours", len(w), "days", w.day.nunique(), "| mean difference v1.1 %.2f v1.2 %.2f, signed %.2f %.2f" % (e["v11"], e["v12"], (q.v11 - q.obs).mean(), (q.v12 - q.obs).mean()), "| AUC", {k: round(float(auc(y, w[k])), 3) for k in ("v11", "v12")} if y.nunique() == 2 else None); enough = w.day.nunique() >= 5 and len(w) >= 60
    days = {k: v for k, v in w.groupby("day")}; ks = list(days); rng = np.random.default_rng(11); B = []
    for _ in range(2000):
        v = pd.concat([days[ks[i]] for i in rng.integers(0, len(ks), len(ks))]).groupby("m")[["obs", "v11", "v12"]].mean() * 100; B.append((v.v12 - v.obs).abs().mean() - (v.v11 - v.obs).abs().mean())
    print("OUT v1.2 minus v1.1, 95 %% by days: %.2f to %.2f" % tuple(np.quantile(B, [.025, .975]))); print("OUT K5", (bool(round(e["v12"], 1) <= round(e["v11"], 1)) if enough else "not enough days"), "(rehearsal)" if pd.Timestamp(last) < pd.Timestamp("2026-12-26") else ""); Path("k5").mkdir(exist_ok=True); W.drop(columns=["p0"]).to_csv("k5/summits.csv", index=False)


if __name__ == "__main__": main(*sys.argv[1:])
