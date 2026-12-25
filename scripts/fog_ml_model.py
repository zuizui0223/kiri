"""Fog detection models on Himawari/ERA5/terrain samples (docs/FOG_ML_PLAN.md): DOGMA-style rule, gradient boosting, CNN."""
import sys, glob, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
RNG = np.random.default_rng(20261224)


def rank_corr(v, z, m):
    """Spearman correlation per row over masked pixels (ties broken by order; rows with <12 pixels -> NaN)."""
    n = m.sum(1); o = np.full(len(v), np.nan, np.float32)
    def rk(a):
        a = np.where(m, a, np.inf); return np.argsort(np.argsort(a, 1, kind="stable"), 1, kind="stable").astype(np.float32)
    ok = n >= 12
    if not ok.any(): return o
    a, b = rk(v), rk(z); w = m.astype(np.float32); nn = np.maximum(n, 1)[:, None]
    a, b = (a - (a * w).sum(1, keepdims=True) / nn) * w, (b - (b * w).sum(1, keepdims=True) / nn) * w
    c = (a * b).sum(1) / np.sqrt(np.maximum((a * a).sum(1) * (b * b).sum(1), 1e-9))
    o[ok] = c[ok]; return o


def features(X, z, zlo, zhi, elev, sza):
    """X: n,7,17,17; z: pixel-mean terrain patch of each station."""
    n = len(X); f = {}; c = 8
    g = lambda i: X[:, i].reshape(n, -1).astype(np.float32)  # noqa: E731
    mask, ph, cth, cod, b7, b13, b15 = (g(i) for i in range(7)); ctr = c * 17 + c
    zz, land = z.reshape(n, -1), zhi.reshape(n, -1) > 0
    near = np.zeros((17, 17), bool); near[c - 1:c + 2, c - 1:c + 2] = 1; near = near.ravel()
    for k, a in dict(mask=mask, phase=ph, cth=cth, cod=cod, b13=b13, d13_7=b13 - b7, d13_15=b13 - b15).items():
        f[k] = a[:, ctr]; f[k + "_n3"] = np.nanmean(a[:, near], 1); f[k + "_win"] = np.nanmean(a, 1); f[k + "_sd"] = np.nanstd(a[:, near], 1)
    cloud = mask >= 2; water = cloud & (ph >= 1) & (ph <= 2)
    f["cloud_share"], f["water_share"] = cloud.mean(1), water.mean(1)
    f["cth_above"] = cth[:, ctr] - elev; f["cod_anom"] = cod[:, ctr] - np.nanmean(np.where(cloud, cod, np.nan), 1)
    lc = np.log1p(np.where(np.isfinite(cod), cod, 0)); use = cloud & land & np.isfinite(cod)
    hi, lo = zz >= elev[:, None], zz < elev[:, None]
    f["rho_above"], f["rho_below"] = rank_corr(lc, zz, use & hi), rank_corr(lc, zz, use & lo); f["rho_diff"] = f["rho_below"] - f["rho_above"]
    f["rho_all"] = rank_corr(lc, zz, use); f["rho_t"] = rank_corr(b13, zz, use)
    base = np.full(n, np.nan, np.float32); best = np.full(n, -.3, np.float32)      # terrain level above which COD falls with height
    for q in (0, .2, .4, .6, .8):
        lev = np.quantile(zz, q, axis=1).astype(np.float32); r = rank_corr(lc, zz, use & (zz >= lev[:, None])); k = np.nan_to_num(r, nan=9) < best
        base[k], best[k] = lev[k], r[k]
    f["base_minus_elev"] = base - elev
    f["elev"], f["pix_z"], f["rise"], f["drop"] = elev, zz[:, ctr], elev - zz.min(1), zz.max(1) - elev
    f["tpi"] = elev - zz.mean(1); f["relief3"] = zhi.reshape(n, -1)[:, near].max(1) - zlo.reshape(n, -1)[:, near].min(1); f["sza"] = sza
    f["R0"] = (water[:, ctr] & (base <= elev) & (cth[:, ctr] > elev)).astype(np.float32)
    return pd.DataFrame(f)


def load(everything=False):
    st = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in glob.glob("s2st/**/stations.csv", recursive=True)])[["sid", "lat", "lon", "elev"]]
    tw = pd.read_csv(glob.glob("sc/**/stations.csv", recursive=True)[0], dtype={"sid": str}); st = pd.concat([st, tw[tw.country == "TW"][["sid", "lat", "lon", "elev"]]])
    import fog_ml_extract as fx
    st["r"], st["c"] = fx.nav(st.lon, st.lat); st = st.drop_duplicates("sid").set_index("sid")
    T = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in glob.glob("tr/**/truth_*.csv.gz", recursive=True)])
    T["t"] = pd.to_datetime(T.t, utc=True).dt.floor("h"); T = T[T.fog.notna()].drop_duplicates(["sid", "t"])[["sid", "t", "fog"]]
    D = np.load(glob.glob("dem/**/dem.npz", recursive=True)[0]); B = D["box"]; off = np.arange(-8, 9)
    R, XX, Z = [], [], []
    for f in sorted(glob.glob("f/**/rows_*.csv.gz", recursive=True)):
        d = pd.read_csv(f, dtype={"sid": str}); x = np.load(f.replace("rows_", "x_").replace(".csv.gz", ".npz"))["x"]
        assert len(d) == len(x); d["t"] = pd.to_datetime(d.t, utc=True); d["i"] = np.arange(len(d)); d = d.merge(T, on=["sid", "t"], how="left" if everything else "inner"); d = d[d.sid.isin(st.index)]; x = x[d.i.values]
        s = st.loc[d.sid]; r, c = s.r.values - B[0], s.c.values - B[2]; I = r[:, None, None] + off[None, :, None], c[:, None, None] + off[None, None, :]
        d["elev"], d["lat"], d["lon"] = s.elev.values, s.lat.values, s.lon.values
        z = D["mean"][I]; F = pd.concat([features(x[k:k + 4000], z[k:k + 4000], D["lo"][I][k:k + 4000], D["hi"][I][k:k + 4000], d.elev.values[k:k + 4000].astype(np.float32), d.sza.values[k:k + 4000])
                                         for k in range(0, len(d), 4000)], ignore_index=True)
        R.append(pd.concat([d.drop(columns=["i", "elev", "sza"]).reset_index(drop=True), F], axis=1))
        if not everything: XX.append(x); Z.append(((z - d.elev.values[:, None, None]) / 500).astype(np.float16))
        print("loaded", f, len(d), int(d.fog.sum()), flush=True)
    d = pd.concat(R, ignore_index=True); e = lambda v: d[v].to_numpy(float)  # noqa: E731
    d["dpd"] = e("2m_temperature") - e("2m_dewpoint_temperature"); d["wind"] = np.hypot(e("10m_u_component_of_wind"), e("10m_v_component_of_wind"))
    zs = e("geopotential_at_surface") / 9.80665; d["e5_dz"] = d.elev - zs; d["cbh_minus_elev"] = e("cloud_base_height") + zs - d.elev
    d["sst_t"] = e("skin_temperature") - e("2m_temperature"); d["t_adj"] = e("2m_temperature") - 273.15 - .0065 * d.e5_dz
    d["b13_minus_t"] = d.b13 - 273.15 - d.t_adj; d["dpd_adj"] = d.dpd - (.0065 - .0018) * d.e5_dz; h = (d.t.dt.hour + d.lon / 15) % 24
    d["hs"], d["hc"] = np.sin(h * np.pi / 12), np.cos(h * np.pi / 12); y = d.t.dt.dayofyear * 2 * np.pi / 365; d["ds"], d["dc"] = np.sin(y), np.cos(y)
    return d if everything else (d, np.concatenate(XX), np.concatenate(Z))


ERA = ["dpd", "dpd_adj", "wind", "boundary_layer_height", "cbh_minus_elev", "low_cloud_cover", "total_precipitation", "sst_t", "t_adj", "e5_dz"]
TER = ["elev", "pix_z", "rise", "drop", "tpi", "relief3"]; TIM = ["hs", "hc", "ds", "dc", "sza"]


def kappa(h, m, f, c):
    n = h + m + f + c; po = (h + c) / n; pe = ((h + f) * (h + m) + (m + c) * (f + c)) / n ** 2
    return (po - pe) / np.maximum(1 - pe, 1e-9)


def cnt(p, y): return np.array([(p & y).sum(), (~p & y).sum(), (p & ~y).sum(), (~p & ~y).sum()], float)


def best_thr(s, y):
    q = np.unique(np.quantile(s, 1 - np.geomspace(2e-4, .08, 60))); k = [kappa(*cnt(s >= t, y)) for t in q]; return q[int(np.argmax(k))], max(k)


def cnn_fit_predict(X, Z, tab, y, tr, te, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(4); rng = np.random.default_rng(seed)
    pos, neg = tr[y[tr]], tr[~y[tr]]
    mu, sd = np.nanmean(tab[tr], 0), np.nanstd(tab[tr], 0) + 1e-6
    sc = np.array([1, 2, 3000, 20, 10, 10, 10], np.float32)[:, None, None]; of = np.array([1.5, 2, 4000, 10, 280, 280, 280], np.float32)[:, None, None]
    def bt(i):
        x = X[i].astype(np.float32); miss = ~np.isfinite(x[:, 2:4]); x = np.nan_to_num((x - of) / sc)
        x = np.concatenate([x, miss.astype(np.float32), Z[i][:, None].astype(np.float32)], 1); u = np.nan_to_num((tab[i] - mu) / sd).clip(-6, 6).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(u)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); L = lambda a, b, st: nn.Sequential(nn.Conv2d(a, b, 3, st, 1), nn.BatchNorm2d(b), nn.GELU())  # noqa: E731
            s.c = nn.Sequential(L(10, 32, 1), L(32, 32, 1), L(32, 64, 2), L(64, 64, 1), L(64, 96, 2)); s.t = nn.Sequential(nn.Linear(tab.shape[1], 64), nn.GELU(), nn.Dropout(.2))
            s.h = nn.Sequential(nn.Linear(96 * 2 + 32 + 64, 64), nn.GELU(), nn.Dropout(.4), nn.Linear(64, 1))
        def forward(s, x, u):
            e = s.c[1](s.c[0](x)); m = s.c[2:](e); return s.h(torch.cat([m.mean((2, 3)), m.amax((2, 3)), e[:, :, 8, 8], s.t(u)], 1))[:, 0]
    net = Net(); E = 10; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); r = 15
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=E * (len(pos) * (r + 1) // 256 + 1)); L = nn.BCEWithLogitsLoss()
    for _ in range(E):
        i = np.concatenate([pos, rng.choice(neg, min(len(neg), r * len(pos)), replace=False)]); rng.shuffle(i); net.train()
        for k in range(0, len(i), 256):
            j = i[k:k + 256]
            if len(j) < 8: continue
            x, u = bt(j); opt.zero_grad(); L(net(x, u), torch.from_numpy(y[j].astype(np.float32) * .95 + .02)).backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad(): return np.concatenate([torch.sigmoid(net(*bt(te[k:k + 4096]))).numpy() for k in range(0, len(te), 4096)])


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.metrics import roc_auc_score, average_precision_score
    from scipy.stats import spearmanr
    d, X, Z = load(); y = d.fog.to_numpy() > 0
    cell = pd.factorize(d.lat.round().astype(int).astype(str) + "_" + d.lon.round().astype(int).astype(str))[0]      # ~100 km groups
    pc = np.bincount(cell, y); fo = np.zeros(len(pc), int); load_ = np.zeros(5)
    hc = np.bincount(cell, (d.elev >= 500) & y); order = np.lexsort((-pc, -hc))
    for c in order: k = int(np.argmin(load_)); fo[c] = k; load_[k] += pc[c] + 5 * hc[c] + 1
    fold = fo[cell]; mt = d.elev.to_numpy() >= 500
    print("OUT samples", len(d), "fog", int(y.sum()), "stations", d.sid.nunique(), "| >=500 m", int(mt.sum()), int((mt & y).sum()), d[mt].sid.nunique(), "fold fog", np.bincount(fold, y), "mountain fog", np.bincount(fold, y & mt))
    skip = {"sid", "t", "fog", "lat", "lon", "R0", "l1"} | set(ERA) | set(TER) | set(TIM) | {c for c in d if c.endswith(("temperature", "wind", "height", "cover", "pressure", "surface", "precipitation"))} | {"b13_minus_t"}
    SAT = [c for c in d.columns if c not in skip]; print("OUT sat features", len(SAT), SAT)
    sets = {"M0": ERA + TER + TIM, "M1": SAT + TER + TIM, "M2": SAT + ["b13_minus_t"] + ERA + TER + TIM}; P = {"R0": d.R0.to_numpy(float)}
    for m, cs in sets.items():
        A = d[cs].to_numpy(np.float32); P[m] = np.zeros(len(d))
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), fold == k; s = np.zeros(te.sum())
            for sd in range(3):
                neg = tr[~y[tr]]; i = np.concatenate([tr[y[tr]], RNG.choice(neg, min(len(neg), 40 * int(y[tr].sum())), replace=False)])
                s += H(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, max_features=.4, random_state=sd).fit(A[i], y[i]).predict_proba(A[te])[:, 1] / 3
            P[m][te] = s
        print("OUT done", m, flush=True)
    tab = d[sets["M2"]].to_numpy(np.float32); P["M3"] = np.zeros(len(d))
    for k in range(5):
        t0 = time.time(); tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k); P["M3"][te] = sum(cnn_fit_predict(X, Z, tab, y, tr, te, s) for s in range(3)) / 3; print("OUT cnn fold", k, f"{time.time() - t0:.0f}s", flush=True)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    P["M4"] = 1 / (1 + np.exp(-(lg(P["M2"]) + lg(P["M3"])) / 2))
    N = {"R0": "R0 台湾式の規則", "M0": "M0 気象＋地形（衛星なし）", "M1": "M1 衛星＋地形", "M2": "M2 衛星＋地形＋気象", "M3": "M3 深層学習", "M4": "M4 M2とM3の平均", "BEST": "学習側で選んだ最良"}
    Y = {"R0": P["R0"] > 0}; sel = {}
    for m in ("M0", "M1", "M2", "M3", "M4"):
        Y[m] = np.zeros(len(d), bool); sel[m] = []
        for k in range(5): t, q = best_thr(P[m][fold != k], y[fold != k]); Y[m][fold == k] = P[m][fold == k] >= t; sel[m].append(q)
    Y["BEST"] = np.zeros(len(d), bool); pick = []
    for k in range(5): b = max(("M1", "M2", "M3", "M4"), key=lambda m: sel[m][k]); pick.append(b); Y["BEST"][fold == k] = Y[b][fold == k]
    day = d.sid + d.t.dt.strftime("%Y%m%d"); rep = dict(pick=pick)
    md = ["# 台湾式＋機械学習・深層学習による霧の検出", "", "手順：docs/FOG_ML_PLAN.md", "", f"標本 {len(d)}（霧 {int(y.sum())}）、{d.sid.nunique()}局。標高500 m以上は {int(mt.sum())}（霧 {int((mt & y).sum())}）、{d[mt].sid.nunique()}局。", f"学習側で選ばれたモデル：{pick}", ""]
    for lab, g in (("標高500 m以上（主）", mt), ("全局", np.ones(len(d), bool)), ("標高500 m以上・昼（太陽天頂角80度未満）", mt & (d.sza.to_numpy() < 80))):
        ub, bi = np.unique(day[g], return_inverse=True); W = np.stack([np.bincount(RNG.integers(0, len(ub), len(ub)), minlength=len(ub)) for _ in range(1000)]).astype(np.float32); K = {}
        md += [f"## {lab}", "", "|モデル|κ（95%区間）|当たり|空振り|AUC|PR-AUC|局の霧頻度の順位相関|", "|---|---|---:|---:|---:|---:|---:|"]
        for m, l in N.items():
            p, o = Y[m][g], y[g]; C = np.stack([np.bincount(bi, w, len(ub)) for w in (p & o, ~p & o, p & ~o, ~p & ~o)]); K[m] = kappa(*(W @ C.T).T); h, mi, fa, _ = c = C.sum(1)
            s = P[m][g] if m in P else None; e = pd.DataFrame(dict(sid=d.sid[g], o=o, s=s if s is not None else p)).groupby("sid").mean()
            md.append(f"|{l}|{kappa(*c):.2f}（{np.quantile(K[m], .025):.2f}〜{np.quantile(K[m], .975):.2f}）|{h / max(h + mi, 1):.2f}|{fa / max(h + fa, 1):.2f}|" + (f"{roc_auc_score(o, s):.3f}|{average_precision_score(o, s):.3f}|" if s is not None else "–|–|") + f"{spearmanr(e.o, e.s)[0]:.2f}|")
            rep.setdefault(lab, {})[m] = dict(kappa=float(kappa(*c)), lo=float(np.quantile(K[m], .025)), hi=float(np.quantile(K[m], .975)))
        D = lambda a, b: "%+.3f（%+.3f〜%+.3f）" % (rep[lab][a]["kappa"] - rep[lab][b]["kappa"], *np.quantile(K[a] - K[b], [.025, .975]))  # noqa: E731
        md += ["", f"衛星の価値 M2−M0：{D('M2', 'M0')}　深層学習の価値 M3−M2：{D('M3', 'M2')}　平均 M4−M2：{D('M4', 'M2')}", ""]
    r = d.assign(y=y, p=P["M4"], h=Y["BEST"])[mt].groupby("sid"); md += ["## 山の局ごと（学習側で選んだ最良）", "", "|局|霧|標本|当たり|空振り|", "|---|---:|---:|---:|---:|"]
    for s, q in r: md.append(f"|{s}|{int(q.y.sum())}|{len(q)}|{(q.h & q.y).sum() / max(q.y.sum(), 1):.2f}|{(q.h & ~q.y).sum() / max(q.h.sum(), 1):.2f}|")
    A = d[sets["M2"]]; from sklearn.inspection import permutation_importance as PI
    i = RNG.permutation(np.flatnonzero(fold != 0)); i = np.concatenate([i[y[i]], i[~y[i]][:40 * int(y[i].sum())]]); mod = H(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, max_features=.4, random_state=0).fit(A.iloc[i], y[i])
    j = np.flatnonzero(fold == 0); im = PI(mod, A.iloc[j], y[j], scoring="average_precision", n_repeats=2, random_state=0, max_samples=min(1.0, 40000 / len(j))); md += ["", "効いた変数（上位12、M2）：" + "、".join(f"{A.columns[k]} {im.importances_mean[k]:.3f}" for k in np.argsort(-im.importances_mean)[:12]), ""]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); json.dump(rep, open("res/fog_ml.json", "w"), indent=1); print("\n".join(md))


if __name__ == "__main__": main()
