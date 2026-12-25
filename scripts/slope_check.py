"""Checks of the slope cloud model (docs/SLOPE_CHECK_PLAN.md). era5 MONTH | run"""
import sys, glob, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hima500 as hm, slope_model as sm, fog_ml_extract as fx
RNG = np.random.default_rng(0)


def st500(): s = fx.stations(); return s[s.elev >= 500].drop_duplicates("sid").reset_index(drop=True)


def era5(month):
    import xarray as xr
    s = st500(); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values
    i = np.array([int((90 - y) / .25) for y in s.lat])[:, None, None] + np.arange(-1, 3)[None, :, None]; j = np.array([int(x / .25) for x in s.lon])[:, None, None] + np.arange(-1, 3)[None, None, :]
    p = pd.Period(month, "M"); T = [pd.Timestamp(p.year, p.month, d, h) for d in range(1, p.days_in_month + 1, 3) for h in range(0, 24, 3)]; lv = [list(ds.level.values).index(x) for x in sm.LV]
    def g(v, t):
        for k in range(4):
            try: a = ds[v].sel(time=t) if "time" in ds[v].dims else ds[v]; a = a.values; return (a[lv][:, i, j] if a.ndim == 3 else a[i, j]).astype(np.float32)
            except Exception as e: err = e; time.sleep(4)  # noqa: BLE001
        raise err
    P, Q, K = [], [], []
    for t in T:
        try:
            with ThreadPoolExecutor(3) as ex: r = list(ex.map(lambda v: g(v, t), sm.PV + sm.SV))
        except Exception as e: print("OUT FAIL", t, str(e)[:100]); continue  # noqa: BLE001
        P.append(np.stack(r[:5])); Q.append(np.stack(r[5:])); K.append(t.isoformat())
    Path("se").mkdir(exist_ok=True); np.savez_compressed(f"se/s_{month}.npz", P=np.array(P), Q=np.array(Q), t=np.array(K), la=la[i[:, :, 0]], lo=lo[j[:, 0, :]], sid=s.sid.to_numpy(str)); print("OUT", month, len(K), "of", len(T), "stations", len(s))


def local(lat, lon):
    """500 m terrain around a station, using the same functions as in training. Returns the terrain dict and upwind heights at the centre."""
    import rasterio as rio, stewartia_species as ss
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    n = 60; w, no = lon - (n + .5) * hm.D, lat + (n + .5) * hm.D; z = np.zeros((2 * n + 1,) * 2, np.float32)
    for a in range(int(np.floor(no - (2 * n + 1) * hm.D)), int(np.floor(no)) + 1):
        for b in range(int(np.floor(w)), int(np.floor(w + (2 * n + 1) * hm.D)) + 1):
            try: f = rio.open(ss.glo90(b, a))
            except rio.errors.RasterioIOError: continue
            with f: t = np.full(z.shape, np.nan, np.float32); reproject(rio.band(f, 1), t, dst_transform=from_origin(w, no, hm.D, hm.D), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
            z = np.where(np.isfinite(t) & (t != 0), t, z)
    s = hm.LAT, hm.LON; hm.LON, hm.LAT = np.meshgrid(lon + (np.arange(2 * n + 1) - n) * hm.D, lat - (np.arange(2 * n + 1) - n) * hm.D); T, up = sm.terrain(z); hm.LAT, hm.LON = s
    return {k: v[n:n + 1, n:n + 1] for k, v in T.items()}, up[:, n:n + 1, n:n + 1]


def kap(p, y): a, b, c, d = (p & y).sum(), (~p & y).sum(), (p & ~y).sum(), (~p & ~y).sum(); n = len(y); e = ((a + c) * (a + b) + (b + d) * (c + d)) / n ** 2; return ((a + d) / n - e) / (1 - e) if e < 1 else np.nan


def run():
    from sklearn.ensemble import HistGradientBoostingClassifier as G
    from sklearn.metrics import roc_auc_score as auc
    new = lambda: G(max_iter=250, learning_rate=.08, max_leaf_nodes=48, min_samples_leaf=300, l2_regularization=1., random_state=0)  # noqa: E731
    Z = [np.load(f) for f in sorted(glob.glob("h/**/h_*.npz", recursive=True))]; z = Z[0]["z"]; a = np.concatenate([q["a"] for q in Z]); hi = np.unpackbits(np.concatenate([q["h"] for q in Z]), axis=1)[:, :z.size].reshape(-1, *z.shape).astype(bool)
    t = pd.to_datetime(np.concatenate([q["t"] for q in Z]), format="ISO8601").tz_convert(None); Y = sm.cube(a, hi, np.asarray(t.hour), np.asarray(t.month)); del a, hi
    E = [np.load(f) for f in sorted(glob.glob("e/**/e_*.npz", recursive=True))]; la, lo = E[0]["la"], E[0]["lo"]; P = np.concatenate([q["P"] for q in E]); Q = np.concatenate([q["Q"] for q in E]); te = {pd.Timestamp(str(x)): i for i, x in enumerate(np.concatenate([q["t"] for q in E]))}; W = [(te.get(x.floor("h")), te.get(x.ceil("h"))) for x in t]
    T, up = sm.terrain(z); reg = np.full(z.shape, -1); day = np.asarray((t - pd.Timestamp("2023-08-01")).days // 10); L8 = sm.LV.index(850); md = ["# 斜面の雲モデルの確認", "", "手順：docs/SLOPE_CHECK_PLAN.md", "", "## 1 風向きでの入れ替わり（同じ標高帯の中、pp）", "", "|範囲|向き|北（西）風の時刻|南（東）風の時刻|差 北−南（西−東）：北（西）風|同：南（東）風|入れ替わりの大きさ|", "|---|---|---:|---:|---:|---:|---|"]; ok1 = 0
    for k, (w, e, s, no) in enumerate(hm.REG.values()): reg[(hm.LON > w) & (hm.LON < e) & (hm.LAT > s) & (hm.LAT < no) & (z >= 200)] = k
    gx, gy = T["zxs"], T["zys"]                                              # uphill gradient eastward / northward: north-facing slope has gy < 0
    for k, n in enumerate(hm.REG):
        m = reg == k; c = [int((la[0] - hm.LAT[m].mean()) / .25 + .5), int((hm.LON[m].mean() - lo[0]) / .25 + .5)]
        for ax, comp, g_, o_ in (("南北", 3, gy, gx), ("東西", 2, -gx, gy)):
            f1, f2 = m & (g_ < -.03) & (abs(g_) > abs(o_)), m & (g_ > .03) & (abs(g_) > abs(o_)); b = np.floor(z / 100).astype(int); bs = [q for q in np.unique(b[m]) if (f1 & (b == q)).sum() >= 8 and (f2 & (b == q)).sum() >= 8]
            if not bs: md.append(f"|{n}|{ax}||||||"); continue
            wt = np.array([min((f1 & (b == q)).sum(), (f2 & (b == q)).sum()) for q in bs], float); wt /= wt.sum(); V = np.array([np.nan if None in x else (P[x[0], comp, L8, c[0], c[1]] + P[x[1], comp, L8, c[0], c[1]]) / 2 for x in W]); D = np.full(len(t), np.nan)
            for i in np.flatnonzero(abs(V) > 3):
                o = Y[i]; v = 0.; ww = 0.
                for q, x in zip(bs, wt):
                    p1, p2 = o[f1 & (b == q)], o[f2 & (b == q)]; p1, p2 = p1[p1 < 255], p2[p2 < 255]
                    if len(p1) > 3 and len(p2) > 3: v += x * (p1.mean() - p2.mean()); ww += x
                if ww > .5: D[i] = 100 * v / ww
            # wind from the side that slope 1 faces: north wind (v<0) for north-facing; west wind (u>0) for west-facing
            g = np.isfinite(D); A = g & ((V < -3) if comp == 3 else (V > 3)); B = g & ((V > 3) if comp == 3 else (V < -3)); u = np.unique(day[g]); sA, nA, sB, nB = (np.array([x[(day == d) & M].sum() for d in u]) for x, M in ((np.nan_to_num(D), A), (A.astype(float), A), (np.nan_to_num(D), B), (B.astype(float), B))); r = RNG.integers(0, len(u), (2000, len(u))); q = np.quantile(sA[r].sum(1) / nA[r].sum(1) - sB[r].sum(1) / nB[r].sum(1), [.025, .975]); ok1 += q[0] > 0
            md.append(f"|{n}|{ax}|{A.sum()}|{B.sum()}|{D[A].mean():+.1f}|{D[B].mean():+.1f}|{D[A].mean() - D[B].mean():+.1f}（{q[0]:+.1f}〜{q[1]:+.1f}）|")
    md += ["", f"{ok1}/10で下限が0より上 → {'合格' if ok1 >= 7 else '不合格'}"]; print("\n".join(md), flush=True)
    pts = []
    for k in range(5): i = np.argwhere(reg == k); pts.append(i[RNG.permutation(len(i))[:1500]])
    pts = np.concatenate(pts); px = (pts[:, 0], pts[:, 1]); rg = reg[px]; X, y, pi = [], [], []
    for i, x in enumerate(t):
        if None in W[i]: continue
        T["hour"], T["month"] = x.hour + x.minute / 60, x.month; ff, nm = sm.feats((P[W[i][0]] + P[W[i][1]]) / 2, (Q[W[i][0]] + Q[W[i][1]]) / 2, la, lo, px, T, up, i); o = Y[i][px]; k = o < 255; X.append(np.hstack(ff)[k]); y.append(o[k]); pi.append(np.flatnonzero(k))
    X, y, pi = map(np.concatenate, (X, y, pi)); R = rg[pi]; nm = sum(nm, []); cn = [i for i, q in enumerate(nm) if q not in ("hour", "month")]; cs = [i for i in range(len(nm)) if nm[i] not in ("slope", "north", "east")]; p = np.zeros(len(y), np.float32)
    for k in range(5): tr = np.flatnonzero(R != k); tr = tr[RNG.permutation(len(tr))[:1_500_000]]; p[R == k] = new().fit(X[np.ix_(tr, cs)], y[tr]).predict_proba(X[R == k][:, cs])[:, 1]
    md += ["", "向き・傾斜を抜いたモデル（DS）の「同じ標高での差」の相関："]; q = []
    for k, n in enumerate(hm.REG):
        u = np.flatnonzero(rg == k); fr = lambda v: np.bincount(pi, v, len(rg))[u] / np.maximum(np.bincount(pi, minlength=len(rg))[u], 1); zz = z[px][u]  # noqa: E731
        def res(f): d = pd.DataFrame(dict(f=f, z=zz, b=np.floor(zz / 100))).groupby("b").filter(lambda g: len(g) >= 15); g = d.groupby("b").mean(); return d.f - np.interp(d.z, g.z, g.f)
        q.append(float(np.corrcoef(res(fr(y.astype(float))), res(fr(p)))[0, 1]))
    md[-1] += "、".join(f"{n} {v:.2f}" for n, v in zip(hm.REG, q)) + f" → {sum(v >= .3 for v in q)}/5"; print(md[-1], flush=True)
    tr = RNG.permutation(len(y))[:2_500_000]; M = new().fit(X[np.ix_(tr, cn)], y[tr]); del X
    # ---- fog at mountain stations
    F = [np.load(f) for f in sorted(glob.glob("se/**/s_*.npz", recursive=True))]; S = st500().set_index("sid"); sid = list(F[0]["sid"]); C = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in glob.glob("tr/**/truth_*.csv.gz", recursive=True)]); C["t"] = pd.to_datetime(C.t, utc=True).dt.floor("h").dt.tz_localize(None); C = C[C.fog.notna()].drop_duplicates(["sid", "t"]).set_index(["sid", "t"]).fog; O = []
    for j, s_ in enumerate(sid):
        if s_ not in C.index.get_level_values(0): continue
        TT, uu = local(S.lat[s_], S.lon[s_]); zp = float(TT["z"][0, 0]); TT["z"] = np.array([[S.elev[s_]]], np.float32); c = C[s_]; sv = hm.LAT, hm.LON; hm.LAT, hm.LON = np.array([[S.lat[s_]]]), np.array([[S.lon[s_]]])
        for f in F:
            for i, x in enumerate(f["t"]):
                x = pd.Timestamp(str(x))
                if x not in c.index: continue
                TT["hour"], TT["month"] = x.hour, x.month; ff, _ = sm.feats(f["P"][i][:, :, j], f["Q"][i][:, j], f["la"][j], f["lo"][j], (np.array([0]), np.array([0])), TT, uu, 0); O.append((s_, x, float(c[x]) > 0, zp, *np.hstack(ff)[0]))
        hm.LAT, hm.LON = sv; print("station", s_, S.name[s_] if "name" in S else "", len(O), flush=True)
    d = pd.DataFrame(O, columns=["sid", "t", "fog", "zp"] + nm); d["DN"] = M.predict_proba(d[nm].to_numpy(np.float32)[:, cn])[:, 1]; d["blk"] = (d.t - pd.Timestamp("2023-08-01")).dt.days // 10; d["lh"] = (d.t.dt.hour + d.sid.map(S.lon) / 15) % 24; d["night"] = (d.lh < 6) | (d.lh >= 18)
    md += ["", "## 2 山の観測所の霧（夜を含む、霧は学習に不使用）", "", "|局|標高|500 m平均の標高|時刻|霧|DN|その標高の湿度|下層雲量|", "|---|---:|---:|---:|---:|---:|---:|---:|"]; SC = ["DN", "rhz", "lcc"]; use = []
    for s_, g in d.groupby("sid"):
        nf = int(g.fog.sum()); r = [auc(g.fog, g[c]) if nf >= 5 else np.nan for c in SC]; md.append(f"|{S['name'][s_]}|{S.elev[s_]:.0f}|{g.zp.iloc[0]:.0f}|{len(g)}|{nf}|" + "|".join("" if np.isnan(v) else f"{v:.2f}" for v in r) + "|"); use += [s_] if nf >= 5 else []
    def sc(g, c):
        o = w = 0
        for _, q in g.groupby("k"):
            n1 = q.fog.sum()
            if 0 < n1 < len(q): o += n1 * auc(q.fog, q[c]); w += n1
        return o / w
    def rep(e, lab):
        e = e.assign(k=e.sid); G_ = {s_: [q for _, q in g.groupby("blk")] for s_, g in e.groupby("sid")}; v = {c: sc(e, c) for c in SC}; B = []; ids = list(G_)
        for _ in range(500):
            L = []
            for n_, s_ in enumerate(RNG.choice(ids, len(ids))): L += [G_[s_][i].assign(k=n_) for i in RNG.integers(0, len(G_[s_]), len(G_[s_]))]
            q = pd.concat(L); B.append([sc(q, c) for c in SC])
        B = np.array(B); q = np.quantile(B[:, 0] - B[:, 1], [.025, .975]); q2 = np.quantile(B[:, 0] - B[:, 2], [.025, .975]); md.append(f"|{lab}|{len(ids)}|{int(e.fog.sum())}|{v['DN']:.3f}|{v['rhz']:.3f}|{v['lcc']:.3f}|{v['DN'] - v['rhz']:+.3f}（{q[0]:+.3f}〜{q[1]:+.3f}）|{v['DN'] - v['lcc']:+.3f}（{q2[0]:+.3f}〜{q2[1]:+.3f}）|"); return q[0] > 0
    e = d[d.sid.isin(use)]; md += ["", "|集計|局|霧|DN|湿度|下層雲量|DN−湿度|DN−下層雲量|", "|---|---:|---:|---:|---:|---:|---|---|"]; g = rep(e, "全体（主要）"); rep(e[~e.sid.str.startswith("47818")], "雲仙岳を除く"); rep(e[~e.night], "昼"); rep(e[e.night], "夜")
    md += [""]
    for c in SC:
        pr = np.zeros(len(e), bool)
        for s_ in use: q = e[e.sid != s_]; th = np.quantile(q[c], np.linspace(.3, .995, 120)); b = th[np.argmax([kap(q[c].to_numpy() >= x, q.fog.to_numpy()) for x in th])]; i = (e.sid == s_).to_numpy(); pr[i] = e[c].to_numpy()[i] >= b
        yy = e.fog.to_numpy(); md.append(f"- {c}：κ {kap(pr, yy):.2f}、当たり {(pr & yy).sum() / yy.sum():.2f}、空振り {(pr & ~yy).sum() / max(pr.sum(), 1):.2f}")
    m = e.groupby("sid").agg(f=("fog", "mean"), p=("DN", "mean"), r=("rhz", "mean"), z=("z", "first")); md += ["", f"局どうしの霧の割合との順位相関（{len(m)}局）：DN {m.f.corr(m.p, 'spearman'):.2f}、湿度 {m.f.corr(m.r, 'spearman'):.2f}、標高 {m.f.corr(m.z, 'spearman'):.2f}", "", f"判定：{'合格' if g else '不合格'}"]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": run() if sys.argv[1] == "run" else era5(sys.argv[2])
