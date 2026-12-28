"""Does summer low cloud explain where Theligonum japonicum and other water-dependent plants occur? (docs/THELIGONUM_PLAN.md). fetch | cells | stats. Coordinates stay out of Git."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
D = .05; N0, W0 = 46., 122.; NI, NJ = 440, 500; CL = ["tas_jja", "tas_djf", "pr_jja", "pr_djf", "z"]; MN = ("may", "jun", "jul", "aug", "sep", "oct")
cid = lambda la, lo: np.floor((N0 - np.asarray(la)) / D).astype(int) * NJ + np.floor((np.asarray(lo) - W0) / D).astype(int)  # noqa: E731


def fetch():
    import fog_taxa as ft
    k = ft.get("species/match", name="Theligonum japonicum", kingdom="Plantae")["usageKey"]; R, off = [], 0
    while True:
        r = ft.get("occurrence/search", taxonKey=k, limit=300, offset=off, **ft.BASE); R += [dict(lat=x["decimalLatitude"], lon=x["decimalLongitude"], unc=x.get("coordinateUncertaintyInMeters"), year=x.get("year"), ds=x.get("datasetKey")) for x in r["results"] if ft.keep(x)]; off += 300
        if r.get("endOfRecords") or off > 9000: break
    d = pd.DataFrame(R); print("OUT Theligonum records", len(d), "uncertainty stated %.2f" % d.unc.notna().mean(), "above 5 km", int((d.unc > 5000).sum())); d = d[~(d.unc > 5000)]; d["cell"] = cid(d.lat, d.lon); Path("th").mkdir(exist_ok=True); d.to_csv("th/th.csv", index=False); u = d.drop_duplicates("cell"); print("OUT cells", len(u), "Sado", int((u.lat.between(37.7, 38.4) & u.lon.between(138.1, 138.7)).sum()), "Kyushu", int((u.lat.between(30, 34) & u.lon.between(129, 132.2)).sum()), "latitude range", round(u.lat.min(), 1), round(u.lat.max(), 1), "datasets", d.ds.nunique())


def cells():
    import rasterio as rio, stewartia_climate as cl, earthenv_direct as ed
    O = {}
    def agg(a): m = np.isfinite(a); q = lambda x: x.reshape(NI, 10, NJ, 10).sum((1, 3)); n = q(m.astype(float)); return np.where(n >= 20, q(np.where(m, a, 0).astype(float)) / np.maximum(n, 1), np.nan)  # noqa: E731
    def rd(f, b, nod=65535, s=1e-4):
        with rio.open(f"z17/{f}") as r: a = r.read(r.descriptions.index(b) + 1 if isinstance(b, str) else b).astype(np.float32); return np.where(a == nod, np.nan, a * s)
    for m in MN: O["k_" + m] = agg(rd("kiri_slope_cloud_500m_total_by_month.tif", "total_" + m))
    O["k_all"] = agg(rd("kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate")); O["k_warm"] = agg(rd("kiri_slope_cloud_500m.tif", "warm")); w = rd("kiri_slope_cloud_500m.tif", "warm"); z = rd("kiri_slope_cloud_500m_quality.tif", 4, 255, 20.); O["z"] = agg(np.where(np.isfinite(w), z, np.nan)); O["k_sum"] = (O["k_jul"] + O["k_aug"]) / 2; ok = np.isfinite(O["k_sum"] + O["z"]).ravel(); I = np.flatnonzero(ok); la, lo = N0 - (I // NJ + .5) * D, W0 + (I % NJ + .5) * D; T = pd.DataFrame({k: v.ravel()[I] for k, v in O.items()}); T["cell"], T["lat"], T["lon"] = I, la, lo
    E, t = ed.ee()
    for k, m in enumerate(MN): a = np.nanmean([ed.at(E[k], t, lo + dx, la + dy) for dx in (-.0167, 0, .0167) for dy in (-.0167, 0, .0167)], 0); T["e_" + m] = a
    T["e_sum"] = (T.e_jul + T.e_aug) / 2
    for v, se, ms in (("tas", "jja", (6, 7, 8)), ("tas", "djf", (12, 1, 2)), ("pr", "jja", (6, 7, 8)), ("pr", "djf", (12, 1, 2))): T[f"{v}_{se}"] = np.mean([cl.to_units(v, *cl.fetch_sample(f"{v}/CHELSA_{v}_{m:02d}_1981-2010_V.2.1.tif", lo, la)) for m in ms], 0)
    Path("th").mkdir(exist_ok=True); T.to_pickle("th/cells.pkl"); print("OUT cells", len(T), T.drop(columns="cell").describe().loc[["mean", "std", "min", "max"]].round(2).T.to_string().replace("\\n", "\\nOUT "))


def prep(T, pres, bg):
    """Presence cells and target-group background cells within 150 km of a presence; standardised quadratic climate and the cloud columns."""
    P = T[T.cell.isin(pres)]; B = T[T.cell.isin(bg) & ~T.cell.isin(pres)]
    if len(P) < 40: return None
    p = np.radians(np.c_[P.lat, P.lon * np.cos(np.radians(36))]); q = np.radians(np.c_[B.lat, B.lon * np.cos(np.radians(36))]); from_ = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(p).query(q)[0] * 6371 <= 150; B = B[from_]
    if len(B) < 80: return None
    d = pd.concat([P.assign(y=1), B.assign(y=0)]); C = d[CL].to_numpy(float); C = (C - C.mean(0)) / C.std(0); X = np.c_[C, C ** 2]; X = (X - X.mean(0)) / X.std(0); return d, X, ((d.lat // 1) * 1000 + d.lon // 1).to_numpy().astype(int)


def lr(X, y, l2=1.):
    """Class-balanced logistic regression with a small ridge (Newton steps)."""
    w = np.where(y == 1, .5 / y.mean(), .5 / (1 - y.mean())); A = np.c_[np.ones(len(X)), X]; b = np.zeros(A.shape[1]); R = np.eye(len(b)) * l2; R[0, 0] = 1e-6
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30))); g = A.T @ (w * (p - y)) + R @ b; H = (A * (w * p * (1 - p))[:, None]).T @ A + R; s = np.linalg.solve(H, g); b -= s
        if abs(s).max() < 1e-6: break
    return b


sd = lambda v: ((v - v.mean()) / v.std())[:, None]  # noqa: E731


def coef(d, X, col): y = d.y.to_numpy(); return lr(np.c_[X, sd(d[col].to_numpy(float))], y)[-1]


def cv(d, X, blk, cols, rng, rep=20):
    from sklearn.metrics import roc_auc_score as auc
    y = d.y.to_numpy(); ub = np.unique(blk); S = {k: [] for k in cols}; M = {k: (X if k == "C" else np.c_[X, *[sd(d[c].to_numpy(float)) for c in k.split("+")]]) for k in cols}
    for _ in range(rep):
        f = dict(zip(ub, rng.permutation(len(ub)) % 5)); g = np.array([f[b] for b in blk]); o = {k: np.full(len(y), np.nan) for k in cols}
        for j in range(5):
            tr = g != j
            if y[tr].sum() < 10 or (1 - y[tr]).sum() < 10 or tr.all(): continue
            for k in cols: b = lr(M[k][tr], y[tr]); o[k][~tr] = 1 / (1 + np.exp(-np.clip(b[0] + M[k][~tr] @ b[1:], -30, 30)))
        v = np.isfinite(o[cols[0]]); w = np.where(y == 1, .5 / y[v].mean(), .5 / (1 - y[v].mean()))
        for k in cols: p = np.clip(o[k][v], 1e-6, 1 - 1e-6); S[k].append((auc(y[v], p), float(-(w[v] * (y[v] * np.log(p) + (1 - y[v]) * np.log(1 - p))).mean())))
    return {k: np.mean(v, 0) for k, v in S.items()}


def stats():
    rng = np.random.default_rng(0); T = pd.read_pickle(glob.glob("th/**/cells.pkl", recursive=True)[0]); T = T[np.isfinite(T[CL + ["k_sum", "e_sum"]]).all(axis=1)]; R = pd.read_csv(glob.glob("fog_rec/**/records.csv", recursive=True)[0]); R["cell"] = cid(R.lat, R.lon); th = set(pd.read_csv("th/th.csv").cell); bg = set(R[R.grp == "vascular"].cell); d, X, blk = prep(T, th, bg); y = d.y.to_numpy(); o = ["# ヤマトグサと、夏の低い雲：結果", "", "手順：docs/THELIGONUM_PLAN.md", "", f"ヤマトグサの区画 {int(y.sum())}、比べる区画 {int((1 - y).sum())}（約5 km）。気候をそろえる前の7・8月の総量：ある区画 {100 * d.k_sum[y == 1].mean():.1f}%、ほか {100 * d.k_sum[y == 0].mean():.1f}%", ""]; ub = np.unique(blk)
    def boot(d, X, blk, col, n=2000):
        G = {b: np.flatnonzero(blk == b) for b in np.unique(blk)}; K = list(G); r = []
        for _ in range(n):
            i = np.concatenate([G[K[k]] for k in rng.integers(0, len(K), len(K))])
            if d.y.to_numpy()[i].sum() >= 10: r.append(coef(d.iloc[i], X[i], col))
        return coef(d, X, col), *np.quantile(r, [.025, .975])
    b = {c: boot(d, X, blk, c) for c in ("k_sum", "k_all", "e_sum")}; s = cv(d, X, blk, ["C", "k_sum", "e_sum", "k_sum+e_sum"], rng); F = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"  # noqa: E731
    o += ["## 1・2. 気候と標高をそろえた後の効果", "", "|足す雲|係数（1標準偏差あたりの対数オッズ、95%区間）|留保した区画のAUC|対数損失|", "|---|---|---:|---:|", f"|なし（気候・標高だけ）|—|{s['C'][0]:.3f}|{s['C'][1]:.4f}|", f"|kiri 7・8月の総量|**{F(b['k_sum'])}**|{s['k_sum'][0]:.3f}|{s['k_sum'][1]:.4f}|", f"|EarthEnv 7・8月|{F(b['e_sum'])}|{s['e_sum'][0]:.3f}|{s['e_sum'][1]:.4f}|", f"|両方|—|{s['k_sum+e_sum'][0]:.3f}|{s['k_sum+e_sum'][1]:.4f}|", "", f"kiri 5〜10月の総量の係数：{F(b['k_all'])}", ""]
    sado = d.lat.between(37.7, 38.4) & d.lon.between(138.1, 138.7); q = prep(T, th - set(d.cell[sado]), bg - set(d.cell[sado])); ns = boot(*q, "k_sum", 1000) if q else (np.nan,) * 3; o += [f"佐渡（{int((sado & (d.y == 1)).sum())}区画）を除いた係数：{F(ns)}", "", "月ごとの係数（kiri／EarthEnv）：" + "、".join(f"{k + 5}月 {coef(d, X, 'k_' + m):+.2f}／{coef(d, X, 'e_' + m):+.2f}" for k, m in enumerate(MN)), ""]
    # ---- every other species with the same steps
    Q = []
    for (sp, gr), g in R.groupby(["sp", "grp"]):
        c = set(g.cell)
        if len(c) < 40 or gr == "parmelia": continue
        r = prep(T, c, bg if gr == "vascular" else set(R[R.grp.isin(["moss", "liverwort"])].cell) | bg)
        if r is None: continue
        Q.append(dict(sp=sp, name=g.name.iloc[0] if not callable(g.name) else g["name"].iloc[0], grp=gr, family=g.family.iloc[0], cls=g.cls.iloc[0], n=int(r[0].y.sum()), k=coef(*r[:2], "k_sum"), e=coef(*r[:2], "e_sum")))
    Q = pd.DataFrame(Q); rk = lambda v, a: float((Q[v] < a).mean()); fern = Q.cls == 121; hy = Q["name"].astype(str).str.contains("Hymenophyllum|Crepidomanes|Vandenboschia|Trichomanes|Didymoglossum|Abrodictyum|Callistopteris|Cephalomanes"); ep = Q["name"].astype(str).str.contains("Lepisorus|Loxogramme|Pyrrosia|Davallia|Haplopteris|Vittaria|Asplenium|Selliguea|Lemmaphyllum|Pleurosoriopsis|Phlegmariurus|Lycopodium|Dendrobium|Bulbophyllum|Hydrangea hirta") & ~hy; sel = {"コケシノブ科": hy, "着生の多いシダ・ラン": ep, "ほかのシダ": fern & ~hy & ~ep, "苔類": Q.grp == "liverwort", "蘚類": Q.grp == "moss"}; rest = (Q.grp == "vascular") & ~fern & ~ep
    top = rk("k", b["k_sum"][0]); o += [f"## 3. ほかの種との比較（同じ手順、40区画以上の{len(Q)}種）", "", f"ヤマトグサの係数の順位：kiri 上位 {100 * (1 - top):.0f}%（{int((Q.k >= b['k_sum'][0]).sum())}種が同じかそれ以上）、EarthEnv 上位 {100 * (1 - rk('e', b['e_sum'][0])):.0f}%", "", "|群|種数|7・8月の係数の平均：kiri|EarthEnv|ほかの維管束植物との差（kiri）|p（並べ替え）|", "|---|---:|---:|---:|---:|---:|", f"|ほかの維管束植物|{int(rest.sum())}|{Q.k[rest].mean():+.3f}|{Q.e[rest].mean():+.3f}|—|—|"]
    for n, m in sel.items():
        if m.sum() < 3: o.append(f"|{n}|{int(m.sum())}|—|—|—|—|"); continue
        a = np.r_[Q.k[m], Q.k[rest]]; k = int(m.sum()); df = a[:k].mean() - a[k:].mean(); pr = np.array([(lambda z: z[:k].mean() - z[k:].mean())(rng.permutation(a)) for _ in range(5000)]); o.append(f"|{n}|{k}|{Q.k[m].mean():+.3f}|{Q.e[m].mean():+.3f}|{df:+.3f}|{(1 + (abs(pr) >= abs(df)).sum()) / 5001:.3f}|")
    t = Q[Q.n >= 40].sort_values("k", ascending=False).head(25); o += ["", "係数の大きい25種（記述。多重検定の補正なし）：" + "、".join(f"{r['name']}（{r.k:+.2f}、{r.n}）" for _, r in t.iterrows())]; g1, g2, g3, g4 = b["k_sum"][1] > 0, s["k_sum"][1] < s["C"][1], top >= .9, ns[0] > 0
    o += ["", "## 判定", "", f"- 係数の区間の下限が0より上：{'満たす' if g1 else '満たさない'}", f"- 留保した区画の対数損失が下がる：{'満たす' if g2 else '満たさない'}", f"- 上位10%：{'満たす' if g3 else '満たさない'}", f"- 佐渡を除いても同じ向き：{'はい' if g4 else 'いいえ'}", "", f"→ **{'予測どおり。kiriは夏の霧に頼る種の分布を説明する' if g1 and g2 and g3 else '確かめられない'}**"]; Path("res").mkdir(exist_ok=True); Q.drop(columns="sp").round(4).to_csv("res/species.csv", index=False); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": dict(fetch=fetch, cells=cells, stats=stats)[sys.argv[1]]()
