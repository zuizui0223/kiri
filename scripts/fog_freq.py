"""Can mean annual fog days be predicted at unseen places? (docs/FOG_FREQ_PLAN.md)"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fog_ml_model as M, public_benchmark as pb
from scipy.stats import spearmanr
RNG = np.random.default_rng(20261224)


def earthenv(lon, lat):
    import rasterio as rio, requests
    fs = {f["name"]: f for f in requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json()}; o = {}
    for m in range(1, 13):
        f = fs[f"MCD09_mean_{m:02d}.tif"]
        for k in range(4):
            r = requests.get(f["download_url"], timeout=600)
            if r.ok and len(r.content) == f["size"]: break
        else: raise IOError(m)
        Path("e.tif").write_bytes(r.content)
        with rio.open("e.tif") as s: v = np.array([x[0] for x in s.sample(zip(lon, lat))], float); v[v == s.nodata] = np.nan
        o[m] = v / 1e4
    g = lambda ms: np.nanmean([o[m] for m in ms], 0)  # noqa: E731
    return g(range(1, 13)), g((6, 7, 8)), g((12, 1, 2))


def fit_predict(A, y, B):
    from sklearn.linear_model import RidgeCV
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    med = np.nanmedian(A, 0); A, B = np.where(np.isfinite(A), A, med), np.where(np.isfinite(B), B, med)
    lo, hi = A.min(0), A.max(0)
    r = make_pipeline(StandardScaler(), RidgeCV(np.geomspace(.3, 1000, 25))).fit(A, y).predict(np.clip(B, lo, hi))
    return (r + ExtraTreesRegressor(400, min_samples_leaf=3, max_features=.5, random_state=0, n_jobs=-1).fit(A, y).predict(B)) / 2


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    d = M.load(True); print("OUT all samples", len(d), d.sid.nunique())
    J = pb.panels(Path("inv"))["D_fog_days_all_jma"]; J["sid"] = J.isd.astype(str); J["days"] = J.y * 365
    print("OUT JMA stations", len(J), "with Himawari samples", J.sid.isin(d.sid).sum(), "missing, highest:", J[~J.sid.isin(d.sid)].sort_values("elev")["name"].tail(6).tolist())
    J = J[J.sid.isin(d.sid)].reset_index(drop=True)
    wat = (d["mask"] >= 2) & d.phase.between(1, 2); ngt, dawn = d.sza > 95, d.hs.gt(.3) & d.hc.lt(.8)          # dawn = about 2-9 h local solar time
    f = pd.DataFrame(dict(sid=d.sid, water=wat, low=wat & (d.cth_above < 800), touch=wat & (d.base_minus_elev <= 0) & (d.cth_above > 0), cloud=d["mask"] >= 2,
        nfog=(d.d13_7 > 2).where(ngt), nfog3=(d.d13_7_n3 > 1.5).where(ngt), wat_dawn=wat.where(dawn), cod=d.cod_win, rho=d.rho_above, dpd=d.dpd_adj,
        sat=(d.dpd_adj < 1), sat_dawn=(d.dpd_adj < 1).where(dawn), base=(d.cbh_minus_elev < 100).where(d.cbh_minus_elev.notna()), lcc=d.low_cloud_cover, wind=d.wind, blh=d.boundary_layer_height, sst=d.sst_t))
    F = f.set_index("sid").astype(float).groupby(level=0).mean(); F = F.add_prefix("h_"); ter = d.groupby("sid")[["rise", "drop", "tpi", "relief3"]].first()
    J = J.join(F, on="sid").join(ter, on="sid"); J["ee_y"], J["ee_s"], J["ee_w"] = earthenv(J.lon, J.lat)
    import stewartia_climate as cl
    for v in ("tas", "pr", "hurs"):
        for se, ms in (("jja", (6, 7, 8)), ("djf", (12, 1, 2))):
            if v == "hurs" and se == "djf": continue
            J[f"{v}_{se}"] = np.mean([cl.to_units(v, *cl.fetch_sample(f"{v}/CHELSA_{v}_{m:02d}_1981-2010_V.2.1.tif", J.lon.to_numpy(), J.lat.to_numpy())) for m in ms], 0)
    B1 = ["elev", "ee_y", "ee_s", "ee_w"]; B2 = B1 + ["rise", "drop", "tpi", "relief3", "tas_jja", "tas_djf", "pr_jja", "pr_djf", "hurs_jja", "lat", "lon"]; HX = list(F.columns) + ["p1"]
    S = {"標高だけ": ["elev"], "B1 標高＋公開の雲": B1, "B2 公開データすべて": B2, "N1 B1＋衛星・気象": B1 + HX, "N2 B2＋衛星・気象": B2 + HX}
    skip = {"sid", "t", "fog", "lat", "lon", "R0", "l1"}; tc = [c for c in d.columns if c not in skip and not re.search(r"^(2m_|10m_|cloud_base|geopot|surface_p|skin)", c)]
    X = d[tc].to_numpy(np.float32); hy = d.fog.to_numpy(float)
    key = lambda t: t.lat.round().astype(int).astype(str) + "_" + t.lon.round().astype(int).astype(str)  # noqa: E731
    cells = np.array(sorted(set(key(d)) | set(key(J)))); dc = np.searchsorted(cells, key(d)); jc = np.searchsorted(cells, key(J)); y = np.log1p(J.days.to_numpy()); P = {k: np.zeros(len(J)) for k in S}
    ids = {s: i for i, s in enumerate(J.sid)}; di = d.sid.map(ids).fillna(-1).astype(int).to_numpy()

    def stage1(tr, te):
        q = np.flatnonzero(tr & np.isfinite(hy)); pos, neg = q[hy[q] > 0], q[hy[q] == 0]; i = np.concatenate([pos, RNG.choice(neg, min(len(neg), 30 * len(pos)), replace=False)])
        m = H(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, max_features=.4, random_state=0).fit(X[i], hy[i] > 0)
        j = np.flatnonzero(te & (di >= 0)); p = m.predict_proba(X[j])[:, 1]; return np.bincount(di[j], p, len(J)) / np.maximum(np.bincount(di[j], minlength=len(J)), 1)
    R = 5
    for rep in range(R):
        fo = RNG.permutation(np.arange(len(cells)) % 5); df, jf = fo[dc], fo[jc]
        for k in range(5):
            tr, te = jf != k, jf == k; p1 = np.zeros(len(J))
            p1[te] = stage1(df != k, df == k)[te]
            for l in range(5):
                if l != k: p1[jf == l] = stage1((df != k) & (df != l), df == l)[jf == l]
            G = J.assign(p1=np.log(p1 + 1e-4))
            for n, c in S.items(): A = G[c].to_numpy(float); P[n][te] += fit_predict(A[tr], y[tr], A[te]) / R
        print("OUT rep", rep, {n: round(spearmanr(P[n], y)[0], 2) for n in S}, flush=True)
    ub, bi = np.unique(jc, return_inverse=True); idx = [np.flatnonzero(bi == b) for b in range(len(ub))]; bs = [np.concatenate([idx[b] for b in RNG.integers(0, len(ub), len(ub))]) for _ in range(2000)]
    dy = J.days.to_numpy(); mt = J.elev.to_numpy() >= 500; rh = lambda n, i: spearmanr(P[n][i], dy[i])[0]; er = lambda n, i: np.abs(np.expm1(P[n][i]) - dy[i]).mean()  # noqa: E731
    al = np.arange(len(J)); q = lambda v: "（%+.2f〜%+.2f）" % tuple(np.nanquantile(v, [.025, .975])); BR = {n: np.array([rh(n, i) for i in bs]) for n in S}; BE = {n: np.array([er(n, i) for i in bs]) for n in S}  # noqa: E731
    md = ["# 霧の平均的な多さの予測", "", "手順：docs/FOG_FREQ_PLAN.md", "", f"{len(J)}局、霧日数の中央値 {np.median(dy):.0f}日/年（最大 {dy.max():.0f}）。山（500 m以上）{mt.sum()}局。何も使わない予測（中央値）の誤差 {np.abs(dy - np.median(dy)).mean():.1f}日。", "",
          "|使った情報|順位相関|誤差（日/年）|山の順位相関|山の誤差|", "|---|---|---:|---:|---:|"]
    for n in S: md.append(f"|{n}|{rh(n, al):.2f}{q(BR[n])}|{er(n, al):.1f}|{rh(n, mt):.2f}|{er(n, mt):.1f}|")
    md += ["", "|比較|順位相関の差|誤差の差（負＝良い）|", "|---|---|---|"]
    ks = list(S)
    for a, b in ((3, 1), (4, 2), (2, 1), (4, 1)): a, b = ks[a], ks[b]; md.append(f"|{a} − {b}|{rh(a, al) - rh(b, al):+.2f}{q(BR[a] - BR[b])}|{er(a, al) - er(b, al):+.1f}{q(BE[a] - BE[b])}|")
    md += ["", "|山の局|実測|" + "|".join(ks[1:]) + "|", "|---|---:|" + "---:|" * 4]; md += [f"|{J['name'][i]}|{dy[i]:.0f}|" + "|".join(f"{np.expm1(P[n][i]):.0f}" for n in ks[1:]) + "|" for i in np.flatnonzero(mt)]
    cor = {c: round(spearmanr(J[c], dy, nan_policy="omit")[0], 2) for c in B2 + list(F.columns)}; md += ["", "単独の順位相関（全局、上位12）：" + "、".join(f"{c} {v:+.2f}" for c, v in sorted(cor.items(), key=lambda t: -abs(t[1]))[:12]), ""]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); json.dump({n: float(rh(n, al)) for n in S}, open("res/freq.json", "w")); print("\n".join(md))


if __name__ == "__main__": main()
