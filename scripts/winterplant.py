"""Do the winter and night layers add to the distribution of evergreen filmy ferns? Same settings as scripts/sdm16.py of the parallel test (docs/WINTERPLANT_PLAN.md). Aggregates only."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
C = ["tas_jja", "tas_djf", "pr_jja", "pr_djf", "z"]; M = {"C": [], "C+Ks": ["Ks"], "C+Kw": ["Kw"], "C+Ks+Kw": ["Ks", "Kw"], "C+Kn": ["Kn"], "C+Ks+Kn": ["Ks", "Kn"], "C+Ks+Kw+Kn": ["Ks", "Kw", "Kn"], "C+Es": ["Es"], "C+Es+Ew": ["Es", "Ew"], "C+Es+Ew+Ks+Kw": ["Es", "Ew", "Ks", "Kw"]}
PAIRS = [("C+Ks+Kw", "C+Ks"), ("C+Kw", "C"), ("C+Ks", "C"), ("C+Kn", "C"), ("C+Ks+Kn", "C+Ks"), ("C+Ks+Kw+Kn", "C+Ks+Kw"), ("C+Es+Ew", "C+Es"), ("C+Ks+Kw", "C+Es+Ew"), ("C+Ks", "C+Es"), ("C+Es+Ew+Ks+Kw", "C+Es+Ew")]; NAME = {"fern": "コケシノブ科", "pseudocamellia": "ナツツバキ", "monadelpha": "ヒメシャラ"}


POST = len(sys.argv) > 1 and sys.argv[1] == "post"                                                        # after seeing the results: low cloud only, or all cloud (low + high)?
if POST: M = {"C": [], "C+Ks+Kw": ["Ks", "Kw"], "C+As": ["As"], "C+As+Aw": ["As", "Aw"], "C+Ls+Hs": ["Ls", "Hs"], "C+Ls+Hs+Lw+Hw": ["Ls", "Hs", "Lw", "Hw"], "C+Es": ["Es"], "C+Es+Ew": ["Es", "Ew"], "C+As+Aw+Es+Ew": ["As", "Aw", "Es", "Ew"]}; PAIRS = [("C+Ks+Kw", "C"), ("C+As", "C"), ("C+As+Aw", "C"), ("C+Ls+Hs+Lw+Hw", "C"), ("C+Es+Ew", "C"), ("C+As+Aw", "C+Ks+Kw"), ("C+As+Aw", "C+Es+Ew"), ("C+Ls+Hs+Lw+Hw", "C+Es+Ew"), ("C+As", "C+Es"), ("C+As+Aw+Es+Ew", "C+Es+Ew")]


def table():
    import winter_dry as wd, earthenv_direct as ed, winterfine as wf
    q = np.load(glob.glob("lay16/**/layers.npz", recursive=True)[0]); i, j = q["i"].astype(int), q["j"].astype(int); D = pd.DataFrame({k: q[k] for k in C}); D["lat"], D["lon"] = 46 - (i + .5) * .005, 122 + (j + .5) * .005
    for k, fn, b in (("Ks", "kiri_slope_cloud_500m_total_estimate", "total_low_cloud_estimate"), ("Kw", "kiri_slope_cloud_500m_nov_apr_day", "day_total_nov_apr"), ("Kn", *NIGHT)): D[k] = wd.v20(fn, b)[i, j]
    X = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in range(1, 13)}
    from affine import Affine
    if POST: S, W = "kiri_slope_cloud_500m", "kiri_slope_cloud_500m_nov_apr_day"; D["Ls"], D["Hs"], D["Lw"], D["Hw"] = (wd.v20(a, b)[i, j] for a, b in ((S, "warm"), (S, "warm_high"), (W, "day_low_nov_apr"), (W, "day_high_nov_apr"))); D["As"], D["Aw"] = D.Ls + D.Hs, D.Lw + D.Hw; print("OUT correlation As-Es %.2f Ks-Es %.2f Aw-Ew %.2f Kw-Ew: see below" % (D.As.corr(pd.Series(np.mean([ed.at(X[m]["a"], Affine(*X[m]["t"]), D.lon, D.lat) for m in range(5, 11)], 0))), D.Ks.corr(pd.Series(np.mean([ed.at(X[m]["a"], Affine(*X[m]["t"]), D.lon, D.lat) for m in range(5, 11)], 0))), D.Aw.corr(pd.Series(np.mean([ed.at(X[m]["a"], Affine(*X[m]["t"]), D.lon, D.lat) for m in wf.MS], 0)))))
    D["Es"] = np.mean([ed.at(X[m]["a"], Affine(*X[m]["t"]), D.lon, D.lat) for m in range(5, 11)], 0); D["Ew"] = np.mean([ed.at(X[m]["a"], Affine(*X[m]["t"]), D.lon, D.lat) for m in wf.MS], 0); D["pixel"] = i * 5000 + j; D["cell"] = ((2 * i + 1) * 3 // 10) * 10000 + ((2 * j + 1) * 3 // 10); n0 = len(D); D = D.dropna().set_index("pixel"); print("OUT pixels", n0, "with every layer", len(D), "correlation Ks-Kw %.2f Kw-z %.2f Kw-pr_djf %.2f Kw-Ew %.2f" % (D.Ks.corr(D.Kw), D.Kw.corr(D.z), D.Kw.corr(D.pr_djf), D.Kw.corr(D.Ew)), flush=True); return D


def spots(d, D):
    d = d[d.unc.isna() | d.unc.between(0, 5000)].copy(); d["pix"] = np.floor((46 - d.lat) * 200).astype(int) * 5000 + np.floor((d.lon - 122) * 200).astype(int); v = d.sort_values(["unc", "key"]).drop_duplicates("pix"); return D.loc[v.pix[v.pix.isin(D.index)]].drop_duplicates("cell")


def main():
    D = table(); S, T, V = (pd.read_csv(glob.glob(f"{a}/**/{b}", recursive=True)[0]) for a, b in (("st16", "points.csv"), ("tax16", "records.csv"), ("bio16", "records.csv"))); G = {k: (g, V[(V.cls == 220) & ~V.name.str.startswith("Stewartia", na=False)]) for k, g in S.groupby("species") if k in NAME}; t = T[T.pair == "fern"]; G["fern"] = (t[t.g == 1], t[t.g == 0]); proj = Transformer.from_crs(4326, "+proj=laea +lat_0=36 +lon_0=138 +datum=WGS84 +units=m", always_xy=True); R, A = [], []; bg = D.sample(n=min(len(D), 40000), random_state=160).drop_duplicates("cell"); ky = lambda d: d[d.lat.between(30, 34) & d.lon.between(129, 132.2)]  # noqa: E731
    for tax in ("fern", "pseudocamellia", "monadelpha"):
        pos, neg = (spots(x, D) for x in G[tax])
        for area, w in (("雪の少ない日本", lambda d: d), ("九州", ky)):
            for setting in ("main", "target"):
                p = w(pos); n = w(neg if setting == "target" else (bg if area != "九州" else ky(D).sample(n=min(len(ky(D)), 40000), random_state=160).drop_duplicates("cell"))); n = n[~n.cell.isin(pos.cell)].iloc[:12000]; data = pd.concat([p, n], ignore_index=True); y = np.arange(len(data)) < len(p); x1, x2 = proj.transform(data.lon.values, data.lat.values); side = 50000 if area != "九州" else 25000; u, v = np.floor(x1 / side).astype(int), np.floor(x2 / side).astype(int); blocks, folds = u * 10000 + v, (u + 2 * v) % 5; cnt = np.bincount(folds[y], minlength=5)
                if len(p) < 20 or cnt.min() < 2 or np.bincount(folds[~y], minlength=5).min() < 2: print("OUT", tax, area, setting, "too few", len(p), cnt.tolist()); continue
                P, F = {}, {}
                for m, extra in M.items():
                    X = data[C + extra].to_numpy(float); pr = np.empty(len(y)); a = []
                    for f in range(5): tr = folds != f; sc = StandardScaler().fit(X[tr]); z = sc.transform(X); z = np.c_[z, z * z]; pr[~tr] = LogisticRegression(C=.05, class_weight="balanced", max_iter=600).fit(z[tr], y[tr]).predict_proba(z[~tr])[:, 1]; a.append(roc_auc_score(y[~tr], pr[~tr]))
                    P[m], F[m] = pr, np.array(a); A.append(dict(taxon=tax, area=area, setting=setting, model=m, n=len(p), background=len(n), auc=np.mean(a)))
                rng = np.random.default_rng(16028); Z = {m: [] for m in M}
                for f in range(5):
                    ids = np.flatnonzero(folds == f); _, b = np.unique(blocks[ids], return_inverse=True); nb = b.max() + 1; W = rng.multinomial(nb, np.ones(nb) / nb, size=6000); ok = (W[:, np.unique(b[y[ids]])].sum(1) > 0) & (W[:, np.unique(b[~y[ids]])].sum(1) > 0); W = W[ok][:2000]
                    for m in M:
                        p0 = P[m][ids]; mat = np.zeros((nb, nb)); p2 = p0[~y[ids]]
                        for t_ in np.unique(b[y[ids]]): p1 = np.sort(p0[y[ids] & (b == t_)]); mat[t_] = np.bincount(b[~y[ids]], weights=len(p1) - .5 * (np.searchsorted(p1, p2) + np.searchsorted(p1, p2, side="right")), minlength=nb)
                        den = (W @ np.bincount(b[y[ids]], minlength=nb)) * (W @ np.bincount(b[~y[ids]], minlength=nb)); Z[m].append(((W @ mat) * W).sum(1) / den)
                k = min(len(x) for x in Z["C"])
                for a_, b_ in PAIRS: d = np.mean([x[:k] - z_[:k] for x, z_ in zip(Z[a_], Z[b_])], 0); lo, hi = np.quantile(d, [.025, .975]); R.append(dict(taxon=tax, area=area, setting=setting, a=a_, b=b_, n=len(p), d=F[a_].mean() - F[b_].mean(), lo=lo, hi=hi, wins=int((F[a_] > F[b_]).sum())))
                print("OUT", tax, area, setting, "presence cells", len(p), "background", len(n), {m: round(float(x.mean()), 4) for m, x in F.items()}, flush=True)
    A, R = pd.DataFrame(A), pd.DataFrame(R); o = ["# 冬と夜の雲の層は、常緑の着生シダの分布に情報を足すか：結果", "", "手順：docs/WINTERPLANT_PLAN.md（計算前に固定）。", "", "## 留保した区画でのAUC", "", "|群|範囲|背景|出現格子|" + "|".join(M) + "|", "|---|---|---|---:|" + "---:|" * len(M)]
    for (t_, a_, s_), g in A.groupby(["taxon", "area", "setting"], sort=False): x = g.set_index("model").auc; o.append(f"|{NAME[t_]}|{a_}|{'無作為' if s_ == 'main' else '採集地'}|{g.n.iloc[0]:,}|" + "|".join(f"{x[m]:.4f}" for m in M) + "|")
    F_ = lambda r: f"{r.d:+.4f}（{r.lo:+.4f}〜{r.hi:+.4f}）"; o += ["", "## AUCの差（95%区間は区画の抜き取り）", "", "|群|範囲|背景|" + "|".join(f"{a} − {b}" for a, b in PAIRS) + "|", "|---|---|---|" + "---|" * len(PAIRS)]  # noqa: E731
    for (t_, a_, s_), g in R.groupby(["taxon", "area", "setting"], sort=False): g = g.set_index(["a", "b"]); o.append(f"|{NAME[t_]}|{a_}|{'無作為' if s_ == 'main' else '採集地'}|" + "|".join(F_(g.loc[p_]) for p_ in PAIRS) + "|")
    if POST: Path("res").mkdir(exist_ok=True); o[0] = "# 事後の確認：低い雲だけか、全部の雲か"; o[2] = "結果を見た後の確認。Ls・Hs 夏の低い雲と上空の雲、Lw・Hw 冬、As・Aw その和（全部の雲）、Es・Ew EarthEnv。"; Path("res/README_all_cloud.md").write_text("\n".join(o) + "\n"); R.round(5).to_csv("res/differences_all_cloud.csv", index=False); print("\n".join(o)); return
    k = R[(R.taxon == "fern") & (R.area == "雪の少ない日本") & (R.a == "C+Ks+Kw") & (R.b == "C+Ks")].set_index("setting"); go = [bool(k.loc[s_, "lo"] > 0) for s_ in ("main", "target")]; o += ["", "## 判定", "", f"コケシノブ科で、冬の総量を足した時のAUCの差：無作為の背景 {F_(k.loc['main'])}、採集地の背景 {F_(k.loc['target'])} → **{'冬の雲は、常緑の着生シダの分布に情報を足す' if all(go) else '採集の偏りと区別できない（片方だけ）' if any(go) else '情報を足すとは言えない'}**"]; Path("res").mkdir(exist_ok=True); A.round(5).to_csv("res/auc.csv", index=False); R.round(5).to_csv("res/differences.csv", index=False); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


NIGHT = ("kiri_slope_cloud_500m_night", "night_total")
if __name__ == "__main__": main()
