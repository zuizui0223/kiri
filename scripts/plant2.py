"""Species screen with the elevation-free slope cloud layers (docs/PLANT_SCREEN2_PLAN.md). fetch | layers | stats"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fog_taxa as ft, slope_japan as sj
TAXA = {7707728: "vascular", 35: "moss", 9: "liverwort", 8305: "parmelia"}


def page(taxon, box, off):
    a, b, c, d = box; res = ft.get("occurrence/search", decimalLatitude=f"{a},{b}", decimalLongitude=f"{c},{d}", limit=300, offset=off, taxonKey=taxon, **ft.BASE)["results"]
    return [dict(key=x["key"], lat=x["decimalLatitude"], lon=x["decimalLongitude"], unc=x.get("coordinateUncertaintyInMeters"), sp=x.get("speciesKey"), name=x.get("species"), family=x.get("familyKey"), genus=x.get("genusKey"), cls=x.get("classKey"), dataset=x.get("datasetKey")) for x in res if ft.keep(x)]


def fetch():
    ft.BASE["coordinateUncertaintyInMeters"] = "0,1000"; ft.CACHE, ft.BUDGET_S, ft.page = Path("p2_cache"), 5.3 * 3600, page; D, M = [], {}
    for k, g in TAXA.items(): print("COUNT", g, {u: ft.get("occurrence/search", taxonKey=k, limit=0, **{**ft.BASE, "coordinateUncertaintyInMeters": f"0,{u}"})["count"] for u in (100, 250, 500, 1000)}, flush=True)
    for k, g in list(TAXA.items())[::-1]: d, m = ft.fetch_taxon(k); d["grp"] = g; D.append(d); M[g] = m; print(g, len(d), flush=True)
    d = pd.concat(D, ignore_index=True); d = d[d.sp.notna() & (d.unc <= 1000)].copy(); d["c2"] = d.lat.round(2).astype(str) + "_" + d.lon.round(2).astype(str); d = d.sort_values("unc").drop_duplicates(["sp", "c2"]).drop(columns="c2").reset_index(drop=True); d["uid"] = np.arange(len(d))
    m = dict(records=int(sum(len(x) for x in D)), species_cells=len(d), species=int(d.sp.nunique()), by_group=d.grp.value_counts().to_dict(), unc_quantiles=d.unc.quantile([.1, .5, .9]).tolist(), top_datasets=(d.dataset.value_counts(normalize=True).head(5).round(3)).to_dict()); print("META", m, flush=True); Path("fog_rec").mkdir(exist_ok=True); d.to_csv("fog_rec/records.csv", index=False); json.dump(m, open("fog_rec/fetch_meta.json", "w"), default=str)


def layers():
    """All covariates and cloud layers on the 500 m grid (mountain land only); no records involved."""
    import rasterio as rio, fog_freq as ff, stewartia_climate as cl
    from scipy.ndimage import uniform_filter as uf, minimum_filter as mn, maximum_filter as mx, distance_transform_edt as edt
    q = np.load("p/px.npz"); i, j = q["i"].astype(int), q["j"].astype(int); shp = (sj.NR, sj.NC); z = np.zeros(shp, np.float32); z[i, j] = q["z"]; hill = z >= 200; la, lo = sj.latc(i), sj.lonc(j); c = np.cos(np.radians(sj.latc(np.arange(sj.NR))))[:, None]
    def box(a, k=5): m = np.isfinite(a); w = uf(m.astype(float), k); return np.where(m, uf(np.where(m, a, 0).astype(float), k) / np.maximum(w, 1e-9), np.nan)
    O = {}
    with rio.open(glob.glob("rel/**/kiri_slope_cloud_v0_japan_500m.tif", recursive=True)[0]) as f:
        ds = list(f.descriptions)
        for n in ("warm", "warm_0800", "warm_1500"): a = f.read(ds.index(n) + 1); O["d_" + n] = box(sj.local_diff(np.where(a < 65535, a * 1e-4, np.nan).astype(np.float32), z, hill))
    e = np.full(shp, np.nan, np.float32); e[i, j] = ff.earthenv(lo, la)[1]; O["d_modis"] = box(sj.local_diff(e, z, hill)); O["z"] = z
    gy, gx = (lambda s: (np.gradient(s, axis=0) / 556.6, np.gradient(s, axis=1) / (556.6 * c)))(uf(z, 3)); O["north1"], O["east1"] = gy, -gx; gy, gx = (lambda s: (np.gradient(s, axis=0) / 556.6, np.gradient(s, axis=1) / (556.6 * c)))(uf(z, 9)); O["north5"], O["east5"] = gy, -gx
    O["tpi2"], O["tpi5"], O["tpi10"] = z - uf(z, 5), z - uf(z, 9), z - uf(z, 19); O["relief"] = mx(z, 9) - mn(z, 9); O["sea"] = np.log1p(edt(z > 0) * .5)
    k = z[i, j] >= 200; r = {n: a[i[k], j[k]].astype(np.float32) for n, a in O.items()}
    for v, se, ms in (("tas", "jja", (6, 7, 8)), ("tas", "djf", (12, 1, 2)), ("pr", "jja", (6, 7, 8)), ("pr", "djf", (12, 1, 2))): r[f"{v}_{se}"] = np.mean([cl.to_units(v, *cl.fetch_sample(f"{v}/CHELSA_{v}_{m:02d}_1981-2010_V.2.1.tif", lo[k], la[k])) for m in ms], 0).astype(np.float32)
    Path("lay").mkdir(exist_ok=True); np.savez_compressed("lay/layers.npz", i=i[k].astype(np.int16), j=j[k].astype(np.int16), **r); d = pd.DataFrame(r); print("OUT", len(d), d.describe().loc[["mean", "std", "min", "max"]].round(3).T.to_string()); print("OUT corr with d_warm\n", d.corr()["d_warm"].round(2).to_string())


Z2 = ["z1", "z2"]; TER = ["north1", "east1", "north5", "east5", "tpi2", "tpi5", "tpi10", "relief", "sea"]; CLI = ["tas_jja", "tas_djf", "pr_jja", "pr_djf"]; MOD = dict(M1=Z2, M2=Z2 + TER, M3=Z2 + TER + CLI); RNG = np.random.default_rng(20261225)


def resid(d, y, X):
    """Residual of y after block means and linear covariates (rows with any missing value are NaN)."""
    a = d[[y] + X].to_numpy(float); ok = np.isfinite(a).all(1); a = a[ok]; a = (a - a.mean(0)) / a.std(0).clip(1e-12) * np.r_[a[:, 0].std(), np.ones(len(X))]; b = np.unique(d.block.to_numpy()[ok], return_inverse=True)[1]; n = np.bincount(b); a -= np.stack([np.bincount(b, c) / n for c in a.T], 1)[b]
    r = np.full(len(d), np.nan); r[ok] = a[:, 0] - a[:, 1:] @ np.linalg.lstsq(a[:, 1:], a[:, 0], rcond=None)[0]; return r


def repro(r, sp, blk, n=200, flip=False, need=10):
    ok = np.isfinite(r); r, sp = r[ok], sp[ok]; ub, b = np.unique(blk[ok], return_inverse=True); S = sp.max() + 1; o = []
    for _ in range(n):
        x = r * RNG.choice([-1., 1.], len(ub))[b] if flip else r; h = (RNG.random(len(ub)) < .5)[b]; c1, c0 = np.bincount(sp[h], minlength=S), np.bincount(sp[~h], minlength=S); k = (c1 >= need) & (c0 >= need); o.append(np.corrcoef(np.bincount(sp[h], x[h], S)[k] / c1[k], np.bincount(sp[~h], x[~h], S)[k] / c0[k])[0, 1])
    return np.array(o), int(k.sum())


def flips(r, sp, blk, n=10000):
    """Species means, sign-flip p-values (blocks as units), and the number of species with p < 0.05 when all signs are flipped jointly."""
    ok = np.isfinite(r); r, s = r[ok], sp[ok]; ub, b = np.unique(blk[ok], return_inverse=True); S = sp.max() + 1; M = np.zeros((len(ub), S)); np.add.at(M, (b, s), r); c = np.bincount(s, minlength=S); nb = np.array((np.bincount(b * S + s, minlength=len(ub) * S).reshape(len(ub), S) > 0).sum(0)); T = abs(M.sum(0)); F = np.abs(RNG.choice(np.array([-1, 1], np.float32), (n, len(ub))) @ M.astype(np.float32)); p = (1 + (F >= T - 1e-9).sum(0)) / (1 + n); return M.sum(0) / np.maximum(c, 1), p, c, nb, F


def group(d, A, B, y, X, n=10000):
    x = d[A | B].reset_index(drop=True); g = A[A | B].to_numpy(); r = resid(x, y, X); ok = np.isfinite(r); r, g = r[ok], g[ok]; ub, b = np.unique(x.block.to_numpy()[ok], return_inverse=True); na, nb_ = g.sum(), (~g).sum(); w = np.where(g, r / max(na, 1), -r / max(nb_, 1)); m = np.bincount(b, w); T = m.sum()
    if na < 20 or nb_ < 20: return None
    F = np.abs(RNG.choice([-1., 1.], (n, len(ub))) @ m); ra, ca, rb, cb = np.bincount(b[g], r[g], len(ub)), np.bincount(b[g], minlength=len(ub)), np.bincount(b[~g], r[~g], len(ub)), np.bincount(b[~g], minlength=len(ub)); i = RNG.integers(0, len(ub), (2000, len(ub))); bs = ra[i].sum(1) / np.maximum(ca[i].sum(1), 1) - rb[i].sum(1) / np.maximum(cb[i].sum(1), 1); return 100 * T, *(100 * np.quantile(bs, [.025, .975])), (1 + (F >= abs(T)).sum()) / (1 + n), int(na), int(nb_)


def load():
    import rasterio as rio, stewartia_species as ss
    d = ft.records(); L = np.load("lay/layers.npz"); ix = np.full((sj.NR, sj.NC), -1); ix[L["i"], L["j"]] = np.arange(len(L["i"])); i, j = np.floor((sj.N - d.lat) / sj.D).astype(int), np.floor((d.lon - sj.W) / sj.D).astype(int); ok = i.between(0, sj.NR - 1) & j.between(0, sj.NC - 1); k = np.where(ok, ix[i.clip(0, sj.NR - 1), j.clip(0, sj.NC - 1)], -1); n0 = len(d); d = d[k >= 0].reset_index(drop=True); k = k[k >= 0]
    for n in L.files:
        if n not in "ij": d[n] = L[n][k]
    d = d[(d.z >= 300) & np.isfinite(d.d_warm)].reset_index(drop=True); d["z1"], d["z2"] = d.z / 1000, (d.z / 1000) ** 2; d["block"] = ss.blocks(d); d["fine"] = np.nan; m = (d.unc <= 100).to_numpy()
    with rio.open(glob.glob("fj/**/kiri_slope_cloud_v1_equal_elevation_difference_100m.tif", recursive=True)[0]) as f: v = np.array([x[0] for x in f.sample(list(zip(d.lon[m], d.lat[m])), indexes=1)], float); d.loc[m, "fine"] = np.where(v > -32768, v * 1e-4, np.nan)
    return d, n0, m


def stats():
    from plant_screen import bh
    d, n0, m = load()
    sp, _ = pd.factorize(d.sp); blk = d.block.to_numpy(); md = ["# 同じ標高でも雲の多い斜面に偏る植物：結果", "", "手順：docs/PLANT_SCREEN2_PLAN.md。取得：" + open(glob.glob("fog_rec/**/fetch_meta.json", recursive=True)[0]).read(), "", f"取得 {n0:,}（種×区画）→ 標高300 m以上 {len(d):,}、種 {d.sp.nunique():,}、50 km区画 {d.block.nunique()}。誤差100 m以内 {int(m.sum()):,}。群：{d.grp.value_counts().to_dict()}", "", "## A 再現性（種の効果が、別の場所でも同じ向きに出るか）", "", "|雲の層|補正|相関（2.5〜97.5%）|偶然の97.5%点|種数|満たす|", "|---|---|---|---:|---:|---|"]; res = {}
    for y, l, ms, need in (("d_warm", "**昼（5〜10月）**", ("M1", "M2", "M3"), 10), ("d_warm_0800", "8時", ("M1", "M3"), 10), ("d_warm_1500", "15時", ("M1", "M3"), 10), ("d_modis", "公開のMODIS", ("M1", "M3"), 10), ("fine", "100 m版（誤差100 m以内）", ("M1", "M3"), 8)):
        for mo in ms:
            r = resid(d, y, MOD[mo]); a, ns = repro(r, sp, blk, need=need); f, _ = repro(r, sp, blk, flip=True, need=need); lo, hi, c = *np.quantile(a, [.025, .975]), np.quantile(f, .975); good = bool(np.median(a) > c and lo > 0); res[y, mo] = good; md.append(f"|{l}|{mo}|{np.median(a):.2f}（{lo:.2f}〜{hi:.2f}）|{c:.2f}|{ns}|{'○' if good else '×'}|")
    T = d.groupby("sp").agg(name=("name", "first"), grp=("grp", "first"), z=("z", "mean")); T["id"] = pd.Series(sp).groupby(d.sp.to_numpy()).first(); md += ["", "## B 種ごと（30区画以上、50 km区画8つ以上）", ""]
    for y, mo, t in (("d_warm", "M1", "M1"), ("d_warm", "M2", "M2"), ("d_warm", "M3", "M3"), ("d_modis", "M1", "modis")):
        e, p, c, nb, F = flips(resid(d, y, MOD[mo]), sp, blk); T["e_" + t], T["p_" + t] = 100 * e[T.id], p[T.id]
        if t == "M1": T["n"], T["blocks"] = c[T.id], nb[T.id]; use = (T.n >= 30) & (T.blocks >= 8)
        T.loc[use, "q_" + t] = bh(T["p_" + t][use].to_numpy()); u = T.id[use].to_numpy(); G = F[:2000][:, u]; th = np.quantile(F[:, u], .95, 0); null = (G > th).sum(1); md.append(f"- {t}：調べた種 {int(use.sum())}、p<0.05 が {int((T['p_' + t][use] < .05).sum())}種（偶然なら中央値 {np.median(null):.0f}、97.5%点 {np.quantile(null, .975):.0f}）、FDR 5%で {int((T['q_' + t] < .05).sum())}種")
    T["robust"] = use & (T.q_M1 < .05) & (T.p_M3 < .05) & (np.sign(T.e_M1) == np.sign(T.e_M3)); md += ["", f"頑健（M1でFDR 5%、M3でも同じ向きでp<0.05）：{int(T.robust.sum())}種", ""]
    for l, t in (("雲の多い側", T[T.robust & (T.e_M1 > 0)].sort_values("e_M1", ascending=False)), ("雲の少ない側", T[T.robust & (T.e_M1 < 0)].sort_values("e_M1"))): md += [f"### {l}（上位25、全{len(t)}種）", "", "|種|区画|平均標高|M1（pp）|M2|M3|", "|---|---:|---:|---:|---:|---:|"] + [f"|{x['name']}|{int(x.n)}|{x.z:.0f}|{x.e_M1:+.2f}|{x.e_M2:+.2f}|{x.e_M3:+.2f}|" for _, x in t.head(25).iterrows()] + [""]
    vas, fern, li = d.grp == "vascular", (d.grp == "vascular") & (d.cls == ft.POLYPOD), d.grp == "parmelia"; nm = d.name.fillna(""); GR = [("コケシノブ科 − ほかのシダ", fern & (d.family == ft.HYMENO), fern & (d.family != ft.HYMENO)), ("ウラボシ科 − ほかのシダ", fern & (d.family == 2368), fern & (d.family != 2368)), ("シダ − ほかの維管束植物", fern, vas & ~fern), ("サルオガセ属 − ほかのウメノキゴケ科", li & (d.genus == ft.USNEA), li & (d.genus != ft.USNEA)), ("蘚苔類 − 維管束植物", d.grp.isin(["moss", "liverwort"]), vas), ("ブナ − ほかの維管束植物", nm.eq("Fagus crenata"), vas & ~nm.eq("Fagus crenata")), ("ヒメシャラ − ナツツバキ", d.sp == 5528333, d.sp == 5528315)]
    md += ["## C 事前に決めた群（雲の差、pp）", "", "|比較|件数|M1|p|Holm|M3|p|", "|---|---:|---|---:|---:|---|---:|"]; R = [(l, group(d, a, b, "d_warm", MOD["M1"]), group(d, a, b, "d_warm", MOD["M3"]), int(a.sum()), int(b.sum())) for l, a, b in GR]; pv = np.array([r[1][3] if r[1] else np.nan for r in R]); o = np.argsort(np.where(np.isnan(pv), 9, pv)); mt = np.isfinite(pv).sum(); ho = np.full(len(pv), np.nan); run = 0
    for a, q in enumerate(o[:mt]): run = max(run, min(1, pv[q] * (mt - a))); ho[q] = run
    ff_ = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"  # noqa: E731
    md += [f"|{l}|{na:,}／{nb:,}|" + (f"{ff_(a)}|{a[3]:.3f}|{h:.3f}|{ff_(b)}|{b[3]:.3f}|" if a and b else "件数不足|||||") for (l, a, b, na, nb), h in zip(R, ho)]
    g1, g3 = res["d_warm", "M1"], res["d_warm", "M3"]; md += ["", "## 判定", "", "M1で" + ("満たす" if g1 else "満たさない") + "、M3で" + ("満たす" if g3 else "満たさない") + " → " + ("雲の多い斜面に偏る種・避ける種があり、地形と気候では説明しきれない" if g1 and g3 else "雲と、地形・気候の違いは分けられない" if g1 else "この公開記録では植物の応答は見えない")]
    Path("res").mkdir(exist_ok=True); T[use].drop(columns="id").round(4).sort_values("e_M1", ascending=False).to_csv("res/species.csv", index=False); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def hymeno():
    d, _, _ = load(); d = d[(d.grp == "vascular") & (d.cls == ft.POLYPOD)].reset_index(drop=True); d["site"] = d.lat.round(2).astype(str) + "_" + d.lon.round(2).astype(str); H = d.family == ft.HYMENO; fm = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）|{x[3]:.4f}" if x else "件数不足|"  # noqa: E731
    top = d.dataset.value_counts(); print("OUT datasets fern/hymeno", {k[:8]: (int(v), int((H & (d.dataset == k)).sum())) for k, v in top.head(6).items()}); big = [k for k in top.index if top[k] >= 100]; ds = []
    for q, k in enumerate(big[:-1]): d[f"ds{q}"] = (d.dataset == k).astype(float); ds.append(f"ds{q}")
    md = ["# コケシノブ科の確認", "", "手順：docs/PLANT_SCREEN2_PLAN.md（後半）", "", f"コケシノブ科 {int(H.sum())}件、{d.name[H].nunique()}種、{d.site[H].nunique()}地点、50 km区画 {d.block[H].nunique()}。平均標高 {d.z[H].mean():.0f} m（ほかのシダ {d.z[~H].mean():.0f} m）", "", "|確認|件数|M1（pp）|p|M3（pp）|p|", "|---|---:|---|---:|---|---:|"]; R = {}
    def add(l, x, y="d_warm", ex=()): h = x.family == ft.HYMENO; r = [group(x, h, ~h, y, MOD[m] + list(ex)) for m in ("M1", "M3")]; R[l] = r; md.append(f"|{l}|{int(h.sum())}／{int((~h).sum())}|" + "|".join(fm(v) for v in r) + "|")
    add("元の結果", d); add("1 地点ごとに1件", d.assign(k=np.where(H, "H", d.family.astype(str))).drop_duplicates(["k", "site"]).reset_index(drop=True)); add("2 出どころを揃える", d, ex=ds); b = d.copy(); import stewartia_species as ss; b["block"] = ss.blocks(d, 100); add("4 区画100 km", b); add("5 誤差100 m以内", d[d.unc <= 100].reset_index(drop=True)); add("5 誤差100 m超", d[d.unc > 100].reset_index(drop=True))
    for y, l in (("d_warm_0800", "8時"), ("d_warm_1500", "15時"), ("d_modis", "公開のMODIS"), ("fine", "100 m版（誤差100 m以内）")): add("6 " + l, d, y)
    lo = []
    for k in d.block[H].unique(): x = d[d.block != k].reset_index(drop=True); h = x.family == ft.HYMENO; lo.append([group(x, h, ~h, "d_warm", MOD[m], 200)[0] for m in ("M1", "M3")])
    lo = np.array(lo); md += ["", f"3 区画を1つ抜いたとき：M1 {lo[:, 0].min():+.2f}〜{lo[:, 0].max():+.2f}、M3 {lo[:, 1].min():+.2f}〜{lo[:, 1].max():+.2f}（{len(lo)}通り）", "", "## 特異性（ほかのシダの科、50件以上）", "", "|科|件数|M1（pp）|p|M3（pp）|p|", "|---|---:|---|---:|---|---:|"]; F = []
    for k, n in d.family.value_counts().items():
        if n >= 50: h = d.family == k; r = [group(d, h, ~h, "d_warm", MOD[m]) for m in ("M1", "M3")]; F.append((ft.get(f"species/{int(k)}").get("canonicalName"), int(n), r))
    F.sort(key=lambda x: -x[2][0][0]); md += [f"|{a}|{n}|{fm(r[0])}|{fm(r[1])}|" for a, n, r in F]; g = lambda l, m: R[l][m]  # noqa: E731
    ok = all(g(l, 0)[1] > 0 for l in ("1 地点ごとに1件", "2 出どころを揃える", "4 区画100 km")) and lo[:, 0].min() > 0 and all(g(l, 1)[3] < .05 for l in ("1 地点ごとに1件", "2 出どころを揃える", "4 区画100 km")); md += ["", f"判定：{'頑健' if ok else '暫定'}。コケシノブ科の順位（M1）{[x[0] for x in F].index('Hymenophyllaceae') + 1}／{len(F)}科"]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": dict(fetch=fetch, layers=layers, stats=stats, hymeno=hymeno)[sys.argv[1]]()
