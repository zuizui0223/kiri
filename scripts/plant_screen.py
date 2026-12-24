"""All-species screen of summer cloud with precisely located public records (docs/PLANT_SCREEN_PLAN.md)."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fog_taxa as ft

VARS = {"v60_jja": "S2夏60 m（kiri）", "v1k_jja": "S2夏の1 km平均（kiri）", "fine": "細かい成分（60 m−1 km）",
        "ee_jja": "MODIS夏（公開1 km）", "mci_annual": "MCI年（kiri）"}
FERN, POLY = 7228684, 2368
RNG = np.random.default_rng(20261224)


def page(taxon, box, off):
    a, b, c, d = box
    res = ft.get("occurrence/search", decimalLatitude=f"{a},{b}", decimalLongitude=f"{c},{d}", limit=300, offset=off, taxonKey=taxon, **ft.BASE)["results"]
    return [dict(key=x["key"], lat=x["decimalLatitude"], lon=x["decimalLongitude"], unc=x.get("coordinateUncertaintyInMeters"), sp=x.get("speciesKey"),
                 name=x.get("species"), family=x.get("familyKey"), cls=x.get("classKey"), dataset=x.get("datasetKey"), basis=x.get("basisOfRecord")) for x in res if ft.keep(x)]


def fetch():
    ft.BASE["coordinateUncertaintyInMeters"] = "0,100"
    ft.CACHE, ft.BUDGET_S, ft.page = Path("screen_cache"), 5.2 * 3600, page
    d, meta = ft.fetch_taxon(7707728)
    d = d[d.sp.notna() & (d.unc <= 100)].copy()
    d["c2"] = d.lat.round(2).astype(str) + "_" + d.lon.round(2).astype(str)
    d = d.drop_duplicates(["sp", "c2"]).drop(columns="c2").reset_index(drop=True)
    d["uid"] = np.arange(len(d))
    meta.update(species_cells=len(d), species=int(d.sp.nunique()), datasets=d.dataset.value_counts().head(5).to_dict())
    print(meta, flush=True)
    Path("fog_rec").mkdir(exist_ok=True)
    d.to_csv("fog_rec/records.csv", index=False)
    json.dump(meta, open("fog_rec/fetch_meta.json", "w"))


def residual(d, v):
    t = d.dropna(subset=[v])
    zk = t.z60 / 1000
    M = np.column_stack([zk, zk ** 2] + [(t[c] - t[c].mean()) / t[c].std() for c in ft.CLIM] + [t[v]])
    M = pd.DataFrame(M)
    M = (M - M.groupby(t.block.to_numpy()).transform("mean")).to_numpy()
    return pd.Series(M[:, -1] - M[:, :-1] @ np.linalg.lstsq(M[:, :-1], M[:, -1], rcond=None)[0], index=t.index)


def repro(r, sp, blk, n, shuffle=False):
    ok = np.isfinite(r)
    r, sp, blk = r[ok], sp[ok], blk[ok]
    ub, bi = np.unique(blk, return_inverse=True)
    order, out, ns = np.argsort(bi, kind="stable"), [], 0
    S = sp.max() + 1
    for _ in range(n):
        s = sp
        if shuffle:                                         # permute species labels inside blocks
            s = sp.copy()
            s[order] = sp[np.lexsort((RNG.random(len(sp)), bi))]
        h = (RNG.random(len(ub)) < .5)[bi]
        c1, c0 = np.bincount(s[h], minlength=S), np.bincount(s[~h], minlength=S)
        k = (c1 >= 8) & (c0 >= 8)
        m1, m0 = np.bincount(s[h], r[h], S)[k] / c1[k], np.bincount(s[~h], r[~h], S)[k] / c0[k]
        out.append(np.corrcoef(m1, m0)[0, 1]); ns = int(k.sum())
    return np.array(out), ns


def boot_mean(r, blk, n=2000):
    ub, bi = np.unique(blk, return_inverse=True)
    if len(ub) < 5: return np.nan, np.nan, np.nan
    S, C = np.bincount(bi, r), np.bincount(bi)
    i = RNG.integers(0, len(ub), (n, len(ub)))
    b = S[i].sum(1) / C[i].sum(1)
    return (*np.quantile(b, [.025, .975]), max(1 / n, min(1, 2 * min((b <= 0).mean(), (b >= 0).mean()))))


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.flatnonzero(np.isfinite(p)); o = ok[np.argsort(p[ok])]
    if len(o): q[o] = np.minimum(1, np.minimum.accumulate((p[o] * len(o) / np.arange(1, len(o) + 1))[::-1])[::-1])
    return q


def analyse(d, title, md, rep, detail):
    R = {v: residual(d, v).reindex(d.index).to_numpy() for v in VARS}
    sp, names = pd.factorize(d.sp); blk = d.block.to_numpy()
    md += [f"# {title}", "", f"記録（種×区画）{len(d)}、種 {len(names)}、50 km区画 {d.block.nunique()}", "", "## A 再現性（場所を半分に分けたときの種の効果の相関）", "",
           "|変数|相関（2.5〜97.5%）|種名を入れ替えた場合（最小〜最大）|種数|満たす|", "|---|---|---|---:|---|"]
    for v, l in VARS.items():
        a, n = repro(R[v], sp, blk, 200); z, _ = repro(R[v], sp, blk, 20, True)
        lo, hi = np.quantile(a, [.025, .975]); ok = bool(lo > 0 and lo > z.max())
        rep[v] = dict(med=float(np.median(a)), lo=float(lo), hi=float(hi), null_max=float(z.max()), n=n, ok=ok)
        md.append(f"|{l}|{np.median(a):.2f}（{lo:.2f}〜{hi:.2f}）|{z.min():.2f}〜{z.max():.2f}|{n}|{'○' if ok else '×'}|")
    md += ["", "## C 事前に決めた群（残差の差）", "", "|群|n|" + "|".join(VARS.values()) + "|", "|---|---:|" + "---|" * len(VARS)]
    fern = (d.cls == FERN).to_numpy()
    for l, A, B in (("シダ 対 ほかの維管束植物", fern, ~fern), ("ウラボシ科 対 ほかのシダ", (d.family == POLY).to_numpy(), fern & (d.family != POLY).to_numpy()),
                    ("コケシノブ科 対 ほかのシダ（参考）", (d.family == ft.HYMENO).to_numpy(), fern & (d.family != ft.HYMENO).to_numpy())):
        c = []
        for v in VARS:
            m = (A | B) & np.isfinite(R[v]); t = pd.DataFrame(dict(x=R[v][m], g=A[m].astype(int), block=blk[m]))
            c.append(ft.fmt(ft.diff_means(t, "x")) if t.g.sum() >= 10 else "–")
        md.append(f"|{l}|{int(A.sum())}|" + "|".join(c) + "|")
    if detail:
        rows = []
        for i, nm in enumerate(names):
            m = sp == i
            if m.sum() < 20: continue
            w = dict(name=d.name[m].iloc[0], n=int(m.sum()), z=float(d.z60[m].mean()), blocks=int(len(np.unique(blk[m]))))
            for v in VARS:
                k = m & np.isfinite(R[v]); w[v] = float(R[v][k].mean()); w[v + "_lo"], w[v + "_hi"], w[v + "_p"] = boot_mean(R[v][k], blk[k])
            rows.append(w)
        T = pd.DataFrame(rows)
        for v in VARS: T[v + "_q"] = bh(T[v + "_p"])
        T["robust"] = (T.v60_jja_q < .05) & (T.ee_jja_q < .05) & (np.sign(T.v60_jja) == np.sign(T.ee_jja))
        T.sort_values("v60_jja", ascending=False).round(5).to_csv("res/species.csv", index=False)
        md += ["", "## B 種ごと（20区画以上）", "", f"調べた種 {len(T)}。FDR 5%で有意：" + "、".join(f"{l} {int((T[v + '_q'] < .05).sum())}" for v, l in VARS.items()) + f"。頑健（S2とMODIS）{int(T.robust.sum())}", ""]
        for l, t in (("雲の多い側", T[T.robust & (T.v60_jja > 0)].sort_values("v60_jja", ascending=False)), ("雲の少ない側", T[T.robust & (T.v60_jja < 0)].sort_values("v60_jja"))):
            md += [f"### 頑健・{l}（上位20、全{len(t)}種）", "", "|種|区画数|平均標高|S2|MODIS|細かい成分|", "|---|---:|---:|---:|---:|---:|"]
            md += [f"|{x['name']}|{x.n}|{x.z:.0f}|{x.v60_jja:+.3f}|{x.ee_jja:+.3f}|{x.fine:+.3f}|" for _, x in t.head(20).iterrows()] + [""]
    md.append("")


def stats():
    import stewartia_species as ss
    Path("res").mkdir(exist_ok=True)
    d = ft.records()
    s2 = pd.concat([pd.read_csv(f) for f in glob.glob("fog_s2/**/s2_*.csv", recursive=True)]).sort_values("edge_m").drop_duplicates("uid", keep="last").drop(columns=["tile", "edge_m"])
    d = d.merge(s2, on="uid").merge(pd.read_csv("fog_clim/clim.csv"), on="uid")
    d = d.dropna(subset=["v60_jja", "v1k_jja", "ee_jja", "z60"] + ft.CLIM).reset_index(drop=True)
    d = ss.mci(d).reset_index(drop=True)
    d["fine"] = d.v60_jja - d.v1k_jja
    d["block"] = ss.blocks(d)
    rep, md = dict(main={}, all={}), ["手順：docs/PLANT_SCREEN_PLAN.md。座標の誤差100 m以内と明記されたGBIF記録だけを使う。", "", "取得：" + open("fog_rec/fetch_meta.json").read(), ""]
    analyse(d[d.z60 >= 300].reset_index(drop=True), "主解析：標高300 m以上", md, rep["main"], True)
    analyse(d, "参考：全標高", md, rep["all"], False)
    Path("res/README.md").write_text("\n".join(md) + "\n"); json.dump(rep, open("res/screen.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    {"fetch": fetch, "stats": stats}[sys.argv[1]]()
