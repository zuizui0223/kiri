"""Post hoc diagnostics of the plant screen (docs/PLANT_SCREEN_PLAN.md, D1-D3). Aggregates only."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fog_taxa as ft, plant_screen as P, stewartia_species as ss
d = ft.records()
s2 = pd.concat([pd.read_csv(f) for f in glob.glob("fog_s2/**/s2_*.csv", recursive=True)]).sort_values("edge_m").drop_duplicates("uid", keep="last").drop(columns=["tile", "edge_m"])
d = d.merge(s2, on="uid").merge(pd.read_csv("fog_clim/clim.csv"), on="uid").dropna(subset=["v60_jja", "v60_djf", "v1k_jja", "ee_jja", "z60"] + ft.CLIM).reset_index(drop=True)
d["fine"] = d.v60_jja - d.v1k_jja; d["block"] = ss.blocks(d)
V = ["v60_jja", "v1k_jja", "fine", "ee_jja", "v60_djf"]
def rep(t, n): 
    t = t.reset_index(drop=True); sp = pd.factorize(t.sp)[0]; o = {}
    for v in V:
        a, k = P.repro(P.residual(t, v).reindex(t.index).to_numpy(), sp, t.block.to_numpy(), n); o[v] = (np.nanmedian(a), k)
    return o
print("OUT n300+", (d.z60 >= 300).sum(), {k: (round(a, 2), n) for k, (a, n) in rep(d[d.z60 >= 300], 200).items()})
low = d[d.z60 < 300]; n = int((d.z60 >= 300).sum())
print("OUT low full", len(low), {k: (round(a, 2), n_) for k, (a, n_) in rep(low, 100).items()})
D = pd.DataFrame([{k: a for k, (a, _) in rep(low.sample(n, random_state=i), 20).items()} for i in range(20)])
for v in V: print("OUT low subsampled", v, "median %.2f range %.2f..%.2f" % (D[v].median(), D[v].min(), D[v].max()))
for lab, t in (("all", d), ("300+", d[d.z60 >= 300])):
    R = pd.DataFrame({v: P.residual(t, v) for v in V}).assign(sp=t.sp, name=t["name"], z=t.z60, b=t.block)
    g = R.groupby("sp"); T = g[V + ["z"]].mean().assign(n=g.size(), name=g["name"].first()); T = T[T.n >= 20]
    print("OUT species corr", lab, len(T), T[V].corr("spearman").round(2).to_dict())
    print("OUT record sd", lab, R[V].std().round(4).to_dict())
    if lab == "all":
        T = T[T.n >= 50].sort_values("fine")
        for l, x in (("LOW", T.head(15)), ("HIGH", T.tail(15)[::-1])):
            for _, r in x.iterrows(): print("OUT", l, r["name"], int(r.n), "z%.0f fine%+.4f s2%+.3f djf%+.3f modis%+.3f" % (r.z, r.fine, r.v60_jja, r.v60_djf, r.ee_jja))
h = d[d.family == ft.HYMENO]; print("OUT hymeno all", len(h), "blocks", h.block.nunique(), "largest block share %.2f" % h.block.value_counts(normalize=True).max(), "below300", int((h.z60 < 300).sum()))
