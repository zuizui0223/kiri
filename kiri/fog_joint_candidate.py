"""Two preselected taxa on a common index-availability cohort.

Pair selection uses site/taxon keys and weather only, not index magnitudes.
This conditions on survey/index availability and is not independent confirmation.
"""
import numpy as np
import pandas as pd
from kiri.fog_pair_capacity import restrict,matching,evaluate_edges
from kiri.fog_paired_biology import oriented_pairs
from kiri.fog_climate_contrast import evaluate
from kiri.fog_monitoring import compare,YEARS

FOCUS={"8":"Aphantopus hyperantus","75":"Maniola jurtina"}
MIN_PAIRS=6

def common_sites(wide,sites):
    keys=wide[["site","sp"]].copy()
    if keys.duplicated().any() or sites.site.duplicated().any():
        raise ValueError("duplicate survey keys")
    k=keys[keys.sp.isin(FOCUS)].groupby("site").sp.nunique()
    q=sites[sites.site.isin(k[k.eq(len(FOCUS))].index)].copy()
    n=q.groupby("station").site.nunique()
    return q[q.station.isin(n[n.ge(2)].index)].copy()

def plan(stations,edges,sites,mode):
    """Stable-weather primary: condition on 2021–24 recurrence.
    Early-only sensitivity: no late fog in pairing; evaluate orientation later.
    """
    e=evaluate_edges(stations,restrict(edges,set(sites.station)))
    if mode=="stable_weather":
        pool=e[e.stable].copy()
    elif mode=="early_only":
        pool=e[e.early_difference.abs().gt(1e-12)].copy()
    else:raise ValueError("unknown design")
    m=matching(pool)
    d=evaluate(stations,m)
    if d.empty:
        d=d.assign(early_nonzero=pd.Series(dtype=bool),early_strong=pd.Series(dtype=bool),
            same_direction=pd.Series(dtype=bool),late_oriented_difference=pd.Series(dtype=float))
    p=oriented_pairs(d)
    if mode=="stable_weather" and len(p)!=len(m):raise ValueError("stable edge replay")
    return d,p,dict(common_stations=int(sites.station.nunique()),common_routes=len(sites),
        climate_edges=len(e),stable_edges=int(e.stable.sum()),selected_pairs=len(d),stable_selected_pairs=len(p))

def deletion(wide,sites,p,normalize):
    z=wide[wide.sp.isin(FOCUS)].merge(sites[["site","station","length"]],on="site",validate="many_to_one")
    if z.duplicated(["site","sp"]).any():raise ValueError("duplicate common index keys")
    if normalize:
        if not (np.isfinite(z.length)&z.length.gt(0)).all():raise ValueError("route length")
        for y in YEARS:z[y]=1000*z[y]/z.length
    for y in YEARS:z[y]=np.log1p(z[y])
    z["early"]=z[[2021,2022]].mean(axis=1);z["late"]=z[[2023,2024]].mean(axis=1)
    a=z.groupby(["sp","station"]).agg(early=("early","mean"),late=("late","mean"),n=("site","nunique"))
    rows=[]
    for sp in FOCUS:
        g=a.loc[sp]
        if not set(p.high).union(p.low)<=set(g.index) or (g.loc[list(set(p.high)|set(p.low))].n<2).any():
            raise ValueError("common support changed")
        x=g.loc[p.high,"early"].to_numpy()-g.loc[p.low,"early"].to_numpy()
        y=g.loc[p.high,"late"].to_numpy()-g.loc[p.low,"late"].to_numpy()
        u=np.array([(np.delete(x,i).mean(),np.delete(y,i).mean()) for i in range(len(p))])
        rows.append(dict(sp=sp,minimum_early_after_deletion=float(u[:,0].min()),
            maximum_early_after_deletion=float(u[:,0].max()),
            minimum_late_after_deletion=float(u[:,1].min()),
            maximum_late_after_deletion=float(u[:,1].max()),
            deletions_positive_both=int((u>0).all(axis=1).sum()),
            deletions_ge_point_one_both=int((u>=.1).all(axis=1).sum()),
            deletion_count=len(p)))
    return pd.DataFrame(rows)

def contrasts(wide,sites,p,normalize=False):
    if len(p)<MIN_PAIRS:
        return pd.DataFrame([dict(sp=k,status="blocked",reason="insufficient_common_pairs",pairs=len(p)) for k in FOCUS])
    q=wide[wide.sp.isin(FOCUS)&wide.site.isin(sites.site)].copy()
    d=compare(q,sites,p,normalize)
    if set(d.sp)!=set(FOCUS) or not d.pairs.eq(len(p)).all() or not d.status.eq("tested").all():
        raise ValueError("joint roster response mismatch")
    d=d.merge(deletion(q,sites,p,normalize),on="sp",validate="one_to_one")
    # Both candidates were positive in the frozen GBIF relative-share screen.
    d["positive_direction_retained"]=d.replicated_index_contrast&d.direction.eq(1)
    return d
