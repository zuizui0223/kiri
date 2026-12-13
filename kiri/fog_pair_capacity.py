"""Climate graph feasibility for standardized survey contrasts.

Select fixed pairs without fog or species effects. Graph ceilings are
support diagnostics, not a species-specific pair selection procedure.
"""
import itertools
import numpy as np
import pandas as pd
import networkx as nx
from kiri.fog_climate_contrast import distance,BASE,EXTRA,evaluate
from kiri.fog_paired_biology import oriented_pairs

COLS=["study_region","a","b","distance_km","temp_gap_C","precip_logratio","elevation_gap_m","cost"]

def graph_edges(stations,seasonal=False):
    if stations.station.duplicated().any():raise ValueError("duplicate stations")
    cols=BASE+(EXTRA if seasonal else [])
    a=stations[np.isfinite(stations[cols]).all(axis=1)].sort_values("station")
    edges=[]
    for region,g in a.groupby("study_region",sort=True):
        for x,y in itertools.combinations(g.itertuples(index=False),2):
            km=distance(x.lat,x.lon,y.lat,y.lon)
            t=abs(x.temperature-y.temperature)
            p=abs(np.log((x.precipitation+1)/(y.precipitation+1)))
            z=abs(x.elevation-y.elevation)
            if not 20<=km<=200 or t>2 or p>np.log(1.25) or z>100:continue
            score=t/2+p/np.log(1.25)+z/100+km/200
            if seasonal:
                ss=abs(x.precip_seasonality-y.precip_seasonality)
                dr=abs(np.log((x.precip_driest_quarter+5)/(y.precip_driest_quarter+5)))
                if ss>15 or dr>np.log(1.5):continue
                score+=ss/15+dr/np.log(1.5)
            edges.append((region,x.station,y.station,km,t,p,z,score))
    return pd.DataFrame(edges,columns=COLS)

def restrict(edges,ids):
    return edges[edges.a.isin(ids)&edges.b.isin(ids)].copy()

def matching(edges):
    """Maximize disjoint pair count, then minimize original climate cost.

    Stable sorted input with integer tie terms; no biological/fog score.
    """
    e=edges.sort_values(["a","b"]).reset_index(drop=True)
    if not len(e):return e.copy()
    g=nx.Graph()
    n=len(e)
    for i,x in enumerate(e.itertuples(index=False)):
        cost=int(round(x.cost*10**8))*(n*n+1)+i
        g.add_edge(x.a,x.b,weight=-cost)
    m={tuple(sorted((a,b))) for a,b in nx.max_weight_matching(g,maxcardinality=True)}
    q=e[[tuple((a,b)) in m for a,b in zip(e.a,e.b)]].copy()
    if len(q)!=len(m) or pd.concat([q.a,q.b]).duplicated().any():raise ValueError("matching keys")
    return q

def evaluate_edges(stations,edges):
    """Annotate all potential edges without imposing disjointness.
    For feasibility bounds only; no selecting species effects."""
    q=stations.set_index("station")
    d=edges.copy()
    x=q.loc[d.a,["2021","2022","2023","2024"]].to_numpy(float)
    y=q.loc[d.b,["2021","2022","2023","2024"]].to_numpy(float)
    if not np.isfinite(x-y).all():raise ValueError("missing weather")
    d["early_difference"]=(x[:,:2]-y[:,:2]).mean(axis=1)
    d["late_difference"]=(x[:,2:]-y[:,2:]).mean(axis=1)
    d["stable"]=(abs(d.early_difference)>1e-12)&(abs(d.late_difference)>1e-12)&(np.sign(d.early_difference)==np.sign(d.late_difference))
    return d

def species_support(wide,sites,edges,fixed):
    q=wide[["site","sp"]].merge(sites[["site","station"]],on="site",validate="many_to_one")
    if q.duplicated(["site","sp"]).any():raise ValueError("duplicate site-species")
    a=q.groupby(["sp","station"]).site.nunique().reset_index(name="n_sites")
    out=[]
    for sp,d in a.groupby("sp",sort=True):
        ids=set(d.loc[d.n_sites.ge(2),"station"])
        x=restrict(edges,ids);stable=x[x.stable]
        r=dict(sp=str(sp),stations_with_two_sites=len(ids),eligible_climate_edges=len(x),
            maximum_disjoint_climate_pairs=len(matching(x)),
            stable_fog_edges=len(stable),maximum_disjoint_stable_pairs=len(matching(stable)),
            fixed_supported_pairs=len(restrict(fixed,ids)))
        if r["fixed_supported_pairs"]>r["maximum_disjoint_stable_pairs"]:raise ValueError("ceiling")
        out.append(r)
    return pd.DataFrame(out,columns=["sp","stations_with_two_sites","eligible_climate_edges",
        "maximum_disjoint_climate_pairs","stable_fog_edges","maximum_disjoint_stable_pairs","fixed_supported_pairs"])
