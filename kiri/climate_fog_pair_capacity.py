"""Climate-caliper matching without reference fog outcomes.

Distances use label-free weather summaries. Maximum-cardinality matching
prevents reuse of a station in a single design. The matched samples are
diagnostic candidate contrasts, not proof of causal isolation.
"""
import numpy as np
import pandas as pd

GROUPS={
    "temperature":["t_mean","t_sd","t_q05","t_q95"],
    "dewpoint_depression":["d_mean","d_sd","d_q05","d_q95"],
    "wind":["wind_mean","wind_sd","wind_q90"],
    "near_saturation":["d_le1","d_le2","d_le5","humid_calm","night_d_le2","day_d_le2"]
}
CALIPERS={
    "strict":dict(climate=.35,km=500.,height=100.,same_zone=True),
    "primary":dict(climate=.5,km=1000.,height=250.,same_zone=True),
    "expanded":dict(climate=.75,km=1500.,height=500.,same_zone=False)
}

def fit_scales(plan):
    fs=[x for g in GROUPS.values() for x in g]
    a=plan[fs].to_numpy(float)
    if not np.isfinite(a).all() or len(a)<2:raise ValueError("invalid label-free climate")
    s=a.std(axis=0,ddof=0)
    return dict(zip(fs,np.where(s>1e-12,s,1.)))

def pair_geometry(q,scales):
    if q.STATION.duplicated().any() or q.block.duplicated().any() or q.zone.isna().any():
        raise ValueError("invalid station/block identity")
    i,j=np.triu_indices(len(q),1)
    d=[]
    for g in GROUPS.values():
        a=q[g].to_numpy(float)/np.array([scales[f] for f in g])
        if not np.isfinite(a).all():raise ValueError("nonfinite climate")
        d.append(np.mean((a[i]-a[j])**2,axis=1))
    lat=np.deg2rad(q.LATITUDE.to_numpy(float))
    lon=np.deg2rad(q.LONGITUDE.to_numpy(float))
    h=q.ELEVATION.to_numpy(float)
    if not np.isfinite(np.c_[lat,lon,h]).all() or not q.LATITUDE.between(-90,90).all() or not q.LONGITUDE.between(-180,180).all():
        raise ValueError("invalid geography")
    a=np.sin((lat[i]-lat[j])/2)**2+np.cos(lat[i])*np.cos(lat[j])*np.sin((lon[i]-lon[j])/2)**2
    r=dict(i=i,j=j,climate=np.sqrt(np.mean(d,axis=0)),km=6371.0088*2*np.arcsin(np.sqrt(np.clip(a,0,1))),
           height=abs(h[i]-h[j]),same_zone=q.zone.to_numpy()[i]==q.zone.to_numpy()[j])
    for k,x in zip(GROUPS,d):r[k]=np.sqrt(x)
    return r

def mask_caliper(g,spec):
    m=(g["climate"]<=spec["climate"])&(g["km"]<=spec["km"])&(g["height"]<=spec["height"])
    if spec["same_zone"]:m&=g["same_zone"]
    return m

def matching(n,g,mask):
    import networkx as nx
    m=np.asarray(mask,bool)
    if m.shape!=g["i"].shape:raise ValueError("mask shape")
    graph=nx.Graph()
    graph.add_nodes_from(range(n))
    ids=np.flatnonzero(m)
    # Integerized cost; prefer climate proximity, then geographic proximity.
    # Input is sorted by station ID; tie resolution is deterministic.
    costs=np.rint(g["climate"]*1e6+g["km"]*10+g["height"]).astype(np.int64)
    lookup={}
    for k in ids:
        a,b=int(g["i"][k]),int(g["j"][k])
        graph.add_edge(a,b,weight=-int(costs[k]));lookup[(a,b)]=k
    pairs=nx.max_weight_matching(graph,maxcardinality=True,weight="weight")
    out=np.array(sorted(lookup[tuple(sorted(x))] for x in pairs),dtype=int)
    endpoints=np.r_[g["i"][out],g["j"][out]]
    if len(np.unique(endpoints))!=2*len(out) or not m[out].all():raise RuntimeError("matching identity")
    return out

def capacity(n,g,m):
    ids=np.flatnonzero(m);z=matching(n,g,m)
    return dict(stations=n,candidate_edges=len(ids),candidate_stations=len(np.unique(np.r_[g["i"][ids],g["j"][ids]])),disjoint_pairs=len(z)),z
