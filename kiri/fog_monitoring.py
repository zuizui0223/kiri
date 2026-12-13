"""Survey-to-station geometry and observed index contrasts.
No missing indices or unvisited survey plots are assigned ecological absences.
"""
import re
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from kiri.splot_station_support import xyz,R
from kiri.fog_paired_biology import oriented_pairs

YEARS=[2021,2022,2023,2024]

def bng_precision(x):
    """Conservative full cell diagonal, not a claim of positional accuracy.
    Only conventional two-letter OSGB grid references with paired digits."""
    v=re.sub(r"\s+","",str(x)).upper()
    m=re.fullmatch(r"[A-HJ-Z]{2}(\d{2}|\d{4}|\d{6}|\d{8}|\d{10})",v)
    if not m:return np.nan
    return float(np.sqrt(2)*10**(5-len(m.group(1))//2))

def station_join(sites,stations,radius):
    """Rank all selected stations first, including unsupported ones.
    Uncertainty circle must fit and second station must be unambiguous."""
    if sites.site.duplicated().any() or stations.station.duplicated().any():
        raise ValueError("duplicate spatial keys")
    if len(stations)<2:raise ValueError("station roster")
    tree=cKDTree(xyz(stations.lat,stations.lon))
    dist,ix=tree.query(xyz(sites.lat,sites.lon),k=2)
    m=2*R*np.arcsin(np.minimum(1,dist/2))
    q=sites.copy()
    q["station"]=stations.station.to_numpy()[ix[:,0]]
    q["distance_m"]=m[:,0]
    q["station_elevation"]=stations.elevation.to_numpy(float)[ix[:,0]]
    q["complete_weather"]=stations.complete_weather.to_numpy(bool)[ix[:,0]]
    q["reason"]=np.select([
        ~np.isfinite(q.uncertainty),
        q.uncertainty.gt(500),
        q.distance_m+q.uncertainty>radius,
        m[:,1]-m[:,0]<=2*q.uncertainty,
        ~np.isfinite(q.elevation),
        abs(q.elevation-q.station_elevation)>100,
        ~q.complete_weather],
        ["unknown_precision","coarse_precision","distance","ambiguous_nearest",
         "missing_elevation","terrain_mismatch","weather_incomplete"],default="")
    return q

def complete_indices(d):
    """Require four actual finite nonnegative annual entries at each site.
    Drop conflicting keys entirely rather than choose a favorable value."""
    q=d.copy()
    q=q[q.year.isin(YEARS)]
    q=q[~q.duplicated(["site","sp","year"],keep=False)].copy()
    q=q[np.isfinite(q.value)&q.value.ge(0)]
    w=q.pivot(index=["site","sp"],columns="year",values="value").reindex(columns=YEARS)
    return w.dropna().reset_index()

def compare(wide,sites,pairs,normalize=False):
    """Same site roster in both periods; average log-index within station.
    Not occupancy; UKBMS mixes targeted and standard surveys."""
    q=wide.merge(sites[["site","station","length"]],on="site",validate="many_to_one")
    if normalize:
        q=q[np.isfinite(q.length)&q.length.gt(0)].copy()
        for y in YEARS:q[y]=1000*q[y]/q.length
    for y in YEARS:q[y]=np.log1p(q[y])
    q["early"]=q[[2021,2022]].mean(axis=1);q["late"]=q[[2023,2024]].mean(axis=1)
    a=q.groupby(["sp","station"]).agg(n_sites=("site","nunique"),early=("early","mean"),late=("late","mean")).reset_index()
    # Require at least two independently located monitored sites per endpoint.
    a=a[a.n_sites.ge(2)]
    results=[]
    for sp,g in a.groupby("sp",sort=True):
        g=g.set_index("station")
        p=pairs[pairs.high.isin(g.index)&pairs.low.isin(g.index)]
        r=dict(sp=str(sp),station_support=len(g),pairs=len(p),status="blocked",reason="insufficient_paired_sites")
        if len(p)<6:
            results.append(r);continue
        x=g.loc[p.high,"early"].to_numpy()-g.loc[p.low,"early"].to_numpy()
        y=g.loc[p.high,"late"].to_numpy()-g.loc[p.low,"late"].to_numpy()
        a0,a1=float(x.mean()),float(y.mean())
        sign=1 if min(a0,a1)>=.1 else -1 if max(a0,a1)<=-.1 else 0
        n0=int((sign*x>0).sum());n1=int((sign*y>0).sum())
        r.update(status="tested",reason="",early_mean=a0,late_mean=a1,
            early_median=float(np.median(x)),late_median=float(np.median(y)),direction=sign,
            early_pairs_in_direction=n0,late_pairs_in_direction=n1,
            replicated_index_contrast=bool(sign and n0>len(p)/2 and n1>len(p)/2 and
                sign*np.median(x)>0 and sign*np.median(y)>0))
        results.append(r)
    return pd.DataFrame(results)
