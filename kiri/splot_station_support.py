"""Geometry-only matching of surveyed plots to historical station windows."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R=6371000.
def xyz(lat,lon):
    y=np.deg2rad(np.asarray(lat,float));x=np.deg2rad(np.asarray(lon,float))
    return np.column_stack([np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)])

def match_plots(plots,history,radius=10000):
    """Nearest active station, ambiguity and altitude gates applied afterwards.
    Pre-survey years Y-3,Y-2,Y-1. No fog rates or species used in matching."""
    if history.station.duplicated().any() or plots.plot_id.duplicated().any():raise ValueError("duplicate identifiers")
    if radius<=0:raise ValueError("radius")
    v=xyz(history.lat,history.lon);tree=cKDTree(v)
    u=xyz(plots.lat,plots.lon)
    near=tree.query_ball_point(u,2*np.sin((radius+1000)/(2*R)))
    rows=[]
    for i,p in enumerate(plots.itertuples(index=False)):
        ids=np.asarray(near[i],int);r=dict(plot_id=p.plot_id,status="blocked",reason="no_active_station")
        if len(ids):
            q=history.iloc[ids].copy()
            q=q[(q.begin<=(p.year-3)*10000+101)&(q.end>=(p.year-1)*10000+1231)]
            if len(q):
                dist=2*R*np.arcsin(np.minimum(1,np.linalg.norm(xyz(q.lat,q.lon)-u[i],axis=1)/2))
                q=q.assign(distance=dist).sort_values(["distance","station"])
                s=q.iloc[0]
                r.update(station=str(s.station),distance=float(s.distance),
                         station_lat=float(s.lat),station_lon=float(s.lon),station_elevation=float(s.elevation))
                if s.distance+p.uncertainty>radius:r["reason"]="distance_uncertainty"
                elif len(q)>1 and q.iloc[1].distance-s.distance<=2*p.uncertainty:r["reason"]="ambiguous_nearest"
                elif not np.isfinite(p.elevation):r["reason"]="missing_plot_elevation"
                elif abs(p.elevation-s.elevation)>100:r["reason"]="elevation_mismatch"
                else:r.update(status="matched",reason="")
        rows.append(r)
    return pd.DataFrame(rows)

def split(s):
    q=s.copy()
    rx=np.floor(q.station_lon/2).astype(int);ry=np.floor(q.station_lat/2).astype(int)
    q["region"]=[f"{a}:{b}" for a,b in zip(rx,ry)]
    q["block"]=[f"{a}:{b}" for a,b in zip(np.floor(q.station_lon).astype(int),np.floor(q.station_lat).astype(int))]
    q["split"]=np.where((rx+ry)%2==0,"discovery","validation")
    q["buffer_ok"]=(q.station_lon-2*rx>=.25)&(q.station_lon-2*rx<1.75)&(q.station_lat-2*ry>=.25)&(q.station_lat-2*ry<1.75)
    return q
