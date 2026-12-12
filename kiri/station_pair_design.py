"""Outcome-blind co-cell station pair selection.
Station metadata positions only; actual report positions/times verified separately."""
import hashlib
from itertools import combinations
import numpy as np
import pandas as pd
from kiri.global_index import native_ids
def distance_km(lon1,lat1,lon2,lat2):
    p,q=np.deg2rad([lat1,lat2]);dl=np.deg2rad(lon1-lon2)
    a=np.sin((p-q)/2)**2+np.cos(p)*np.cos(q)*np.sin(dl/2)**2
    return float(2*6371*np.arcsin(np.sqrt(np.clip(a,0,1))))
def hash_key(x):return hashlib.sha256(("kiri-v029:"+str(x)).encode()).hexdigest()
def choose_pairs(h,max_cells=120):
    h=h.copy()
    if h.id.duplicated().any():raise ValueError("duplicate station metadata")
    h["cell"]=native_ids(h.LON,h.LAT)
    candidates=[]
    for cell,g in h.groupby("cell",sort=True):
        pairs=[]
        for a,b in combinations(g.sort_values("id").itertuples(index=False),2):
            dist=distance_km(a.LON,a.LAT,b.LON,b.LAT)
            elev=abs(a.elevation_m-b.elevation_m)
            if a.block!=b.block or dist<4 or elev>100:continue
            key=hash_key(a.id+":"+b.id)
            pairs.append(dict(cell=int(cell),station_a=a.id,station_b=b.id,block=a.block,
                distance_km=dist,elevation_difference_m=float(elev),pair_hash=key))
        if pairs:candidates.append(min(pairs,key=lambda r:r["pair_hash"]))
    candidates.sort(key=lambda r:hash_key(r["cell"]))
    return candidates[:max_cells],len(candidates)
