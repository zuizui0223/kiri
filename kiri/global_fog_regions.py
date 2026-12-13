"""Prespecified geography and deterministic station sampling; no biological outcome selection."""
import hashlib
import numpy as np
import pandas as pd

# lon west/east, lat south/north. Coastal regions plus inland contrasts.
REGIONS={
    "pacific_north_america":(-125.,-116.,32.,49.),
    "british_isles":(-11.,3.,49.,60.),
    "western_iberia":(-10.,0.,35.,45.),
    "south_africa":(15.,33.,-36.,-27.),
    "chile":(-74.,-66.,-41.,-17.),
    "new_zealand":(166.,179.,-48.,-34.),
}
YEARS=(2021,2022,2023,2024)
MAX_STATIONS=128

def select_sites(h,region):
    w,e,s,n=REGIONS[region]
    q=h[h.lon.between(w+.25,e-.25)&h.lat.between(s+.25,n-.25)&h.elevation.between(-100,5000)].copy()
    if q.station.duplicated().any():raise ValueError("duplicate station metadata")
    q["stratum"]=[f"{a}:{b}" for a,b in zip(np.floor(q.lon).astype(int),np.floor(q.lat).astype(int))]
    q["rank"]=q.station.map(lambda x:hashlib.sha256(("kiri-v010:"+x).encode()).hexdigest())
    q=q.sort_values("rank")
    q["within_stratum_rank"]=q.groupby("stratum").cumcount()
    # First give each 1-degree stratum one slot, then second and third.
    q=q[q.within_stratum_rank.lt(3)].sort_values(["within_stratum_rank","rank"]).head(MAX_STATIONS)
    return q.drop(columns="rank").reset_index(drop=True)
