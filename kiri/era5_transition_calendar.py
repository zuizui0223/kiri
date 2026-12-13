"""Outcome-blind contiguous calendar for coarse-grid fog transition tests."""
import numpy as np
import pandas as pd

YEAR=2021
FIRST=pd.Timestamp("2021-01-01",tz="UTC")
KEYS=["STATION","slot"]
def calendar():
    """Thirty 48h windows; one train/cal/test window per 5-week cycle.

    Use first two complete days of a selected week, rotate training week.
    All roles remain at least five days apart across different windows.
    """
    rows=[]
    for cycle in range(10):
        for role,w in (("train",cycle%3),("cal",3),("test",4)):
            week=cycle*5+w
            start=FIRST+pd.Timedelta(days=7*week+1)
            for i in range(48):
                rows.append(dict(slot=start+pd.Timedelta(hours=i),window=f"{cycle:02d}:{role}",role=role,hour_in_window=i))
    d=pd.DataFrame(rows).sort_values("slot").reset_index(drop=True)
    if d.slot.duplicated().any() or not d.slot.dt.year.eq(YEAR).all():raise RuntimeError("calendar identity")
    return d

def planned_queries(sites):
    d=sites.rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","elevation_m":"ELEVATION"}).copy()
    fields=["STATION","LONGITUDE","LATITUDE","ELEVATION","block","heldout_block"]
    if not set(fields)<=set(d) or d.STATION.duplicated().any() or not np.isfinite(d[fields[1:4]].to_numpy(float)).all():raise ValueError("invalid station metadata")
    if not d.LONGITUDE.between(-180,180).all() or not d.LATITUDE.between(-90,90).all():raise ValueError("coordinates")
    q=d[fields].merge(calendar(),how="cross")
    # Only target-role stations are needed; selection is metadata/calendar-only.
    q=q[(q.heldout_block.eq(True)&q.role.eq("test"))|(~q.heldout_block.eq(True)&q.role.ne("test"))].copy()
    if q.duplicated(KEYS).any():raise ValueError("duplicate plan")
    return q.reset_index(drop=True)

def add_lag_features(d):
    from kiri.satellite_metrics import solar_elevation
    d=d.sort_values(KEYS).copy()
    groups=d.groupby(["STATION","window"],sort=False)
    for lag in (1,3):
        diff=(d.slot-groups.slot.shift(lag)).dt.total_seconds()/3600
        good=diff.eq(lag)
        for f in ("t_K","td_K","depression_K","wind_ms"):
            d[f+"_lag"+str(lag)]=groups[f].shift(lag).where(good)
    for f in ("t_K","td_K","depression_K"):
        d["delta_"+f]=d[f+"_lag1"]-d[f+"_lag3"]
    t=d.slot-pd.Timedelta(hours=1)
    d["sun_lag1"]=solar_elevation(t.dt,d.LONGITUDE,d.LATITUDE)
    h=2*np.pi*((t.dt.hour+d.LONGITUDE/15)%24)/24
    s=2*np.pi*(t.dt.dayofyear-1)/365.
    d["hour_sin"]=np.sin(h);d["hour_cos"]=np.cos(h)
    d["season_sin"]=np.sin(s);d["season_cos"]=np.cos(s)
    return d
