"""Frozen annual reanalysis covariates; no gridded fog or missing-as-zero."""
import numpy as np
import pandas as pd
YEARS=(2021,2022,2023,2024)

def grid_center(lat,lon):
    # Fixed nearest native ERA5 0.25 degree coordinate; no DEM downscaling.
    return float(np.floor(float(lat)*4+.5)/4),float(np.floor(float(lon)*4+.5)/4)

def daily_summary(response,lat,lon):
    if not isinstance(response,dict) or response.get("error"):
        raise ValueError("archive API error")
    if abs(float(response["latitude"])-lat)>1e-4 or abs(float(response["longitude"])-lon)>1e-4:
        raise ValueError("returned grid center differs from requested native center")
    if response.get("utc_offset_seconds")!=0:raise ValueError("not UTC calendar")
    units=response["daily_units"]
    if units.get("temperature_2m_mean")!="°C" or units.get("precipitation_sum")!="mm":
        raise ValueError("daily units")
    d=response["daily"]
    expected=pd.date_range("2021-01-01","2024-12-31",freq="D")
    dates=pd.to_datetime(d["time"],errors="raise")
    if not pd.DatetimeIndex(dates).equals(expected):raise ValueError("daily calendar incomplete")
    t=np.array(d["temperature_2m_mean"],float);p=np.array(d["precipitation_sum"],float)
    if len(t)!=len(expected) or len(p)!=len(expected):raise ValueError("daily vector lengths")
    if not np.isfinite(t).all() or not np.isfinite(p).all() or (p<0).any() or (t<-90).any() or (t>65).any():
        raise ValueError("invalid daily values")
    q=pd.DataFrame(dict(date=expected,temperature=t,precipitation=p))
    q=q[~(q.date.dt.month.eq(2)&q.date.dt.day.eq(29))].copy()
    q["year"]=q.date.dt.year
    rows=[]
    for year,g in q.groupby("year",sort=True):
        if len(g)!=365:raise ValueError("common calendar denominator")
        rows.append(dict(year=int(year),days=len(g),temperature_C=float(g.temperature.mean()),
            precipitation_daily_mm=float(g.precipitation.mean()),precipitation_365day_mm=float(g.precipitation.sum())))
    if tuple(x["year"] for x in rows)!=YEARS:raise ValueError("years")
    return rows

def station_changes(stations,annual):
    d=stations.copy()
    if d.station.duplicated().any() or annual.duplicated(["grid_lat","grid_lon","year"]).any():
        raise ValueError("climate key")
    d[["grid_lat","grid_lon"]]=pd.DataFrame([grid_center(x,y) for x,y in zip(d.lat,d.lon)],index=d.index)
    rows=[]
    a=annual.set_index(["grid_lat","grid_lon","year"])
    for s in d.itertuples(index=False):
        keys=[(s.grid_lat,s.grid_lon,y) for y in YEARS]
        if not all(k in a.index for k in keys):continue
        v=a.loc[keys]
        rate=d.loc[d.station.eq(s.station),[str(y) for y in YEARS]].iloc[0].to_numpy(float)
        if not np.isfinite(rate).all() or not np.all((rate>=0)&(rate<=1)):
            raise ValueError("annual fog rate")
        t=v.temperature_C.to_numpy(float);r=np.log1p(v.precipitation_daily_mm.to_numpy(float))
        if not np.isfinite(t).all() or not np.isfinite(r).all():raise ValueError("climate values")
        rows.append(dict(station=s.station,block=f"{int(np.floor(s.lon/2))}:{int(np.floor(s.lat/2))}",
            grid_id=f"{s.grid_lat:.2f}:{s.grid_lon:.2f}",
            dt_early=t[1]-t[0],dr_early=r[1]-r[0],df_early=rate[1]-rate[0],
            dt_late=t[3]-t[2],dr_late=r[3]-r[2],df_late=rate[3]-rate[2]))
    return pd.DataFrame(rows,columns=["station","block","grid_id","dt_early","dr_early","df_early","dt_late","dr_late","df_late"])
