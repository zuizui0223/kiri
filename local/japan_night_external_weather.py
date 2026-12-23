from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
old=pd.read_csv("stations/old_sites.csv");new=pd.read_csv("stations/new_sites.csv")
s=pd.concat([old,new],ignore_index=True)
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
ii=np.abs(ds.latitude.values[:,None]-s.LATITUDE.values).argmin(0)
jj=np.abs((ds.longitude.values[:,None]-s.LONGITUDE.values+180)%360-180).argmin(0)
def f(k,t):
    for attempt in range(5):
        try:return ds[k].sel(time=np.datetime64(t)).transpose("latitude","longitude").values[ii,jj]
        except Exception:
            if attempt==4:raise
            time.sleep(2)
def solar(t):
    # Approximate NOAA solar zenith using UTC time and geographic longitude.
    h=t.hour+t.minute/60
    gamma=2*np.pi/365*(t.dayofyear-1+(h-12)/24)
    eq=229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)-.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    dec=.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)-.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)-.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma)
    ha=np.radians((h*60+eq+4*s.LONGITUDE.to_numpy())/4-180)
    lat=np.radians(s.LATITUDE.to_numpy())
    return np.degrees(np.arcsin(np.clip(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha),-1,1)))
offset=np.arange(-15,7)
def run(day):
    t=pd.Timestamp(day)
    times=[t+pd.Timedelta(hours=int(h)) for h in offset]
    T=np.array([f("2m_temperature",tt) for tt in times])
    D=np.array([f("2m_dewpoint_temperature",tt) for tt in times])
    dd=np.maximum(T-D,0)
    sun=np.array([solar(tt) for tt in times])
    # Only 18 JST onward. First hourly sample following astronomical sunrise.
    sunrise=np.argmax((sun>=-.833)&(offset[:,None]>=-12)&(offset[:,None]<=0),axis=0)
    assert np.all(sun[sunrise,np.arange(len(s))]>=-.833)
    # All night features use elapsed hours strictly before first sunlit sample.
    night=(offset[:,None]>=-15)&(np.arange(len(offset))[:,None]<sunrise[None,:])&(sun<-.833)
    hours=night.sum(0);sat=((dd<=1)&night).sum(0)
    assert (hours>0).all()
    fraction=sat/hours
    dawn=dd[np.where(offset==-3)[0][0]]
    sr=dd[sunrise,np.arange(len(s))]
    rows=[]
    for hr in [0,6]:
        j=np.where(offset==hr)[0][0]
        rh=100*np.exp(17.625*(D[j]-273.15)/(243.04+D[j]-273.15)-17.625*(T[j]-273.15)/(243.04+T[j]-273.15))
        rate=np.maximum(0,(dd[j]-sr)/np.maximum(hr-offset[sunrise],1))
        for i,r in enumerate(s.itertuples()):
            if (t.year==2023)!=(r.station.startswith("n")):continue
            rows.append([r.station,t+pd.Timedelta(hours=hr),min(100,rh[i]),dd[j,i],dawn[i],int(hours[i]),int(sat[i]),fraction[i],rate[i],int(offset[sunrise[i]])])
    return rows
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2008,2013,2023]])[int(sys.argv[1])::48]
with ThreadPoolExecutor(4) as pool:
    vals=[]
    for i,r in enumerate(pool.map(run,days)):
        vals+=r;print(i+1,len(days),flush=True)
z=pd.DataFrame(vals,columns=["station","utc","RH","deficit","dawn","night_hours","sat_hours","sat_fraction","dry_rate","sunrise_offset"])
assert np.isfinite(z.select_dtypes("number")).all().all()
z.to_csv(out/f"weather{sys.argv[1]}.csv.gz",index=False)
