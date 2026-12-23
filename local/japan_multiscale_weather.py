from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("stations/new_sites.csv").merge(pd.read_csv("terrain/terrain.csv"),on="station",validate="1:1")
assert len(s)==147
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
    sun=np.array([solar(tt) for tt in times])
    sunrise=np.argmax((sun>=-.833)&(offset[:,None]>=-12)&(offset[:,None]<=0),axis=0)
    assert np.all(sun[sunrise,np.arange(len(s))]>=-.833)
    night=(offset[:,None]>=-15)&(np.arange(len(offset))[:,None]<sunrise[None,:])&(sun<-.833)
    hours=night.sum(0);assert (hours>0).all()
    u=f("10m_u_component_of_wind",t-pd.Timedelta(hours=9))
    v=f("10m_v_component_of_wind",t-pd.Timedelta(hours=9))
    speed=np.hypot(u,v)
    # Pre-specified local anomaly: 2 K maximum, signed terrain position, calm-night factor.
    calm=np.exp(-(speed/3)**2)
    onset=1-np.exp(-np.maximum(0,offset+15)/3)
    decay=np.exp(-np.maximum(0,offset[:,None]-offset[sunrise][None,:])/3)
    a=onset[:,None]*decay*calm[None,:]
    local=s.local_gate.to_numpy()[None,:]
    b5=s.basin5.to_numpy()[None,:];b15=s.basin15.to_numpy()[None,:]
    # Cooling only when broad topographic enclosure and depression permit pooling.
    variants={"raw":(T,D),"local2":(T+2*a*np.tanh(s.tpi.to_numpy()[None,:]/75),D),
              "basin5":(T-2*a*b5,D),"basin15":(T-2*a*b15,D),
              "nested5":(T-2*a*b5*local,D),"nested15":(T-2*a*b15*local,D),
              "nested1":(T-a*b15*local,D),"nested4":(T-4*a*b15*local,D)}
    features={}
    for m,(tt,dp) in variants.items():
        dd=np.maximum(tt-dp,0)
        sf=((dd<=1)&night).sum(0)/hours
        dawn=dd[np.where(offset==-3)[0][0]]
        sr=dd[sunrise,np.arange(len(s))]
        for hr in [0,6]:
            j=np.where(offset==hr)[0][0]
            rh=100*np.exp(17.625*(dp[j]-273.15)/(243.04+dp[j]-273.15)-17.625*(tt[j]-273.15)/(243.04+tt[j]-273.15))
            rate=np.maximum(0,(dd[j]-sr)/np.maximum(hr-offset[sunrise],1))
            features[m,hr]=np.stack([np.minimum(100,rh),dd[j],dawn,sf,rate],axis=1)
    rows=[]
    for hr in [0,6]:
        for i,r in enumerate(s.itertuples()):
            rows.append([r.station,t+pd.Timedelta(hours=hr),speed[i],*np.concatenate([features[m,hr][i] for m in variants])])
    return rows
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2023,2024]])[int(sys.argv[1])::48]
with ThreadPoolExecutor(4) as pool:
    vals=[]
    for i,r in enumerate(pool.map(run,days)):
        vals+=r;print(i+1,len(days),flush=True)
z=pd.DataFrame(vals,columns=["station","utc","wind00",*[f"{m}_{f}" for m in ["raw","local2","basin5","basin15","nested5","nested15","nested1","nested4"] for f in ["RH","deficit","dawn","sat_fraction","dry_rate"]]])
assert np.isfinite(z.select_dtypes("number")).all().all()
z.to_csv(out/f"weather{sys.argv[1]}.csv.gz",index=False)
