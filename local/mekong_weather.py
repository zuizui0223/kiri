from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("stations/new_sites.csv").merge(pd.read_csv("terrain/terrain.csv"),on="station",validate="1:1")
s=s.merge(pd.read_csv("cv/cv_geometry.csv"),on="station",validate="1:1")
assert len(s)>=8
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
ii=np.abs(ds.latitude.values[:,None]-s.LATITUDE.values).argmin(0)
jj=np.abs((ds.longitude.values[:,None]-s.LONGITUDE.values+180)%360-180).argmin(0)
def f(k,t):
    for attempt in range(5):
        try:return ds[k].sel(time=np.datetime64(t)).transpose("latitude","longitude").values[ii,jj]
        except Exception:
            if attempt==4:raise
            time.sleep(2)
# Bulk control volume: fixed 30 m layer above local DEM floor with open or closed outlet.
CP=1004.;LV=2.5e6;G=9.81;RHO=1.2;DT=3600.
def qs(T,p):
    e=611.2*np.exp(17.67*(T-273.15)/(T-29.65))
    return .622*e/(p-.378*e)
def td(q,p):
    e=p*q/(.622+.378*q)
    x=np.log(np.maximum(e,1)/611.2)
    return 273.15+243.5*x/(17.67-x)
def equilibrate(enthalpy,total,p):
    # Solve reversible warm-liquid equilibrium at fixed moist enthalpy and total water.
    lo=np.full_like(total,200.);hi=np.full_like(total,370.)
    for _ in range(35):
        mid=(lo+hi)/2
        vap=np.minimum(total,qs(mid,p))
        low=CP*mid+LV*vap<enthalpy
        lo=np.where(low,mid,lo);hi=np.where(low,hi,mid)
    temp=(lo+hi)/2;vap=np.minimum(total,qs(temp,p))
    liquid=np.maximum(0,total-vap)
    assert np.max(np.abs(CP*temp+LV*vap-enthalpy))<.01
    assert np.max(np.abs(vap+liquid-total))<1e-9
    return temp,vap,liquid
def control(T,D,P,U,V,rad,night,wet=True,local_rad=.05,scale=1.):
    # A slab occupies DEM storage to a fixed 30m layer above the local floor. Equal replacement
    # flows maintain mass; this is not a resolved flow or time-evolving free surface.
    A=s.area.to_numpy();vol=s.volume.to_numpy()
    valid=(A>0)&(vol>0)&(s.site_depth.to_numpy()>2)
    h=np.maximum(10,vol/np.maximum(A,1))
    area=np.maximum(A,1);volume=np.maximum(vol,1)
    width=s.outlet_width.to_numpy();slope=s.slope.to_numpy()
    # slope layer thickness and parcel heat loss efficiency are prespecified.
    hs=10.;L=np.maximum(90,np.sqrt(s.source_area.to_numpy()))
    src=s.source_area.to_numpy()/L
    dE=np.zeros(len(s));dq=np.zeros(len(s))
    outT=T.copy();outD=D.copy();liqs=np.zeros_like(T)
    for j in range(1,len(T)):
        ambq=np.minimum(qs(D[j],P[j]),qs(T[j],P[j]))
        base=CP*T[j]+LV*ambq
        loss=np.maximum(0,-rad[j])/DT
        cooling=np.minimum(5.,.05*loss*DT/(RHO*CP*hs))*night[j]
        # Gravity drainage along slope, cold inflow and equal ambient displacement.
        ud=np.sqrt(np.maximum(0,G*cooling/T[j]*hs*slope))
        Qin=scale*src*hs*ud
        wind=np.hypot(U[j],V[j]);along=np.maximum(0,U[j]*s.outlet_e.to_numpy()+V[j]*s.outlet_n.to_numpy())
        # Wind exchange through the outlet plus bulk turbulent entrainment.
        gap=np.clip(30.-s.depth.to_numpy(),0,30.)
        Qout=width*gap*(along+.1*wind)
        Qmix=area*(.002+.003*wind)
        # Exchange is balanced by background inflow; total volume constant.
        flow=Qin+Qout+Qmix
        frac=1-np.exp(-DT*flow/volume)
        forcing=np.divide(Qin,flow,out=np.zeros_like(flow),where=flow>0)
        dE=(1-frac)*dE-frac*forcing*CP*cooling
        dq=(1-frac)*dq
        # Additional local nighttime radiation, treated as a subgrid residual.
        dE-=local_rad*loss*DT/(RHO*h)*night[j]
        dE=np.where(valid,dE,0);dq=np.where(valid,dq,0)
        total=np.maximum(1e-9,ambq+dq)
        if wet:
            temp,vap,liq=equilibrate(base+dE,total,P[j])
            # Liquid removal as a declared 1-hour e-folding sedimentation/
            # liquid removal proxy; not an observed droplet microphysics model.
            dq=vap+liq*np.exp(-1)-ambq
        else:
            vap=ambq;temp=T[j]+dE/CP;liq=np.zeros_like(temp)
        # Frozen raw at non-valley sites and initial time.
        outT[j]=np.where(valid,temp,T[j]);outD[j]=np.where(valid,td(vap,P[j]),D[j])
        liqs[j]=np.where(valid,liq,0)
    assert np.isfinite(outT).all() and np.isfinite(outD).all()
    return outT,outD,liqs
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
    # Exclude daylight at the preceding evening boundary. Require an upward crossing.
    rising=(sun>=-.833)&(np.roll(sun,1,axis=0)<-.833)&(offset[:,None]>=-12)&(offset[:,None]<=0)
    assert np.all(rising.sum(0)==1)
    sunrise=np.argmax(rising,axis=0)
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
    P=np.array([f("surface_pressure",tt) for tt in times])
    U=np.array([f("10m_u_component_of_wind",tt) for tt in times])
    V=np.array([f("10m_v_component_of_wind",tt) for tt in times])
    rad=np.array([f("surface_net_thermal_radiation",tt) for tt in times])
    pool,dew,liq=control(T,D,P,U,V,rad,night)
    hT,hD,_=control(T,D,P,U,V,rad,night,wet=False)
    noT,noD,_=control(T,D,P,U,V,rad,night,local_rad=0.)
    slowT,slowD,_=control(T,D,P,U,V,rad,night,scale=.5)
    variants={"raw":variants["raw"],"nested15":variants["nested15"],"basin15":variants["basin15"],
              "budget":(pool,dew),"heat_only":(hT,hD),"no_local_rad":(noT,noD),"half_inflow":(slowT,slowD)}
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
            rows.append([r.station,t+pd.Timedelta(hours=hr),speed[i],liq[np.where(offset==hr)[0][0],i]*1000,liq[:,i].max()*1000,*np.concatenate([features[m,hr][i] for m in variants])])
    return rows
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2021,2024]])[int(sys.argv[1])::48]
with ThreadPoolExecutor(4) as pool:
    vals=[]
    for i,r in enumerate(pool.map(run,days)):
        vals+=r;print(i+1,len(days),flush=True)
z=pd.DataFrame(vals,columns=["station","utc","wind00","liquid_gkg","max_liquid_gkg",*[f"{m}_{f}" for m in ["raw","nested15","basin15","budget","heat_only","no_local_rad","half_inflow"] for f in ["RH","deficit","dawn","sat_fraction","dry_rate"]]])
assert np.isfinite(z.select_dtypes("number")).all().all()
z.to_csv(out/f"weather{sys.argv[1]}.csv.gz",index=False)
