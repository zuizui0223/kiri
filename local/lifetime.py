"""Match previous and current reports separately; no station variables in predictors."""
import pandas as pd
import numpy as np
from pathlib import Path
from parcel import es
out=Path("out")
out.mkdir(exist_ok=True)
sites={47818:('Unzen',32.737,130.262),47821:('Aso',32.880,131.073),47814:('Hita',33.32167,130.92833),47824:('Hitoyoshi',32.21667,130.755),47829:('Miyakonojo',31.73,131.08167)}
frames=[]
for year in [2008,2013]:
 for station,(name,lat,lon) in sites.items():
  a=pd.read_csv(f'in/{station}-{year}.csv',low_memory=False)
  a=a[(a.REPORT_TYPE=='FM-12')].copy()
  vis=a.VIS.str.split(',')
  aw=a.AW1.str.split(',')
  metres=pd.to_numeric(vis.str[0],errors='coerce')
  valid=metres.lt(999999)&~vis.str[1].isin(['2','3','6','7'])
  ww=pd.to_numeric(aw.str[0],errors='coerce')
  fog=ww.between(30,35)&~aw.str[1].isin(['2','3','6','7'])
  b=pd.DataFrame(dict(station=name,utc=pd.to_datetime(a.DATE),lat=lat,lon=lon,
        fog=np.where(valid&(metres<1000)&fog,1.,np.where(valid&(metres>=1000)&~fog,0.,np.nan)),
        low=np.where(valid,(metres<1000).astype(float),np.nan),ww=ww,metres=metres))
  assert not b.utc.duplicated().any()
  frames.append(b)

obs=pd.concat(frames,ignore_index=True)
lag=obs[["station","utc","fog","low"]].rename(columns={"fog":"prior","low":"prior_vis"})
lag["utc"]+=pd.Timedelta(hours=1)
obs=obs.merge(lag,on=["station","utc"],how="left",validate="1:1")

obs.groupby(["station","prior"],dropna=False).fog.agg(["count","sum","mean"]).to_csv(out/"hourly.csv")
keys=["station","utc"]
x=pd.read_csv("base/adaptive10.csv",parse_dates=["utc"])
x=x.merge(obs[keys+["prior","prior_vis","fog"]],on=keys,validate="1:1",suffixes=("","_audit"))
assert len(x)==7286 and x.fog.equals(x.fog_audit)
for year,path in [(2008,"in"),(2013,"repeat")]:
 for part in range(8):
    with np.load(f"{path}/profile{part}.npz") as h,np.load(f"{path}/surface{part}.npz") as s,np.load(f"water/water{year}_{part}.npz") as m:
        assert all(np.array_equal(m[k],h[k]) for k in ["t","levels","lat","lon"])
        assert np.array_equal(m["t"],s["t"])
        g=x[x.utc.isin(pd.DatetimeIndex(m["t"]))]
        t=m["t"].searchsorted(g.utc.to_numpy("datetime64[h]"))
        fields=list(m["fields"])
        if part==0:print(year,fields)
        surface=np.concatenate([m["weather"],np.stack([s["v2"],s["v3"],s["v4"]],axis=1)],axis=1)
        clouds=np.concatenate([m["cloud"],h["data"][:,:1]],axis=1)
        def at(lon,lat,arr):
            y=(lat-m["lat"][0])*4
            x0=(lon-m["lon"][0])*4
            i,j=y.astype(int),x0.astype(int)
            assert min(y.min(),x0.min())>=0 and i.max()+1<len(m["lat"]) and j.max()+1<len(m["lon"])
            r=0.
            for di in (0,1):
                for dj in (0,1):
                    w=(1-abs(y-i-di))*(1-abs(x0-j-dj))
                    r=r+w.reshape((-1,)+(1,)*(arr.ndim-3))*arr[t,:,i+di,j+dj]
            return r
        X,Y=g.lon.values,g.lat.values
        v=at(X,Y,surface)
        x.loc[g.index,fields+["u","v","layer"]]=v
        def liquid(X,Y,ht):
            now,prev,z0,z1=at(X,Y,clouds)[:,:,::-1].transpose(1,0,2)
            def interp(z,q):
                assert (np.diff(z,axis=1)>0).all()
                return np.array([np.interp(a+20,b,c) for a,b,c in zip(ht,z,q)]).clip(0)*1000
            return interp(z1,now),interp(z0,prev),(ht+20<z1[:,0])
        # Previous-hour upwind point under a steady 10 m wind, truncate at 30 km.
        f=np.minimum(3.6*g.speed.values/10,3.)
        q,q0,below=liquid(X,Y,g.height.values)
        _,up,_=liquid(X+f*g.dx10.values,Y+f*g.dy10.values,g.height.values)
        x.loc[g.index,["q","q0","below","upwind"]]=np.column_stack([q,q0,below,up])
x["lagRH"]=np.minimum(100,100*es(x["2m_dewpoint_temperature"])/es(x["2m_temperature"]))
x["LW"]=-x.surface_net_thermal_radiation/3600
x["SW"]=x.surface_net_solar_radiation/3600
assert 1<x.LW.abs().median()<300 and 0<x.SW.median()<1400
if "friction_velocity" in x:
    x["ustar"]=x.friction_velocity.abs()
else:
    # Neutral drag approximation. The gust field, if present, is not friction velocity.
    x["ustar"]=.4*x.speed/np.log(10/.1)
x["eps"]=x.ustar**3/(.4*10)
x["dryLoss"]=np.log1p(x.eps*1e4)*(1-x.raw/100).clip(lower=0)
x["advect"]=(x.upwind-x.q0)*np.minimum(x.speed*3.6/10,1.)
x["morning"]=x.utc.dt.hour.eq(0).astype(float)
for col in ["q","q0","upwind","eps"]:
    x["log"+col]=np.log1p(x[col]*(100 if col!="eps" else 1e4))
print(x[["q","q0","upwind","below","lagRH","LW","SW","ustar","eps"]].describe())
assert x[["q","q0","upwind","lagRH","LW","SW","eps","advect"]].notna().all().all()
x.to_csv(out/"predictors.csv",index=False)
