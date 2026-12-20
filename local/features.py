"""Construct weather and terrain predictors independently of observation files."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path("inputs")
out=Path("out")
out.mkdir(exist_ok=True)
sites=pd.read_csv("saturation/sites.csv")
land={s:dict(np.load(root/(s+".npz"))) for s in sites.station}

def extract(f):
    time=pd.to_datetime(f.stem,format="%Y%m%d%H",utc=True)
    a=dict(np.load(f))
    def ij(y,x):
        return (np.abs(a["lat"]-np.asarray(y)[...,None]).argmin(-1),
                np.abs(a["lon"]-np.asarray(x)[...,None]).argmin(-1))
    for s in sites.itertuples():
        d=land[s.station]
        k=ij(s.lat,s.lon)
        t,td,u,v,ps,blh,cl,temp,gp=[float(a[n][k]) for n in "t td u v ps blh cloud temp gp".split()]
        speed=np.hypot(u,v)
        direction=int(np.rint(np.arctan2(-u,-v)*36/np.pi))%72
        rays=(direction+np.arange(-2,3))%72
        z=d["z"][rays]
        ground=gp/9.80665-29.27*t*np.log(ps/97500)
        dz=s.dem-ground
        # Local shelter and near-surface inversion; 03 JST or weakening morning imprint.
        bowl=max(0,np.median(d["z"][:,9:50])-s.dem)
        closure=(d["z"][:,9:50].max(1)>s.dem+20).mean()
        inv=max(0,temp-t) if ps>97500 else 0.
        stable=np.exp(-speed/3)*np.exp(-max(0,blh)/500)
        night={0:.25,6:0,18:1}[time.hour]
        cold=night*stable*(1-np.clip(cl,0,1))
        # Upstream ocean in 10-80 km fan, attenuated by intervening relief.
        y,x=d["y"][rays,54:],d["x"][rays,54:]
        sea=d["sea"][rays,54:]
        idx=ij(y,x)
        gy,gx=a["lat"][idx[0]],a["lon"][idx[1]]
        from global_land_mask import globe
        good=sea & globe.is_ocean(gy,gx)
        ridge=max(0,np.mean(z.max(axis=1))-s.dem)
        adv=(1-np.exp(-speed/3))*good.mean()*np.exp(-ridge/250)
        def delta(n,ref):
            return float((a[n][idx][good]-ref).mean()) if good.any() else 0.
        # Upstream 1-10 km terrain and 20-40 km air mass.
        ups=max(0,s.dem-z[:,9:].mean())
        lift=ups*min(speed/5,1)
        up=ij(d["y"][rays,64:85],d["x"][rays,64:85])
        yield dict(station=s.station,utc=time,t=t-273.15,td=td-273.15,
           dz=dz,night=night,wind=speed,inv=inv,stable=stable,sky=cl,
           pool=cold*bowl,trap=closure*night*stable,vinv=inv*closure*stable,depth=bowl*stable,
           flow=adv,seaT=adv*delta("t",t),seaD=adv*delta("td",td),seaSkin=adv*delta("skin",t),
           rise=lift,riseT=lift*(a["t"][up].mean()-t),riseD=lift*(a["td"][up].mean()-td),
           moistLift=lift*np.exp(-max(0,t-td)/3),lee=ridge*min(speed/5,1))
files=sorted(root.glob("20*.npz"))
assert len(files)==549,len(files)
data=pd.DataFrame(row for f in files for row in extract(f))
assert not data.isna().any().any()
data.to_csv(out/"features.csv",index=False)
print(data.groupby("station")[["dz","pool","flow","rise","lee"]].mean())
