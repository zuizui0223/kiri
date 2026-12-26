"""Farneback tracking. No image at the target time is read."""
from pathlib import Path
import numpy as np,pandas as pd,cv2
cv2.setNumThreads(1)
grid=pd.read_csv("pred/grid.csv").query("panel=='slope'")
cent=grid.groupby("area")[["lat","lon"]].mean()
grid=grid.set_index("station")
files=sorted(Path("met").glob("wind_*.csv.gz"))
assert len(files)==12
wind=pd.concat([pd.read_csv(f,parse_dates=["utc"]) for f in files])
ev=pd.read_csv("tracking/events.csv.gz",dtype={"panel":str},parse_dates=["utc"],usecols=["utc","panel","station","sat_p","weight","area","truth"])
ev=ev.merge(wind[["utc","station","u","v","cloud"]],how="left",on=["station","utc"],validate="m:1")
seq={}
for path in sorted(Path("seq").glob("h9_*.npz")):
    with np.load(path) as f:
        assert list(f["areas"])==list(cent.index)
        for t,image in zip(pd.to_datetime(f["t"]),f["a"]):
            assert t not in seq
            seq[t]=image
assert len(seq)==864
Path("opt").mkdir(exist_ok=True)
pd.DataFrame([(t,(a<3).mean()) for t,a in sorted(seq.items())],columns=["utc","valid_fraction"]).to_csv("opt/coverage.csv",index=False)
print("Available frames",sum((a<3).any() for a in seq.values()),flush=True)

def prep(a):
    valid=(a<2).astype("float32")
    def blur(x):return cv2.GaussianBlur(x,(7,7),1.3)
    den=blur(valid)
    smooth=blur((a==1).astype("float32"))/np.maximum(.01,den)
    return np.round(255*np.where(den>.15,smooth,.5)).astype("uint8"),den

def flow(a,b):
    return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,13,4,5,1.1,0)
rng=np.random.default_rng(1226)
test=rng.integers(0,256,(61,61),dtype=np.uint8)
assert np.allclose(np.median(flow(test,np.roll(test,(-1,2),axis=(0,1)))[14:-14,14:-14],axis=(0,1)),[2,-1],atol=.25)

def sample(a,xy):
    return cv2.remap(a,xy.astype("float32").reshape(-1,1,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)[:,0]

def side(images,xy,wind,sign):
    # Motion from the farther image towards the nearer image points towards the gap.
    n=len(xy)
    res=np.full((n,5),np.nan)
    for lag in range(1,6):
        if np.isfinite(res[:,0]).all():break
        a,b=images[sign*(lag+1)],images[sign*lag]
        if min((a<2).sum(),(b<2).sum())<80:continue
        first,da=prep(a)
        last,db=prep(b)
        rev=flow(last,first)
        fwd=flow(first,last)
        src=xy.copy()
        for _ in range(4):
            src=xy+lag*sample(rev,src)
        back=sample(rev,src)
        prev=src+back
        norm=lambda v:np.linalg.norm(v,axis=1)
        fb=norm(back+sample(fwd,prev))
        closure=norm(src-lag*back-xy)
        dx=np.rint(src).astype(int).clip(0,60)
        near=b[dx[:,1],dx[:,0]]
        dp=np.rint(prev).astype(int).clip(0,60)
        far=a[dp[:,1],dp[:,0]]
        # Uniform patches do not constrain optical flow even when the round trip is zero.
        def textured(image,at):
            return (sample(cv2.blur((image==1).astype("float32"),(13,13)),at)>.06)&(sample(cv2.blur((image==0).astype("float32"),(13,13)),at)>.06)
        rich=textured(b,src)&textured(a,prev)
        ok=(rich&np.isnan(res[:,0])&(near<2)&(far<2)&(sample(da,prev)>.65)&(sample(db,src)>.65)&
            (fb<1.)&(closure<1.)&(norm(back)<6)&(src.min(1)>2)&(src.max(1)<58))
        # Before: reverse flow points backward. After: reverse flow points forward.
        vel=sign*back*(2000/600)
        diff=norm(vel-wind)
        res[ok]=np.column_stack([near,np.full(n,lag*10),diff,norm(vel),fb])[ok]
    return res

ev["pilot"]=(ev.utc.dt.hour==1)&ev.utc.dt.day.isin([1,7,11,17,21,27])
assert ev.loc[ev.pilot,["u","v"]].notna().all().all()
names=["value","lag","mismatch","speed","fb"]
for (t,area,panel),g in ev[ev.pilot].groupby(["utc","area","panel"]):
    j=cent.index.get_loc(area)
    lat,lon=cent.loc[area]
    sites=grid.loc[g.station]
    xy=np.column_stack([30+(sites.lon-lon)*55.6*np.cos(np.deg2rad(lat)),30-(sites.lat-lat)*55.6])
    images={}
    for lag in (*range(-6,0),*range(1,7)):
        stamp=t+pd.Timedelta(minutes=lag*10)
        a=seq[stamp][j].copy()
        if panel!="landsat":
            a[seq[stamp.replace(year=4049-stamp.year)][j]>=2]=3
        images[lag]=a
    for sign,key in [(-1,"pre"),(1,"post")]:
        arr=side(images,xy,g[["u","v"]].to_numpy(),sign)
        ev.loc[g.index,[key+x for x in names]]=arr
        ix=np.rint(xy).astype(int)
        vals=np.stack([images[sign*i][ix[:,1],ix[:,0]] for i in range(1,6)])
        valid=vals<2
        best=valid.argmax(0)
        ev.loc[g.index,key+"static"]=np.where(valid.any(0),vals[best,np.arange(len(g))],np.nan)
        ev.loc[g.index,key+"staticlag"]=np.where(valid.any(0),10*(best+1),np.nan)
Path("opt").mkdir(exist_ok=True)
ev.to_csv("opt/tracks.csv.gz",index=False)
print(ev[ev.pilot].groupby("panel")[["prelag","postlag","sat_p"]].count())
