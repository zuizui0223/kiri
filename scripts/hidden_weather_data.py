from pathlib import Path
import numpy as np
import pandas as pd

def shards(tag,cols):
    paths=sorted(Path("met").glob(tag+"_*.csv.gz"))
    assert len(paths)==24,(tag,len(paths))
    return pd.concat([pd.read_csv(p,usecols=["station","utc"]+cols,parse_dates=["utc"]) for p in paths],ignore_index=True)

g=pd.read_csv("pred/grid.csv").query("panel=='slope'").set_index("station")
q=np.load("p/px.npz")
i,j,z=q["i"].astype(int),q["j"].astype(int),q["z"]
dem=np.zeros((4400,5000),dtype=np.float32)
dem[i,j]=z
ix=g.px.to_numpy()
assert np.allclose(z[ix],g.elev)
near=[]
for angle in np.arange(16)*np.pi/8:
    off=np.arange(1,3.1,.5)[:,None]
    yy=np.rint(i[ix]-off*np.cos(angle)/.555).astype(int)
    xx=np.rint(j[ix]+off*np.sin(angle)/(.555*np.cos(np.deg2rad(g.lat.to_numpy())))).astype(int)
    near.append(dem[yy,xx].mean(0))
near=np.stack(near,axis=1)
g["tpi"]=g.elev-near.mean(1)
g["valley"]=np.maximum(-g.tpi,0)
h=pd.read_csv("pred/mountain.csv.gz",parse_dates=["utc"],usecols=["station","area","utc","hidden","fake","sat_p","baseline"])
# Freeze sample weights before selecting the obscured epochs.
warm=h[h.utc.dt.hour==1].copy()
warm["month"]=warm.utc.dt.month
warm["panel"]="landsat"
warm["weight"]=1/(6*warm.groupby(["station","month"]).utc.transform("size"))
fake=h[(h.hidden==0)&h.fake.notna()].copy()
fake["panel"]=fake.utc.dt.year.astype(str)
fake["weight"]=1/fake.groupby(["station","panel"]).utc.transform("size")
h=pd.concat([warm[warm.hidden==1],fake[fake.fake==1]],ignore_index=True)
assert h.sat_p.notna().all()
n=len(h)
for source in [shards("rh",["rh"]),shards("era",["cb","no_base","rise","barrier","speed"]),shards("inv",["inv","above","below","near_inv","strength"])]:
    h=h.merge(source,on=["utc","station"],validate="1:1")
assert len(h)==n
# Match the archived direction bin by its pair of upwind DEM diagnostics.
# Average equally over directions with identical summaries.
idx=g.index.get_indexer(h.station)
assert idx.min()>=0
e=g.elev.to_numpy()[idx]
count=np.zeros(n)
slope=np.zeros(n)
for k in range(16):
    ok=(abs(e-g["edge"+str(k)].to_numpy()[idx]-h.rise.to_numpy())<.01)&(abs(g["top"+str(k)].to_numpy()[idx]-e-h.barrier.to_numpy())<.01)
    count+=ok
    slope+=ok*(e-near[idx,k])
assert count.min()>=1
print("Fraction with ambiguous wind sector",np.mean(count>1))
slope=slope/count

# Fixed directional adjustments. Use signed height only near a detected cloud base.
h["wind"]=np.where((h.speed>=5)&(h.rh>=.9),np.tanh(slope/250),0)
h["valley"]=np.where((h.speed<=2)&(h.inv==1)&(~h.above.astype(bool)),np.tanh(h.station.map(g.valley)/200),0)
h["base"]=np.where((~h.no_base)&(h.cb.abs()<=250),-h.cb/250,0)
out=Path("weather")
out.mkdir(exist_ok=True)
h[["panel","area","station","utc","sat_p","weight","wind","valley","base"]].to_csv(out/"events.csv.gz",index=False)
print(h.groupby("panel")[["wind","valley","base"]].agg(lambda x:(x!=0).mean()))
