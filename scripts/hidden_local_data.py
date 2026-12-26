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
h=pd.read_csv("pred/mountain.csv.gz",parse_dates=["utc"],usecols=["station","area","utc","hidden","fake"])
h=h[((h.utc.dt.hour==1)&(h.hidden==1))|((h.hidden==0)&(h.fake==1))].copy()
h["panel"]=np.where(h.hidden==1,"landsat",h.utc.dt.year.astype(str))
n=len(h)
for source in [shards("era",["cb","no_base","rise","barrier","speed"]),shards("inv",["inv","above","below","near_inv","strength"])]:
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
h["windward"]=np.maximum(slope,0)*(h.speed>=1)
h["lee"]=np.maximum(-slope,0)*(h.speed>=1)
h["shelter"]=np.maximum(h.barrier,0)
h["cross"]=np.where(h.no_base,0,np.tanh(h.cb/400))
h["contact"]=np.where(h.no_base,0,np.exp(-abs(h.cb)/250))
h["tpi"]=h.station.map(g.tpi)
h["valley"]=h.station.map(g.valley)
cols="windward lee shelter tpi valley cross contact no_base above below near_inv strength inv".split()
x=h.groupby(["panel","area","station"])[cols].mean().reset_index()
x["above"]=x.above.astype(float)
assert x.shape[0]==3*1042 and x.inv.mean()>0 and not x.isna().any().any()
print(x.groupby("panel").mean(numeric_only=True))
Path("local").mkdir(exist_ok=True)
x.to_csv("local/local.csv",index=False)
