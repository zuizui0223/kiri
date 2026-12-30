import numpy as np, pandas as pd, requests
from pathlib import Path
from scipy.ndimage import label
import realfog9 as r, cloudline as c
from realfog9 import si,lo,G1
def table():
    """The five mountains read automatically, with p0 (no level correction) and v1.1."""
    import cloudline as c
    from realfog6 import ramp
    R = [c.ratio("47821099999", range(2005, 2015)), c.ratio("47818099999", range(2013, 2023)), c.ratio("47690099999", range(2013, 2023))]; K = pd.read_pickle(G1("co2/**/matched2.pkl")); K["v11"] = K.fog; K["p0"] = si(lo(K.fog) - ramp(K.zm.to_numpy(float), "c")); D = pd.read_pickle(G1("dai/**/daisen.pkl")).assign(cam=68); M = pd.concat([K, D])[["cam", "pid", "t", "t0", "h", "d", "hid", "v11", "p0"]].reset_index(drop=True); w = M.t0.dt.month.between(5, 10).to_numpy(); d = M.d.to_numpy(float); M["seen"] = M.hid * np.where(M.cam == 68, np.mean([f(d, w) for f in R], 0), R[0](d, w)); return M



out=Path('reference')
out.mkdir(exist_ok=True)
M=table()
print('REF',M.groupby('cam').agg({'t':'nunique','pid':'nunique','h':['min','max']}))
assert set(M.cam)==set(r.NAME)
M.to_pickle(out/'photo.pkl')
G=pd.read_pickle(G1('land/**/jp.pkl'))
z=np.zeros((4400,5000),np.float32)
land=np.zeros_like(z,bool)
i,j=G.i.astype(int),G.j.astype(int)
land[i,j]=True
z[i,j]=G.z
labels,_=label(~land)
sea=labels==labels[0,-1]
rows=[]
for n in r.NAME:
    y,x=r.centre(n,c.POS)
    i,j=int((46-y)*200),int((x-122)*200)
    I,J=np.mgrid[i-105:i+106,j-130:j+131]
    north=(46-(I+.5)*.005-y)*111200
    east=(122+(J+.5)*.005-x)*111200*np.cos(np.radians(y))
    dist=np.hypot(north,east)
    ok=(dist<=5000)&land[I,J]
    gx,gy,_=np.linalg.lstsq(np.c_[east[ok],north[ok],np.ones(ok.sum())],z[I[ok],J[ok]],rcond=None)[0]
    az=np.arctan2(east,north)
    row=dict(cam=n,gx=gx,gy=gy)
    for k in range(16):
        w=(np.cos(az-k*np.pi/8)>=np.cos(np.pi/6))&(dist<=40000)&(dist>=2000)
        row['sea'+str(k)]=sea[I[w],J[w]].mean()
    rows.append(row)
    print('DEM',n,gx,gy,max(row['sea'+str(k)] for k in range(16)))
pd.DataFrame(rows).to_csv(out/'terrain.csv',index=False)
