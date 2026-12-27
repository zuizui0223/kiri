"""China: V1.3.2 dual-satellite inputs on the shared 0.005 degree grid."""
import sys,re,time,h5py,fsspec,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.ndimage import map_coordinates as mc
from china_grid import area
sj=area()
import slope_v12_full as v12,slope_v13 as v13,slope_v131 as v131,gk2a as g,gk2a_hourly as gh,sat_contact as sc
G=v12.geo()
win=v13.window(G)
R,C=g.nav(G['la'],G['lo'],G['z'])
CH=g.CH
chunks=set(zip((R//CH).astype(int),(C//CH).astype(int)))
y0,x0=int(R.min())//CH*CH,int(C.min())//CH*CH
O=v12.offsets()
out=Path('out');out.mkdir(exist_ok=True)
print('grid',win,len(R),chunks,len(O))
def gk(t):
    for t in [t,t+pd.Timedelta(minutes=10)]:
        try:
            u=f"{g.B}/AMI/L1B/FD/{t:%Y%m/%d/%H}/gk2a_ami_le1b_vi006_fd005ge_{t:%Y%m%d%H%M}.nc"
            D=np.full((int(R.max())//CH*CH+CH-y0,int(C.max())//CH*CH+CH-x0),-999,np.float32)
            with fsspec.filesystem('http',block_size=2**20,skip_instance_cache=True).open(u) as fh,h5py.File(fh) as f:
                k,o,c=(float(np.ravel(f.attrs[a])[0]) for a in ('DN_to_Radiance_Gain','DN_to_Radiance_Offset','Radiance_to_Albedo_c'))
                for a,b in sorted(chunks):
                    x=f['image_pixel_values'][a*CH:(a+1)*CH,b*CH:(b+1)*CH]
                    D[a*CH-y0:(a+1)*CH-y0,b*CH-x0:(b+1)*CH-x0]=np.where((x>>14)<2,((x&0xfff)*k+o)*c*100,-999)
            mu=sj.cosz(t,G['la'],G['lo'])
            v=mc(D,[R-y0,C-x0],order=1)
            return np.where((v>=0)&(mu>.15),np.clip(v/np.maximum(mu,.15)*2,0,250),255).astype('u1')
        except Exception as e:print('GK retry',t,str(e)[:110])
    return np.full(len(R),255,'u1')
def frame(t):
    off=O[(f'{t:%Y-%m}',9,[23,1,3,6][task%4])]
    gg={**G,'R':G['R']+off[0],'C':G['C']+off[1]}
    tmp=Path('temp')/t.strftime('%Y%m%d%H%M');tmp.mkdir(exist_ok=True,parents=True)
    sc.H9='https://noaa-himawari9.s3.amazonaws.com'
    D=v12.load(t,gg,tmp)
    a,_,p,_,_=v12.place(D,gg,sj.cosz(t,G['la'],G['lo']))
    hh=D[3];hh=np.where((hh>0)&np.isfinite(hh),np.clip(np.round(hh/50),1,255),0).astype('u1')
    return a,p,hh,np.asarray([D[4],D[5]])
task=int(sys.argv[1]);m=5+task//4;h,mi=[(0,0),(2,30),(4,0),(7,0)][task%4]
def work(j):
    t=pd.Timestamp(2024+j%2,m,2+2*(j//2),tz='UTC')+pd.Timedelta(hours=(-1 if h==23 else h),minutes=mi)
    try:
        with ThreadPoolExecutor(3) as pool:
            x=pool.submit(gk,t.floor('h'))
            if mi:y=pool.submit(gk,t.ceil('h'))
            a,p,hh,rc=frame(t)
            ga=x.result();gb=y.result() if mi else ga
        np.savez_compressed(out/f'{task:02}_{j:02}.npz',a=a,p=p,hh=hh,rc=rc,ga=ga,gb=gb if mi else np.zeros(0,'u1'),t=t.isoformat())
        print(t,float((a<255).mean()),float((ga<255).mean()),float((gb<255).mean()))
        return int((a<255).any() and (ga<255).any() and (gb<255).any())
    except Exception as e:
        print('FAIL',t,type(e).__name__,str(e)[:200]);return 0
with ThreadPoolExecutor(3) as pool:
    n=sum(pool.map(work,range(20)))
    if n<18:n+=sum(pool.map(work,range(20,28)))
print('valid',n)
assert n>=15
