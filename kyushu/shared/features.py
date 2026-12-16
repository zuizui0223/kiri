"""Build site-level topography, climate and local cloud contrasts. Run from kyushu."""
import numpy as np,pandas as pd
s=pd.read_csv('sites.csv')
d=pd.read_csv('points.csv.gz').drop_duplicates(['x','y'])
s=s.merge(d[['x','y','z','region']],on=['x','y'],how='left',validate='one_to_one')
import rasterio,glob
from scipy.ndimage import uniform_filter
M=np.zeros((4800,3600),np.float32)
for fn in glob.glob('Copernicus*.tif'):
    with rasterio.open(fn) as a:
        y,x=round(a.transform.f),round(a.transform.c)
        M[(34-y)*1200:(35-y)*1200,(x-129)*1200:(x-128)*1200]=a.read(1)
i=np.clip(np.rint((34-s.y)*1200).astype(int),1,4798).to_numpy()
j=np.clip(np.rint((s.x-129)*1200).astype(int),1,3598).to_numpy()
assert np.allclose(s.z,M[i,j])
for w in (7,23,69):
    s['valley'+str(w)]=uniform_filter(M,size=w)[i,j]-s.z
s['north']=(M[i+1,j]-M[i-1,j])/185.3
s['east']=(M[i,j-1]-M[i,j+1])/(185.3*np.cos(np.deg2rad(s.y)))
s['slope']=np.hypot(s.north,s.east)
sh=[]
for angle in np.arange(16)*np.pi/8:
    u=np.arange(1,25)[:,None]
    di=np.rint(u*np.cos(angle)).astype(int);dj=np.rint(u*np.sin(angle)).astype(int)
    distance=92.65*np.hypot(di,dj*np.cos(np.deg2rad(s.y.values)))
    h=M[np.clip(i+di,0,4799),np.clip(j+dj,0,3599)]-s.z.values
    sh.append(np.sin(np.arctan(np.maximum(0,(h/distance).max(0))))**2)
s['obstruction']=np.mean(sh,0)
for name in ['vpd','ppt']:
    f=np.load(name+'.npz')
    ii=np.abs(f['lat']-s.y.values[:,None]).argmin(1)
    jj=np.abs(f['lon']-s.x.values[:,None]).argmin(1)
    v=f['x'][:,ii,jj].T.reshape(-1,30,12).mean(1)
    s[name]=v.mean(1)
    if name=='vpd':
        peak=np.argmax(v,axis=1)
        s['vmax']=v.max(1)
    else:s['pmaxv']=v[np.arange(len(s)),peak]
a=np.load('july.npz')
V,C=[a[k].reshape(31,24,-1) for k in ['vpd','cf']]
w=pd.read_csv('rain/local_main.csv')
assert np.allclose(s[['x','y']],w[['x','y']])
for k in ['dry_peak','dry_hours','onsets','sub','rain_mm','rain_gap','gain','hit','wet_hours']:s[k]=w[k]
s['actual']=V.mean((0,1))
for tag,cut,n in [('main',.05,3),('strict',.01,5),('loose',.1,3)]:
    ref=C<=cut
    count=ref.sum(0)
    clear=(V*ref).sum(0)/np.maximum(count,1)
    hit=(C>=.25)&(count>=n)
    s['delta_'+tag]=((clear-V)*hit).mean((0,1))
    s['support_'+tag]=hit.mean((0,1))
s['cloud']=(C>=.25).mean((0,1))
s['scenario_vpd']=s.actual+s.delta_main
s.to_csv('shared/local.csv.gz',index=False)
print(s.groupby('region')[['actual','scenario_vpd','cloud','support_main','delta_main']].mean())
print(s.isna().sum().loc[lambda z:z>0])
