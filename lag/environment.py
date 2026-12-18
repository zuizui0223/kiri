import sys
sys.path.insert(0,'thermo')
import mci,pandas as pd,numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
d=pd.read_csv('fr/data.csv').rename(columns={'id':'site'})
p=pd.read_csv('lag/pairs.csv')
s=pd.read_csv('asia/sites.csv.gz').query("box==1").set_index('pixel')
d=d[d.site.isin(p.site)].copy()
dem=np.load('fr/terrain.npz');out=[]
for i,g in p.groupby('site'):
 r=d[d.site==i].iloc[0];pix=np.unique(g[['a','b']]);a=s.loc[pix]
 y=180+(a.lat-r.lat)*1112;x=180+(a.lon-r.lon)*1112*np.cos(np.radians(r.lat))
 dy,dx=np.gradient(gaussian_filter(dem[str(i)],8),100)
 out.append(pd.DataFrame(dict(site=i,pixel=pix,sx=map_coordinates(dx,[y,x]),sy=map_coordinates(dy,[y,x]),z=a.z.values)))
pd.concat(out).to_csv('lag/slope.csv',index=False,float_format='%.7f')
for t,g in d.groupby('utc'):
 k=pd.Timestamp(t).strftime('E%Y%m%d%H.npz')
 v=np.load('thermo/matched/'+k);e=np.load('thermo/heights/'+k)
 H=e['v'][0]/9.80665;T=v['v'][0];ids,w=mci.bilinear_corners(g.lon,g.lat);ix=np.searchsorted(v['ids'],ids)
 assert np.array_equal(v['ids'][ix],ids)
 def at(z):
  u=mci.profile_at(H[:,ix.ravel()],T[:,ix.ravel()],np.tile(g.z.values+z,4))[0]
  return (u.reshape(w.shape)*w).sum(0)
 arr=np.array([at(z) for z in range(0,1501,250)])
 assert np.isfinite(arr).all()
 d.loc[g.index,'peak_dT']=np.diff(arr,axis=0).max(0)
 h=np.maximum(g.z.values-1000,500);d.loc[g.index,'lower_dT']=np.diff(np.array([at(h-g.z.values+z) for z in range(0,1501,250)]),axis=0).max(0)
d[['site','utc','lat','lon','peak_dT','lower_dT','RH','LCL']].to_csv('lag/env.csv',index=False,float_format='%.5f')
print(d.groupby('site').peak_dT.agg(['min','max','size',lambda x:(x>0).sum(),lambda x:(x>.5).sum()]))
