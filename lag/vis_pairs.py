import pandas as pd,numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
s=pd.read_csv('asia/sites.csv.gz').query('box==1')
d=pd.read_csv('fr/data.csv').query('id in [466910,467530,467650] and utc >= "2026"')
dem=np.load('fr/terrain.npz')
pairs=[];obs=[]
for i,g in d.groupby('id'):
 r=g.iloc[0]
 x=(s.lon-r.lon)*111200*np.cos(np.radians(r.lat));y=(s.lat-r.lat)*111200
 a=np.hypot(x,y).idxmin();u=s.loc[a]
 dy,dx=np.gradient(gaussian_filter(dem[str(i)],8),100)
 grad=[map_coordinates(k,[[180+y[a]/100],[180+x[a]/100]])[0] for k in [dx,dy]]
 dist=np.hypot(x-x[a],y-y[a])
 c=s[dist.between(4000,15000)&(s.z>=100)].copy()
 c['distance']=dist;c['dx']=(x[a]-x)/dist;c['dy']=(y[a]-y)/dist
 for t in g.itertuples():
  cos=(c.dx*t.u250+c.dy*t.v250)/t.speed250
  q=c[cos>=.70710678].sort_values(['distance','pixel'])
  if q.empty:continue
  v=q.iloc[0]
  p=np.load(pd.Timestamp(t.utc).strftime('scenes/S%Y%m%d%H.npz'))['CldTopHght0'].ravel()
  assert np.isclose(t.cth,p[int(u.pixel)])
  pairs.append([i,t.utc,int(u.pixel),int(v.pixel),v.distance,v.distance/(60*t.speed250*cos[v.name]),p[int(v.pixel)],t.cth,u.z,u.lon,u.lat,*grad,v.z-u.z])
  obs.append([i,t.utc,t.vis,t.rh,t.rain,t.km,t.z,t.era0])
pd.DataFrame(pairs,columns='site utc pixel source distance travel upH cth z lon lat sx sy sourceDz'.split()).to_csv('lag/vis_pairs.csv',index=False,float_format='%.6f')
pd.DataFrame(obs,columns='site utc vis rh precip km stationZ era0'.split()).to_csv('lag/vis_ground.csv',index=False,float_format='%.7g')
print(len(obs))
