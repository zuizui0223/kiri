import pandas as pd,numpy as np,json
from scipy.interpolate import RegularGridInterpolator
s=pd.read_csv('sites.csv')
d=pd.read_csv('points.csv.gz').drop_duplicates(['x','y'])
s=s.merge(d[['x','y','z','region']],on=['x','y'],validate='one_to_one',how='left')
assert len(s)==5997 and s.region.notna().all()
a=np.load('july.npz');w=np.load('rewet/lwc.npy')
v=a['vpd'];cf=a['cf']
s['sub']=a['sub'].mean(0);s['strict']=a['sub'].max(0)==0
s['ambient']=v.reshape(31,24,-1)[:,:9].mean((0,1))
s['dry_hours']=(v>=.5).sum(0)
s['burden']=np.maximum(0,v-.5).sum(0)
s['onsets']=((v[1:]>=.5)&(v[:-1]<.5)).sum(0)
f=[np.load(f'tp_{i}.npz') for i in range(4)]
for u in f:
 assert json.loads(str(u['attrs']))['units']=='m'
 assert np.array_equal(u['lat'],np.arange(30,34.01,.25)) and np.array_equal(u['lon'],np.arange(129,132.01,.25))
assert np.array_equal(np.concatenate([u['utc'] for u in f]),np.datetime64('2020-07-01T00','h')+np.arange(744))
p=np.concatenate([u['metres'] for u in f])*1000.
print(p.min(),p.max(),np.percentile(p.sum(0),[0,50,100]),flush=True)
assert p.min()>-.01 and p.max()<200
p=np.maximum(0,p)
def longest(b):
 n=np.zeros(len(s),int);peak=n.copy()
 for row in b:
  n=(n+1)*row;peak=np.maximum(peak,n)
 return peak
s['dry_peak']=longest(v>=.5)
rows=[]
for name,limit,h,method,lwc in [('main',.1,6,'linear',10),('trace',.01,6,'linear',10),('day',.1,24,'linear',10),('nearest',.1,6,'nearest',10),('dense',.1,6,'linear',30)]:
 r=RegularGridInterpolator((f[0]['lat'],f[0]['lon']),p.transpose(1,2,0),method=method)(s[['y','x']].values).T
 wet=(w>=lwc)&(cf>=.25)
 rain=r>=limit
 dry=~rain
 past=np.vstack([np.zeros(len(s),int),rain.cumsum(0)])
 gap=np.zeros_like(dry)
 gap[h-1:]=past[h:]==past[:-h]
 assert not (gap&rain).any()
 hit=gap&wet
 # all 31 cyclic alignments at fixed hour of day, excluding the original
 expected=(wet.reshape(31,24,-1).sum(0)[np.arange(744)%24]-wet)/30
 b=s.copy()
 b['rain_mm']=r.sum(0);b['rain_hours']=rain.sum(0);b['free_hours']=gap.sum(0)
 b['rain_gap']=longest(dry);b['wet_hours']=wet.sum(0)
 b['cloud_dose']=np.log1p((w*wet).sum(0))
 b['hit']=hit.sum(0);b['shifted']=(gap*expected).sum(0)
 b['excess']=b.hit-b.shifted
 b['gain']=b.rain_gap-longest(dry&~hit)
 b['dose']=np.log1p((hit*w).sum(0))
 b['frac']=b.hit/b.free_hours.replace(0,np.nan)
 b['ever']=b.hit>0
 assert (b.gain>=0).all() and (b.hit<=b.free_hours).all()
 b.to_csv('rain/local_'+name+'.csv',index=False)
 for scope,u in [('all',b),('strict',b[b.strict])]:
  for region,g in u.groupby('region'):
   rows.append([name,scope,region,len(g),g.ever.sum(),g.rain_mm.median(),g.rain_hours.median(),g.free_hours.sum(),g.hit.sum(),g.hit.sum()/g.free_hours.sum(),g.shifted.sum()/g.free_hours.sum(),g.hit.sum()/g.wet_hours.sum(),g.rain_gap.median(),g.gain.median(),(g.gain>0).mean(),g.gain.mean()])
out=pd.DataFrame(rows,columns='scenario scope region n ever median_mm median_rain_hours eligible hits fraction shifted share_of_wet median_gap median_shortening any_shortening mean_shortening'.split())
out.to_csv('rain/weather.csv',index=False)
print(out.round(4).to_string(index=False))
