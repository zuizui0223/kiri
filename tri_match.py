import numpy as np,pandas as pd,glob,os
os.makedirs('out',exist_ok=True)
d=pd.read_csv('out/obs.csv.gz',parse_dates=['utc']).reset_index(drop=True)
paths={os.path.basename(p)[:10]:p for p in glob.glob('env/**/*.npz',recursive=True)}
assert len(paths)==1464,len(paths)
d=d[d.utc.dt.strftime('%Y%m%d%H').isin(paths)].copy().reset_index(drop=True)
from scipy.spatial import cKDTree
with np.load(next(iter(paths.values()))) as grid:
 tree=cKDTree(np.c_[grid['y'],grid['x']])
 dist,d['ix']=tree.query(d[['lat','lon']].values)
 assert dist.max()<.18
for t,g in d.groupby('utc'):
 with np.load(paths[t.strftime('%Y%m%d%H')]) as p:
  v=p['data'][:,g.ix.to_numpy()]
  d.loc[g.index,['T','Td','u','v','blh','ps','lcc','T975','gp']]=v.T
d['angle']=np.rint(np.degrees(np.arctan2(d.v,d.u))).astype(int)%360
d=d.merge(pd.read_csv('sites/terrain.csv.gz'),on=['station','angle'],validate='many_to_one',how='left')
print('missing terrain',d[d.z.isna()].station.unique())
if False:d=d.dropna(subset=['z']).copy()
assert d[['T','Td','lcc','bowl','rise','sea']].notna().all().all()
d['speed']=np.hypot(d.u,d.v)
d['dep']=d['T']-d.Td
d['inv']=np.where((d.ps>97500)&(d.gp/9.80665>d.z),d.T975-d['T'],np.nan)
t=d.utc+pd.to_timedelta(np.rint(d.lon/15),unit='h')
d['hour']=t.dt.hour
d['month']=t.dt.month
d['period']=np.where(d.hour.between(6,17),'day','night')
d['humid']=(d.dep<=2)&(d.lcc>=.5)
d['valley']=(d.speed<=3)&(d.bowl>=10)&((d.inv>0)|(d.blh<=200))&(d.hour<=9)
d['marine']=(d.speed>=2)&(d.sea>=.5)
d['mountain']=(d.speed>=2)&(d.rise>=30)
d['formation']=d.humid&(d.valley|d.marine|d.mountain)

d.to_csv('out/tri.csv.gz',index=False)
print('MATCHED',d.station.nunique(),len(d))