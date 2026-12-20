import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
hist=hist[(hist.CTRY=='JA')&(hist.END>=19800101)&(hist.BEGIN<20250101)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
prior=pd.read_csv('results/rank_exclusions.csv',dtype={'key':str})
assert len(prior)==1541
prev=pd.read_csv('old/baseline.csv',dtype={'key':str})
prior=pd.concat([prior,prev]).drop_duplicates('key')
print('excluded',len(prior))
prior[['key','x','y']].to_csv('prior.csv',index=False)
hist=hist.dropna(subset=['x','y','z'])
hist=hist[hist.y.between(24,46)&hist.x.between(122,147)&hist.z.between(-5,4000)]
def dist(q):
 return np.min([np.hypot((hist.x-b.x)*111*np.cos(np.radians(b.y)),(hist.y-b.y)*111) for b in q[q.y.between(22,49)&q.x.between(119,150)].itertuples()],axis=0)
used=pd.concat([pd.read_csv(p,dtype={'key':str}) for pattern in ['range_points','new_sat','persist_points','rank_points'] for p in glob.glob('results/'+pattern+'_*.csv')]).drop_duplicates('key')
hist['prior']=hist.key.isin(prior.key)|(dist(prior)<=10)
hist['scored']=hist.key.isin(used.key)|(dist(used)<=10)
hist['area']=np.select([hist.y>=41.4,hist.y>=37,hist.x>=139,hist.x>=136,hist.x>=132,hist.y>=30],['Hokkaido','North','East','Central','West','Kyushu'],'Islands')
d=hist[['area','key','x','y','z','name','BEGIN','END','prior','scored']].copy()
print('INVENTORY',d.groupby(['prior','scored']).size())
print('FILES',[p for p in glob.glob('results/*') if 'jp' in p.lower() or 'station' in p.lower()])
from pathlib import Path
from scripts.mci_pilot import load_climatology,point_layers
files=sorted(glob.glob('acc/**/*npz',recursive=True))
print(files)
with np.load(files[0]) as f:print(f.files,[(k,f[k].shape) for k in f.files if k!='meta'])
for f in files:
 p=Path(f)
 print(p.name)
 if p.parent!=Path('acc'):p.rename('acc/'+p.name)
cl=load_climatology('acc')
v=point_layers(cl,*[d[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','cif_night','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)
print(d.groupby('area').strict.agg(['sum','size']))
d=d.drop_duplicates('key');assert d.key.is_unique
print('FRESH')
print(d[~d.scored].dropna(subset=['cif_day']).iloc[:,:10].to_csv(index=False))
print('ENDFRESH')
d.to_csv('baseline.csv',index=False)
