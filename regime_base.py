import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
hist=hist[(hist.END>=19851201)&(hist.BEGIN<=20230201)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
from scipy.spatial import cKDTree
prior=pd.concat([pd.read_csv('old/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']]).drop_duplicates('key')
assert len(prior)==4596
prior[['key','x','y']].to_csv('prior.csv',index=False)
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
d=hist[hist.z.between(150,6000)&hist.y.between(-65,70)&hist.x.between(-179,179)&~hist.key.isin(prior.key)].copy()
d['sep']=12742*np.arcsin(cKDTree(xyz(prior)).query(xyz(d))[0]/2)
d=d[d.sep>10].sort_values(['z','key'],ascending=[False,True]).drop_duplicates(['x','y']).drop_duplicates('key')
d=d.iloc[[i for i,nb in enumerate(cKDTree(xyz(d)).query_ball_tree(cKDTree(xyz(d)),5/6371)) if i==min(nb)]]
d=d[['key','x','y','z','name','CTRY','sep','BEGIN','END']].copy()
print('INVENTORY',len(prior),len(d),d.sep.min())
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
d=d.dropna(subset=['cif_day']).copy()
pool=[]
for yr in [2023,2018,2014,2010,2006,2002,1998,1994,1990,1984]:
 a=d[(d.BEGIN<=yr*10000+201)&(d.END>=(yr+1)*10000+1201)].copy()
 if len(a)<3:continue
 a['yr']=yr
 a['near']=cKDTree(xyz(a)).query_ball_point(xyz(a),125/6371,return_length=True)
 pool.append(a)
d=pd.concat(pool).sort_values(['near','yr'],ascending=False).drop_duplicates('key')
d=d[d.near>=3].sort_values(['z','key'],ascending=[False,True])
print('POOL',len(d),d.groupby('yr').size())
d=d.groupby('CTRY').head(240).head(1600).sort_values('key').reset_index(drop=True)
d['area']=np.arange(len(d))%12
print('SELECT',len(d),d.strict.sum(),d.groupby('CTRY').size().nlargest(30))
d.to_csv('baseline.csv',index=False)
