import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
hist=hist[(hist.END>=19400101)&(hist.BEGIN<=20250131)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
from scipy.spatial import cKDTree
prior=pd.concat([pd.read_csv('old/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']]).drop_duplicates('key')
assert len(prior)==6196
seen=pd.read_csv('last/baseline.csv',dtype={'key':str})
prior=pd.concat([prior,seen[seen.yr.isin([1974,2021])]]).drop_duplicates('key')
prior=pd.concat([prior,pd.read_csv('previous/baseline.csv',dtype={'key':str})]).drop_duplicates('key')
prior[['key','x','y']].to_csv('prior.csv',index=False)
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
d=hist[hist.z.between(300,6000)&hist.y.between(-65,70)&hist.x.between(-179,179)&~hist.key.isin(prior.key)].copy()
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
import xml.etree.ElementTree as et,re
def inventory(yr):
 keys=[]
 params={'list-type':'2','prefix':str(yr)+'/'}
 while True:
  rsp=r.get('https://noaa-global-hourly-pds.s3.amazonaws.com/',params=params,timeout=50)
  rsp.raise_for_status()
  root=et.fromstring(rsp.content)
  for entry in root.findall('{*}Contents'):
   if int(entry.findtext('{*}Size'))>=30000:keys.append(entry.findtext('{*}Key').split('/')[-1].split('.')[0])
  tok=root.findtext('{*}NextContinuationToken')
  if not tok:break
  params['continuation-token']=tok
 a=d[d.key.isin(keys)&(~d.key.str.startswith('999999'))].copy()
 a['yr']=yr
 a['near']=cKDTree(xyz(a)).query_ball_point(xyz(a),150/6371,return_length=True)
 a=a[a.near>=2]
 print('YEAR',yr,len(keys),len(a),(a.z>=300).sum(),(a.z>=500).sum(),flush=True)
 return a
with cf.ThreadPoolExecutor(4) as ex:
 pool=list(ex.map(inventory,[*range(1950,2025,2)]))
d=pd.concat(pool)
print(d.groupby('yr').size())
def triple_count(group):
 adjacency=cKDTree(xyz(group)).sparse_distance_matrix(cKDTree(xyz(group)),2*np.sin(125/12742),output_type='coo_matrix').tocsr()
 adjacency.data[:]=1
 adjacency.setdiag(0)
 return round((adjacency@adjacency@adjacency).diagonal().sum()/6)
year=max(d.yr.unique(),key=lambda year:(triple_count(d[d.yr==year]),sum(d.yr==year),-year))
print('SELECTED',year)
d[d.yr==year].to_csv('baseline.csv',index=False)
