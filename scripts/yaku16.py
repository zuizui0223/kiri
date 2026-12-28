"""Frozen 500 m Kiri V1.6 vs EarthEnv. Only aggregate scores leave the runner."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from pyproj import Transformer
out=Path('out');out.mkdir(exist_ok=True)
q=np.load('lay16/layers.npz')
i,j=q['i'].astype(int),q['j'].astype(int)
C=['tas_jja','tas_djf','pr_jja','pr_djf','z']
D=pd.DataFrame({k:q[k] for k in C})
for k,name,band in [('total','500m_total_estimate',1),('equal','500m_equal_elevation_difference',1),('pm','hourly_500m',9),('warm','500m',1)]:
 with rio.open('v16f/kiri_slope_cloud_'+name+'.tif') as f:
  assert (f.height,f.width)==(4400,5000)
  D[k]=f.read(band,masked=True).astype('f4').filled(np.nan)[i,j]*1e-4
ee=np.array([np.load('ee/ee%d.npy'%m) for m in range(1,13)])
D['ee']=ee[4:10].mean(0)
D['year']=ee.mean(0)
D['season']=ee[5:8].mean(0)-ee[[11,0,1]].mean(0)
D['lat']=46-(i+.5)*.005;D['lon']=122+(j+.5)*.005
D['pixel']=i*5000+j
D['cell']=((2*i+1)*3//10)*10000+((2*j+1)*3//10)
D=D.dropna().set_index('pixel')
assert D.index.is_unique and D.ee.between(0,1).all() and D.total.between(0,1).all()
print('common cells',len(D))
S=pd.read_csv('st16/points.csv')
T=pd.read_csv('tax16/records.csv')
V=pd.read_csv('bio16/records.csv')
targets={k:(g,V[(V.cls==220)&~V.name.str.startswith('Stewartia',na=False)]) for k,g in S.groupby('species')}
for k in ('fern','lichen'):
 t=T[T.pair==k]
 targets[k]=(t[t.g==1],t[t.g==0])
def locations(d,strict=False):
 d=d[(d.unc.between(0,1000)&(d.unc>0)) if strict else (d.unc.isna()|d.unc.between(0,5000))].copy()
 d['pix']=np.floor((46-d.lat)*200).astype(int)*5000+np.floor((d.lon-122)*200).astype(int)
 v=d.sort_values(['unc','key']).drop_duplicates('pix')
 return D.loc[v.pix[v.pix.isin(D.index)]].drop_duplicates('cell')
K=['total','equal','pm']
models={'EE_total':['ee','total'],'EE_equal':['ee','equal'],'EE_pm':['ee','pm'],'C':[],'EE':['ee'],'total':['total'],'equal':['equal'],'pm':['pm'],'K':K,'both':['ee']+K,'EE3':['ee','year','season'],'no_total':['equal','pm'],'no_equal':['total','pm'],'no_pm':['total','equal'],'visible':['warm','equal','pm']}
proj=Transformer.from_crs(4326,'+proj=laea +lat_0=36 +lon_0=138 +datum=WGS84 +units=m',always_xy=True)
rows=[];counts=[];blockrows=[]
bg=D.sample(n=min(len(D),40000),random_state=160).drop_duplicates('cell')

import requests,concurrent.futures
def island(d):return d.lat.between(30.2,30.5)&d.lon.between(130.35,130.7)
a,b=targets['monadelpha']
raw=a[island(a)]
def lookup(k):
 try:
  d=requests.get('https://api.gbif.org/v1/occurrence/'+str(k),timeout=15).json()
  return str(d.get('species','unknown')),str(d.get('scientificName','unknown'))
 except Exception:return ('unavailable','unavailable')
with concurrent.futures.ThreadPoolExecutor(3) as pool:
 names=pd.DataFrame(list(pool.map(lookup,raw.key)),columns=['species','scientificName'])
names.value_counts().reset_index(name='n').to_csv(out/'names.csv',index=False)
p=locations(a);test=p[island(p)]
print(len(raw),len(test),len(locations(raw,True)),names.value_counts())
def outside(d):
 return (~d.lat.between(29.95,30.75))|(~d.lon.between(130.05,131))
train=p[outside(p)]
assert len(test)>1
r=[]
for label,pool in [('uniform',bg),('target',locations(b))]:
 n=pool[outside(pool)&~pool.cell.isin(p.cell)].iloc[:12000]
 z=D[island(D)&~D.cell.isin(p.cell)].sample(frac=1,random_state=160).drop_duplicates('cell')
 if label=='target':z=pool[island(pool)&~pool.cell.isin(p.cell)]
 if len(z)<3:continue
 d=pd.concat([train,n,test,z])
 assert d.cell.is_unique
 y=np.arange(len(train)+len(n))<len(train)
 for m,x in models.items():
  X=d[C+x].to_numpy(float);v=StandardScaler().fit(X[:len(y)]).transform(X);v=np.c_[v,v*v]
  f=LogisticRegression(C=.05,class_weight='balanced',max_iter=600).fit(v[:len(y)],y)
  pr=f.predict_proba(v[len(y):])[:,1]
  t=np.arange(len(pr))<len(test)
  r.append(dict(background=label,model=m,raw=len(raw),test=len(test),precise=len(locations(raw,True)),train=len(train),bg_train=len(n),bg_test=len(z),auc=roc_auc_score(t,pr),loss=-.5*(np.log(pr[t]).mean()+np.log1p(-pr[~t]).mean())))
pd.DataFrame(r).to_csv(out/'yakushima.csv',index=False)
