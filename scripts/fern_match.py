"""Spatially held-out prediction of recorded filmy ferns, not occupancy."""
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path
Path('results/matched').mkdir(exist_ok=True,parents=True)
d=pd.read_csv('points.csv.gz')
s=pd.read_csv('sites.csv')
with np.load('july.npz') as f:
 for k in ['vpd','sub','solar']:s[k]=f[k].mean(0)
d=d.merge(s,on=['x','y'],validate='m:1')
d=d[d.z>=200].copy()
print('mountain records',d.groupby(['region','quality']).target.agg(['size','sum']))
climate=[]
for k in (1,4,12,15,17):
 key='bio'+str(k)
 with rio.open(key+'.tif') as src:
  rr,cc=rio.transform.rowcol(src.transform,d.x.values,d.y.values)
  d[key]=src.read(1,masked=True).filled(np.nan)[rr,cc]
 climate.append(key)
print('climate incomplete',d[climate].isna().any(axis=1).sum())
d=d.dropna(subset=climate)
with rio.open('Kyushu_20m.tif') as a:
 x,y=Transformer.from_crs(4326,a.crs,always_xy=True).transform(d.x.values,d.y.values)
 r,c=rio.transform.rowcol(a.transform,x,y)
 data=a.read()
 assert min(r)>=25 and min(c)>=25 and max(r)<a.height-25 and max(c)<a.width-25
 d['pixel']=data[0,r,c]*.01
 d['forest']=(data[2,r,c]==10).astype(float)
 d['views']=data[1,r,c]

 d['key20']=r*15000+c
 del data
q=d[(d.region=='Kyushu')&d.annual.notna()&(d.views>0)].copy()
w=pd.read_csv('phase/weather.csv.gz')
q=q.merge(w,left_on='key20',right_on='key',how='left',validate='m:1',suffixes=('','_scl'))
print('input',len(q),q.unit.nunique(),q.groupby('unit').target.max().sum())
assert q.unit.nunique()==832 and q.groupby('unit').target.max().sum()==203
assert (q.views==q['count']).all()
mu=pd.read_csv('cells.csv').set_index('cell').mean_pct
error=abs(q.raw*100-q.cell.map(mu)-q.pixel)
print('raw replay |pp|',error.describe())
assert error.max()<.021


import glob
with np.load('phase/context.npz') as a:
 times,hours,daily,den=[a[k] for k in ('times','hours','daily','den')]
R=100
rng=np.random.default_rng(4952)
priority=rng.random((3,len(times),R))
month=times.astype('datetime64[M]').astype(int)%12
target=q.groupby('key20').cell.first().astype(int).to_dict()
draw={}
# Shared random date priorities within each replicate preserve the coherent footprint.
for f in sorted(glob.glob('5????.npz')):
 with np.load(f) as src:
  keys=src['key']
  ids=np.array([i for i,k in enumerate(keys) if k in target and k not in draw],int)
  if not len(ids):continue
  idx=times.searchsorted(src['t'])
  scl=src['scl'][:,ids]
  for col,key in enumerate(keys[ids]):
   cell=target[key]
   good=(scl[:,col]>=2)&(scl[:,col]<=11)&(den[idx,cell]>=5)
   C=np.isin(scl[:,col],[8,9]).astype(float)-daily[idx,cell]
   lag=hours[idx,cell]
   masks=[good&(lag>=1)&(lag<=6),good&(lag>6),good]
   values=np.zeros((3,R));n=0
   for m in range(12):
    pos=[np.flatnonzero(k&(month[idx]==m)) for k in masks]
    size=min(map(len,pos))
    if not size:continue
    n+=size
    for j,ii in enumerate(pos):
     pick=np.argpartition(priority[j,idx[ii]],size-1,axis=0)[:size]
     values[j]+=C[ii[pick]].sum(0)
   assert n>0
   draw[key]=n,100*values/n
assert len(draw)==len(target)
print('matched count per pixel',np.percentile([x[0] for x in draw.values()],[0,10,50,90,100]))
g=q.groupby('unit')[['z','source','x','y','vpd','solar','sub','forest','views','annual','pixel']+climate].mean()
g['count']=np.log1p(q.groupby('unit').size());g['z2']=g.z**2
y=q.groupby('unit').target.max().to_numpy()
W=np.stack([draw[k][1] for k in q.key20])
V=np.stack([W[v].mean(0) for v in q.groupby('unit').indices.values()])
X=g[['z','z2','source','x','y','count','vpd','solar','sub','forest','views']+climate+['annual']].to_numpy()
groups=np.floor(g.x/.5)*1000+np.floor(g.y/.5)
folds=list(LeaveOneGroupOut().split(X,y,groups))
def score(feature):
 Z=np.column_stack([X,feature]);p=np.zeros(len(g))
 for i,j in folds:
  scale=StandardScaler().fit(Z[i])
  model=LogisticRegression(max_iter=1000).fit(scale.transform(Z[i]),y[i])
  p[j]=model.predict_proba(scale.transform(Z[j]))[:,1]
 return roc_auc_score(y,p),-np.log(np.clip(np.where(y,p,1-p),1e-15,1)).mean()
auc0,loss0=score(g.pixel)
assert abs(auc0-.72022994)<.0001
data=[]
for r in range(R):
 for j,k in enumerate(['first6','later','any']):
  auc,loss=score(V[:,j,r])
  data.append([r,k,auc,loss,100*(1-loss/loss0)])
df=pd.DataFrame(data,columns=['rep','subset','auc','loss','gain'])
df.to_csv('results/matched/draws.csv',index=False)
print(df.groupby('subset')[['auc','gain']].quantile([.025,.5,.975]))
for label in ['later','any']:
 a=df[df.subset=='first6'];b=df[df.subset==label]
 print(label,'versus first6',np.percentile(100*(1-b.loss.values/a.loss.values),[2.5,50,97.5]),(b.loss.values<a.loss.values).sum())
print('BEGINDRAWS')
print(df.to_csv(index=False,float_format='%.7g'))
print('ENDDRAWS')
