"""Spatially held-out prediction of recorded filmy ferns, not occupancy."""
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path
Path('results/fern_s2').mkdir(exist_ok=True,parents=True)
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
 for b in [5,25]:
  def local(i,j):
   q=data[0,i-b:i+b+1,j-b:j+b+1]
   v=q[q!=-32768]
   return v.mean()*.01 if len(v)>=q.size*.25 else np.nan
  d['avg'+str(b)]=[local(i,j) for i,j in zip(r,c)]
 del data
d=d[d.views>0].copy()
print('masked',d.groupby(['region','period']).target.agg(['size','sum']))
out=[];folds=[]
def compare(g,name,width,extra):
 keys=['z','z2','source','x','y','count','vpd','solar','sub','forest','views']+climate
 groups=(np.floor(g.x/width)*1000+np.floor(g.y/width)).astype(int).values
 y=g.target.to_numpy()
 m=len(np.unique(groups))
 print(name,width,len(g),y.sum(),m)
 if m<4 or y.sum()<10 or min(np.bincount(y))<5:return
 predictions={};betas={}
 models={'base':keys}
 if name!='all_land':models['MCI']=keys+['annual']
 for term in extra:
  models[term]=keys+[term]
  if name!='all_land':models['MCI+'+term]=keys+['annual',term]
 if 'avg25' in extra:models['joint']=keys+['annual','avg25','pixel']
 for key,cols in models.items():
  X=g[cols].values
  p=np.zeros(len(g));coef=[]
  for i,j in LeaveOneGroupOut().split(X,y,groups):
   if len(np.unique(y[i]))<2:return
   scale=StandardScaler().fit(X[i])
   fit=LogisticRegression(max_iter=1000).fit(scale.transform(X[i]),y[i])
   p[j]=fit.predict_proba(scale.transform(X[j]))[:,1]
   coef.append(fit.coef_[0,-1])
  predictions[key]=p;betas[key]=np.median(coef)
 ix=np.unique(groups,return_inverse=True)[1].ravel()
 weights=np.random.default_rng(1926).multinomial(m,np.ones(m)/m,5000)
 def loss(p):return np.bincount(ix,weights=-np.log(np.clip(np.where(y,p,1-p),1e-15,1)))
 for key,p in predictions.items():
  if key=='base':continue
  ref='MCI+avg25' if key=='joint' else ('MCI' if '+' in key else 'base')
  p0=predictions[ref];a,b=loss(p0),loss(p)
  gain=100*(1-b.sum()/a.sum())
  lo,hi=np.percentile(100*(1-weights@b/(weights@a)),[2.5,97.5])
  out.append([name,width,len(g),y.sum(),m,ref,key,roc_auc_score(y,p0),roc_auc_score(y,p),gain,lo,hi,betas[key],(b<a).sum()])
  for k,(u,v) in enumerate(zip(a,b)):folds.append([name,width,key,k,(ix==k).sum(),y[ix==k].sum(),u,v])
def panel(d,name,other=False,smooth=False):
 if name!='all_land':d=d[d.annual.notna()]
 if smooth:d=d.dropna(subset=['avg5','avg25'])
 label=d.groupby('unit').target.max()
 if other:d=d[d.target==0]
 g=d.groupby('unit')[['z','source','x','y','vpd','solar','sub','forest','views','annual','pixel','avg5','avg25']+climate].mean()
 g['target']=label;g['count']=np.log1p(d.groupby('unit').size());g['z2']=g.z**2
 for width in [.5,.2]:
  compare(g,name,width,['pixel','avg5','avg25'] if smooth else ['pixel'])
q=d[d.region=='Kyushu']
panel(q,'main')
panel(q,'all_land')
panel(q,'common',smooth=True)
panel(q,'other_only',True,True)
panel(q[q.forest==1],'forest')
panel(q[q.year<=2010],'historical')
panel(q[q.year>2010],'recent')
panel(d[d.region=='Yakushima'],'island')
res=pd.DataFrame(out,columns='sample width cells positive blocks ref model auc0 auc gain lo hi beta improved_blocks'.split())
assert len(res)
res.to_csv('results/fern_s2/test.csv',index=False)
pd.DataFrame(folds,columns='sample width model block n positive loss0 loss'.split()).to_csv('results/fern_s2/folds.csv',index=False)
print(res[(res.width==.5)|((res.model=='MCI+pixel'))].round(5).to_string(index=False))

print('BEGINRESULTS')
print(res.to_csv(index=False,float_format='%.8g'))
print('ENDRESULTS')
