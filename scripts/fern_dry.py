"""Spatially held-out prediction of recorded filmy ferns, not occupancy."""
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path
Path('results/dry').mkdir(exist_ok=True,parents=True)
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
w=pd.read_csv('dry/weather.csv.gz')
q=q.merge(w,left_on='key20',right_on='key',how='left',validate='m:1',suffixes=('','_scl'))
print('input',len(q),q.unit.nunique(),q.groupby('unit').target.max().sum())
assert q.unit.nunique()==832 and q.groupby('unit').target.max().sum()==203
assert (q.views==q['count']).all()
mu=pd.read_csv('cells.csv').set_index('cell').mean_pct
error=abs(q.raw*100-q.cell.map(mu)-q.pixel)
print('raw replay |pp|',error.describe())
assert error.max()<.021

primary=['highV','bright','norain','lasting']
exposure=['meanV','meanS','norain_share','dry_share','run_mean']
q=q.merge(pd.read_csv('dry/exposure.csv'),on='cell',validate='m:1')
terms=[k[2:] for k in q if k.startswith('n_')]
for k in terms:
 if k.startswith('daily'):q[k]*=100
 elif k!='regional':q[k]+=q.pixel
print('coverage')
cover=q[['n_'+k for k in terms]+['count','qV','qS']].quantile([0,.1,.5,.9,1]).T
print(cover.to_string())
cover.to_csv('results/dry/coverage.csv')
assert q[primary].notna().all().all()
out=[];folds=[]
def compare(g,name,width):
 keys=['z','z2','source','x','y','count','vpd','solar','sub','forest','views']+climate+['annual']
 groups=(np.floor(g.x/width)*1000+np.floor(g.y/width)).astype(int).values
 y=g.target.to_numpy()
 m=len(np.unique(groups))
 print(name,width,len(g),y.sum(),m)
 predictions={};betas={}
 models={'MCI':keys,'pixel':keys+['pixel']}
 pairs=[('MCI','pixel')]
 def add(k,more,ref='pixel'):
  if not np.isfinite(g[more].to_numpy()).all():return
  models[k]=keys+more
  pairs.append((ref,k))
 for k in primary+['dry24','repeat']:
  add(k,[k])
  add('plus_'+k,['pixel',k])
 add('combined',primary)
 add('plus_all',['pixel']+primary)
 if name=='main':
  for k in ['dry6','dry72','V1','S600','both','dryshade','run3','again','daily']:
   add(k,[k])
  for k in primary:
   shift='shift_'+k
   add(shift,[shift])
   if shift in models:pairs.append((shift,k))
   if 'daily' in models:add('daily_'+k,['daily_'+k],'daily')
  add('duration_base',['pixel','dry24','regional'])
  add('duration_full',['pixel','dry24','regional','lasting'],'duration_base')
  add('clim',['pixel']+exposure)
  for k in primary:add('clim_'+k,['pixel']+exposure+[k],'clim')
  add('clim_all',['pixel']+exposure+primary,'clim')
 if name=='repeat5':
  add('conditional',['again'])
  add('plus_conditional',['pixel','again'])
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
 def auc_replicates(p):
  diff=p[y==1,None]-p[None,y==0]
  pair=ix[y==1,None]*m+ix[None,y==0]
  mat=np.bincount(pair.ravel(),weights=((diff>0)+.5*(diff==0)).ravel(),minlength=m*m).reshape(m,m)
  denom=(weights@np.bincount(ix[y==1],minlength=m))*(weights@np.bincount(ix[y==0],minlength=m))
  return np.sum((weights@mat)*weights,axis=1)/np.where(denom==0,np.nan,denom)
 aucs={k:auc_replicates(p) for k,p in predictions.items()}
 for ref,key in pairs:
  p=predictions[key]
  p0=predictions[ref];a,b=loss(p0),loss(p)
  gain=100*(1-b.sum()/a.sum())
  lo,hi=np.percentile(100*(1-weights@b/(weights@a)),[2.5,97.5])
  al,ah=np.nanpercentile(aucs[key]-aucs[ref],[2.5,97.5])
  out.append([name,width,len(g),y.sum(),m,ref,key,roc_auc_score(y,p0),roc_auc_score(y,p),gain,lo,hi,betas[key] if key not in ['combined','plus_all','clim_all'] else np.nan,(b<a).sum(),al,ah])
  for k,(u,v) in enumerate(zip(a,b)):folds.append([name,width,ref,key,k,(ix==k).sum(),y[ix==k].sum(),u,v])

def panel(d,name,other=False):
 label=d.groupby('unit').target.max()
 if other:d=d[d.target==0]
 g=d.groupby('unit')[['z','source','x','y','vpd','solar','sub','forest','views','annual','pixel']+terms+climate+exposure].mean()
 g['target']=label;g['count']=np.log1p(d.groupby('unit').size());g['z2']=g.z**2
 for width in ([.5,.2] if name in ['main','repeat5'] else [.5]):compare(g,name,width)
panel(q,'main')
panel(q,'other_only',True)
panel(q[q.forest==1],'forest')
panel(q[q.year<=2010],'historical')
panel(q[q.year>2010],'recent')
sub=q[(q.n_again>=5)&(q.n_repeat>=10)]
if sub.unit.nunique()>=100:panel(sub,'repeat5')
res=pd.DataFrame(out,columns='sample width cells positive blocks ref model auc0 auc gain lo hi beta improved_blocks dAUC_lo dAUC_hi'.split())
p=res.iloc[0]
assert abs(p.auc-.72022994)<.0001 and abs(p.gain-.92689207)<.01
res.to_csv('results/dry/test.csv',index=False)
pd.DataFrame(folds,columns='sample width ref model block n positive loss0 loss'.split()).to_csv('results/dry/folds.csv',index=False)
print('BEGINRESULTS')
print(res.to_csv(index=False,float_format='%.7g'))
print('ENDRESULTS')
