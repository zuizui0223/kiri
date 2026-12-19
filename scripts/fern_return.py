"""Spatially held-out prediction of recorded filmy ferns, not occupancy."""
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path
Path('results/return').mkdir(exist_ok=True,parents=True)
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


np.save('grid.npy',np.unique(q.cell).astype(int))
from scripts.fern_atmreturn import times,den,daily,cv,wet,V,C,it,H
import glob
q['dry6']+=q.pixel
sites=q.groupby('key20').cell.first().astype(int).to_dict()
load=cv[it-1]-cv[it-13]
eligible=(V[it-1]>=.5)&(wet[it+5]==wet[it-13])&(C[it-1]<=.25)
masks={'high':eligible&(load>=6),'lower':eligible&(load<6),'loose':eligible&(load>=3),'strict':eligible&(load>=9),
 'dryload':(wet[it+5]==wet[it-13])&(load>=6)&(V[it-1]>=.5)}
delta=V[it-1]-V[it]
humid=(H[it]-H[it-1])>=5
end=np.min(np.stack([V[it+i] for i in range(6)]),0)<.5
continuous={'v1':delta,'v3':V[it-1]-V[it+2],'h1':H[it]-H[it-1],'h3':H[it+2]-H[it-1]}
features={}
for f in sorted(glob.glob('5????.npz')):
 with np.load(f) as src:
  keys=src['key']
  ix=[i for i,k in enumerate(keys) if k in sites and k not in features]
  if not ix:continue
  t=times.searchsorted(src['t'])
  for k,scl in zip(keys[ix],src['scl'][:,ix].T):
   c=sites[k]
   valid=(scl>=2)&(scl<=11)&(den[t,c]>=5)
   diff=(np.isin(scl,[8,9]).astype(float)-daily[t,c])*100
   rec={'day':diff[valid].mean()}
   for name,m in masks.items():
    ok=valid&m[t,c]
    n=ok.sum()
    rec['N'+name]=n
    rec[name]=diff[ok].mean() if n else np.nan
    if name=='high':
     for key,values in continuous.items():
      w=values[t[ok],c]
      rec[key]=np.mean(diff[ok]*(w-w.mean())) if n else np.nan
      rec['base_'+key]=w.mean() if n else np.nan
     for key,weight in [('drop',delta>=.2),('rh',humid),('stop',end),('joint',(delta>=.2)&humid&end)]:
      rec[key]=(diff[ok]*weight[t[ok],c]).mean() if n else np.nan
      rec['base_'+key]=weight[t[ok],c].mean() if n else np.nan
   features[k]=rec
assert len(features)==len(sites)
q=q.join(pd.DataFrame.from_dict(features,orient='index'),on='key20',validate='m:1')
print('eligible quantiles',q[['Nhigh','Nlower','Nloose','Nstrict','Ndryload']].quantile([0,.1,.5,.9,1]).to_string())
print('threshold counts', (q[['drop','rh','stop','joint']]!=0).sum().to_dict())
primary=['high',*continuous]
terms=list(next(iter(features.values())))+['dry6']
exposure=[]
print('missing',q[primary].isna().sum().to_dict())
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

 for k in primary+['dry6','dryload']:
  add(k,[k])
  add('plus_'+k,['pixel',k])
 if name=='main':
  for k in ['lower','loose','strict','day']:add(k,[k])
  for k in primary:
   add('d6_'+k,['dry6',k],'dry6')
   if k!='high':
    add('exposure_'+k,['pixel','high','base_'+k])
    if 'exposure_'+k in models:add('local_'+k,['pixel','high','base_'+k,k],'exposure_'+k)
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
  out.append([name,width,len(g),y.sum(),m,ref,key,roc_auc_score(y,p0),roc_auc_score(y,p),gain,lo,hi,betas[key] if key not in ['bands','plus_bands'] else np.nan,(b<a).sum(),al,ah])
  for k,(u,v) in enumerate(zip(a,b)):folds.append([name,width,ref,key,k,(ix==k).sum(),y[ix==k].sum(),u,v])

def panel(d,name,other=False):
 label=d.groupby('unit').target.max()
 if other:d=d[d.target==0]
 g=d.groupby('unit')[['z','source','x','y','vpd','solar','sub','forest','views','annual','pixel']+terms+climate+exposure].mean()
 g['target']=label;g['count']=np.log1p(d.groupby('unit').size());g['z2']=g.z**2
 for width in ([.5,.2] if name in ['main','repeat5'] else [.5]):compare(g,name,width)
panel(q,'main')
if (q.Nhigh>=20).sum()>500:panel(q[q.Nhigh>=20],'min20')
panel(q,'other_only',True)
panel(q[q.forest==1],'forest')
panel(q[q.year<=2010],'historical')
panel(q[q.year>2010],'recent')
res=pd.DataFrame(out,columns='sample width cells positive blocks ref model auc0 auc gain lo hi beta improved_blocks dAUC_lo dAUC_hi'.split())
p=res.iloc[0]
assert abs(p.auc-.72022994)<.0001 and abs(p.gain-.92689207)<.01
res.to_csv('results/return/test.csv',index=False)
pd.DataFrame(folds,columns='sample width ref model block n positive loss0 loss'.split()).to_csv('results/return/folds.csv',index=False)
print('BEGINRESULTS')
print(res.to_csv(index=False,float_format='%.7g'))
print('ENDRESULTS')
