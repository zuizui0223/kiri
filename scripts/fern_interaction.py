"""Spatially held-out prediction of recorded filmy ferns, not occupancy."""
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path
Path('results/interaction').mkdir(exist_ok=True,parents=True)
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



reg=pd.read_csv('previous/cell_year.csv').groupby('cell').mean()
terms=[]
exposure=['excess10','dryExcess10','total','excess05','excess15']
q=q.join(reg[exposure],on='cell',validate='m:1')
assert np.isfinite(q[exposure]).all().all()
out=[];folds=[]
def fit(X,y,w=None):
 return LogisticRegression(max_iter=1000).fit(X,y,sample_weight=w)

def design(X,i,flex):
 Z=StandardScaler().fit(X[i]).transform(X)
 c,d=Z[:,-2:].T
 if flex:
  z=Z[:,0]
  Z=np.column_stack([Z,c*c,d*d,c*z,d*z])
 return np.column_stack([Z,c*d])

def compare(g,name,width):
 keys=['z','z2','source','x','y','count','vpd','solar','sub','forest','views']+climate+['annual']
 groups=(np.floor(g.x/width)*1000+np.floor(g.y/width)).astype(int).values
 y=g.target.to_numpy()
 m=len(np.unique(groups))
 print(name,width,len(g),y.sum(),m)

 loads=exposure if name=='main' and width==.5 else ['excess10','total']
 for load in loads:
  X=g[keys+['pixel',load]].to_numpy()
  flex=name=='flex'
  p=np.zeros(len(g));p0=p.copy();sign=[]
  for i,j in LeaveOneGroupOut().split(X,y,groups):
   Z=design(X,i,flex)
   f=fit(Z[i],y[i])
   sign.append(f.coef_[0,-1])
   p[j]=f.predict_proba(Z[j])[:,1]
   p0[j]=fit(Z[i,:-1],y[i]).predict_proba(Z[j,:-1])[:,1]
   def loss_sum(v):return -np.log(np.where(y[j],v[j],1-v[j]).clip(1e-15)).sum()
   folds.append([name,width,load,groups[j[0]],len(j),y[j].sum(),loss_sum(p0),loss_sum(p),sign[-1]])
  if name=='main' and width==.5 and load=='excess10':
   assert abs(roc_auc_score(y,p0)-.7277327)<.0001
  ix=np.unique(groups,return_inverse=True)[1].ravel()
  weights=np.random.default_rng(1926).multinomial(m,np.ones(m)/m,5000)
  def loss(p):return np.bincount(ix,weights=-np.log(np.clip(np.where(y,p,1-p),1e-15,1)))
  def auc_replicates(p):
   diff=p[y==1,None]-p[None,y==0]
   pair=ix[y==1,None]*m+ix[None,y==0]
   mat=np.bincount(pair.ravel(),weights=((diff>0)+.5*(diff==0)).ravel(),minlength=m*m).reshape(m,m)
   denom=(weights@np.bincount(ix[y==1],minlength=m))*(weights@np.bincount(ix[y==0],minlength=m))
   return np.sum((weights@mat)*weights,axis=1)/np.where(denom==0,np.nan,denom)
  a,b=loss(p0),loss(p)
  gain=100*(1-b.sum()/a.sum())
  lo,hi=np.percentile(100*(1-weights@b/(weights@a)),[2.5,97.5])
  al,ah=np.nanpercentile(auc_replicates(p)-auc_replicates(p0),[2.5,97.5])
  Z=design(X,slice(None),flex)
  l,h=np.quantile(X[:,-1],[.25,.75])
  dl,dh=([l,h]-X[:,-1].mean())/X[:,-1].std()
  # Cloud log odds slopes at fixed sample quartiles, holding other z scores at zero
  def slopes(f):
   co=f.coef_[0]
   c=co[len(keys)];t=co[-1]
   return t,c+t*dl,c+t*dh,t*(dh-dl)
  point=slopes(fit(Z,y))
  runs=1999 if name=='main' and load in ['excess10','total'] and width==.5 else 499
  boot=[slopes(fit(Z,y,w[ix])) for w in weights[:runs] if np.all(np.bincount(y.astype(int),weights=w[ix],minlength=2)>0)]
  ci=np.percentile(boot,[2.5,97.5],axis=0)
  stats=np.vstack([point,ci]).T.flatten()
  out.append([name,width,load,len(g),y.sum(),m,X[:,-2].std(),l,h,*stats,len(boot),sum(t>0 for t in sign),roc_auc_score(y,p0),roc_auc_score(y,p),gain,lo,hi,(b<a).sum(),al,ah])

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

panel(q,'flex')
cols='sample width load cells positive blocks pixelSD q25 q75'.split()
cols+=[s+k for s in ['interaction','low','high','difference'] for k in ['','_lo','_hi']]
cols+='refits positive_fits auc0 auc gain lo hi wins dAUC_lo dAUC_hi'.split()
res=pd.DataFrame(out,columns=cols)
res.to_csv('results/interaction/test.csv',index=False)
pd.DataFrame(folds,columns='sample width load block n positive loss0 loss beta'.split()).to_csv('results/interaction/folds.csv',index=False)
print('BEGINRESULTS')
print(res.to_csv(index=False,float_format='%.7g'))
print('ENDRESULTS')
