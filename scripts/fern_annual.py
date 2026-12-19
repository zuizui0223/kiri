"""Spatially held-out prediction of recorded filmy ferns, not occupancy."""
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path
Path('results/annual').mkdir(exist_ok=True,parents=True)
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
from scripts.fern_annualmet import times,daily,den,it,weights,rain,reg
import glob
q['dry6']+=q.pixel
q=q.join(reg,on='cell',validate='m:1')
sites=q.groupby('key20').cell.first().astype(int).to_dict()
features={}
for f in sorted(glob.glob('5????.npz')):
 with np.load(f) as src:
  keys=src['key']
  ix=[i for i,k in enumerate(keys) if k in sites and k not in features]
  if not ix:continue
  t=times.searchsorted(src['t'])
  for k,scl in zip(keys[ix],src['scl'][:,ix].T):
   c=sites[k]
   ok=(scl>=2)&(scl<=11)&(den[t,c]>=5)&(rain[it[t],c]<.1)
   risk=weights[it[t[ok]],c].astype(float)
   anomaly=100*(np.isin(scl[ok],[8,9]).astype(float)-daily[t[ok],c])
   assert np.isfinite(risk).any()
   anomaly=anomaly[np.isfinite(risk)];risk=risk[np.isfinite(risk)]
   features[k]=dict(riskLocal=np.mean(anomaly*risk),riskCov=np.mean(anomaly*(risk-risk.mean())),riskMean=risk.mean(),plain=anomaly.mean())
assert len(features)==len(sites)
q=q.join(pd.DataFrame.from_dict(features,orient='index'),on='key20',validate='m:1')
terms=list(next(iter(features.values())))+['dry6']
exposure=reg.columns.tolist()
assert np.isfinite(q[terms+exposure]).all().all()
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


 core=['excess10','net10']
 for k in core+['dry6','riskLocal']:
  add(k,[k]);add('plus_'+k,['pixel',k])
 add('pair',core)
 add('plus_pair',['pixel']+core)
 pairs.append(('plus_excess10','plus_pair'))
 add('d6_pair',['dry6']+core,'dry6')
 add('local_pair',['pixel']+core+['riskLocal'],'plus_pair')
 if name=='main':
  for k in ['total','high10','dryV','dryExcess10','dryHigh10','gross10','direct','dayNet','sixNet','bothNet','startNet','persistNet','nightNet','net_rate','adjNet','load_diff','placebo_scaled','riskCov','plain']:
   add(k,[k]);add('plus_'+k,['pixel',k])
  for tag in ['05','15']:
   add('pair'+tag,['excess'+tag,'net'+tag])
   add('plus_pair'+tag,['pixel','excess'+tag,'net'+tag])
  add('adjust',['pixel','excess10','cloudHours','dryHours','support'])
  add('adjust_net',['pixel','excess10','cloudHours','dryHours','support','net10'],'adjust')
  for k in ['bothNet','adjNet','direct','dayNet','startNet']:
   add('increment_'+k,['pixel','excess10',k],'plus_excess10')
  add('dry_pair',['dryExcess10','net10'])
  add('exposure',['pixel','riskMean','plain'])
  add('cov',['pixel','riskMean','plain','riskCov'],'exposure')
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
  out.append([name,width,len(g),y.sum(),m,ref,key,roc_auc_score(y,p0),roc_auc_score(y,p),gain,lo,hi,betas[key] if key not in ['pair','plus_pair','pair05','pair15','plus_pair05','plus_pair15','dry_pair','d6_pair'] else np.nan,(b<a).sum(),al,ah])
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
res=pd.DataFrame(out,columns='sample width cells positive blocks ref model auc0 auc gain lo hi beta improved_blocks dAUC_lo dAUC_hi'.split())
p=res.iloc[0]
assert abs(p.auc-.72022994)<.0001 and abs(p.gain-.92689207)<.01
res.to_csv('results/annual/test.csv',index=False)
pd.DataFrame(folds,columns='sample width ref model block n positive loss0 loss'.split()).to_csv('results/annual/folds.csv',index=False)
print('BEGINRESULTS')
print(res.to_csv(index=False,float_format='%.7g'))
print('ENDRESULTS')
