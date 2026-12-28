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
for tax,(a,b) in targets.items():
 pos=locations(a)
 neg=locations(b)
 print(tax,len(pos),len(neg),len(locations(a,True)))
 for setting in ['main','target','100km','precise','trees','shift']:
  p=locations(a,True) if setting=='precise' else pos
  n=neg if setting=='target' else bg
  n=n[~n.cell.isin(pos.cell)].iloc[:12000]
  data=pd.concat([p,n],ignore_index=True)
  assert data.cell.is_unique
  y=np.arange(len(data))<len(p)
  x1,x2=proj.transform(data.lon.values,data.lat.values)
  side=100000 if setting=='100km' else 50000
  def coord(x):return np.floor(x/side+(.5 if setting=='shift' else 0)).astype(int)
  u,v=coord(x1),coord(x2)
  blocks=u*10000+v
  folds=(u+2*v)%5
  cnt=np.bincount(folds[y],minlength=5)
  counts.append(dict(taxon=tax,setting=setting,n=len(p),background=len(n),blocks=len(set(blocks[y])),min_fold=cnt.min(),known=len(locations(a,True))))
  if len(p)<20 or cnt.min()<2 or np.bincount(folds[~y],minlength=5).min()<2:continue
  table={};within={};preds={}
  groups=[np.flatnonzero(blocks==k) for k in np.unique(blocks[y])]
  groups=[g for g in groups if (~y[g]).sum()>=3]
  for model,extra in models.items():
   if setting!='main' and model not in ['C','EE','K','both','EE3']:continue
   X=data[C+extra].to_numpy(float)
   pred=np.empty(len(y));auc=[];loss=[]
   for f in range(5):
    test=folds==f;train=~test
    if setting=='trees':
     clf=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=7,l2_regularization=4,learning_rate=.06,early_stopping=False,class_weight='balanced',random_state=160)
     clf.fit(X[train],y[train]);pr=clf.predict_proba(X[test])[:,1]
    else:
     sc=StandardScaler().fit(X[train])
     z=sc.transform(X);z=np.c_[z,z*z]
     clf=LogisticRegression(C=.05,class_weight='balanced',max_iter=600)
     clf.fit(z[train],y[train]);pr=clf.predict_proba(z[test])[:,1]
    pred[test]=pr
    t=y[test];auc.append(roc_auc_score(t,pr))
    pr=np.clip(pr,1e-10,1-1e-10)
    loss.append(-.5*(np.log(pr[t]).mean()+np.log1p(-pr[~t]).mean()))
   def local(g):
    r=pred[g];t=y[g];return ((r[t,None]>r[~t]).mean()+.5*(r[t,None]==r[~t]).mean())
   within[model]=np.array([local(g) for g in groups])
   preds[model]=pred
   table[model]=np.array([auc,loss])
  if not groups:continue
  # Use identical block resamples for both models and recompute fold AUC.
  ci={}
  if setting=='main':
   scores={k:[] for k in ['EE','K','both','EE_total','EE_equal','EE_pm']}
   rng=np.random.default_rng(16028)
   for f in range(5):
    ids=np.flatnonzero(folds==f)
    _,u=np.unique(blocks[ids],return_inverse=True)
    nb=u.max()+1
    w=rng.multinomial(nb,np.ones(nb)/nb,size=2400)
    valid=(w[:,np.unique(u[y[ids]])].sum(1)>0)&(w[:,np.unique(u[~y[ids]])].sum(1)>0)
    w=w[valid][:2000]
    assert len(w)==2000
    for k in scores:
     p0=preds[k][ids]
     mat=np.zeros((nb,nb))
     for t in np.unique(u[y[ids]]):
      p1=np.sort(p0[y[ids]&(u==t)])
      p2=p0[~y[ids]]
      mat[t]=np.bincount(u[~y[ids]],weights=len(p1)-.5*(np.searchsorted(p1,p2)+np.searchsorted(p1,p2,side='right')),minlength=nb)
     num=((w@mat)*w).sum(1)
     den=(w@np.bincount(u[y[ids]],minlength=nb))*(w@np.bincount(u[~y[ids]],minlength=nb))
     assert np.isclose(mat.sum()/(y[ids].sum()*(~y[ids]).sum()),table[k][0,f])
     scores[k].append(num/den)
   for k in scores:
    ci[k]=np.quantile(np.mean(np.array(scores[k])-np.array(scores['EE']),axis=0),[.025,.975])
  for m,(auc,loss) in table.items():
   d=within[m]-within['EE']
   lo,hi=np.quantile(np.random.default_rng(16).choice(d,(5000,len(d))).mean(1),[.025,.975])
   rows.append(dict(auc_lo=ci.get(m,[np.nan,np.nan])[0],auc_hi=ci.get(m,[np.nan,np.nan])[1],taxon=tax,setting=setting,model=m,n=len(p),nblocks=len(d),auc=auc.mean(),logloss=loss.mean(),delta_auc=(auc-table['EE'][0]).mean(),delta_loss=(loss-table['EE'][1]).mean(),wins=(auc>table['EE'][0]).sum(),local=within[m].mean(),delta_local=d.mean(),lo=lo,hi=hi))
   for f in range(5):blockrows.append(dict(taxon=tax,setting=setting,model=m,fold=f,n=cnt[f],auc=auc[f],loss=loss[f]))
for k,l in [('scores',rows),('coverage',counts),('folds',blockrows)]:pd.DataFrame(l).to_csv(out/(k+'.csv'),index=False)
assert len({r['taxon'] for r in rows if r['setting']=='main'})==5
