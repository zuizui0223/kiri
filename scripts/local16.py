"""Paired out-of-region discrimination, Japan. No occurrence coordinates exported."""
import numpy as np,pandas as pd,rasterio as rio
from pathlib import Path
from scipy.spatial import cKDTree
from pyproj import Transformer
from sklearn.linear_model import LogisticRegression
out=Path('out');out.mkdir(exist_ok=True)
rng=np.random.default_rng(1617)
q=np.load('lay16/layers.npz')
i,j=q['i'].astype(int),q['j'].astype(int)
idx=np.full((4400,5000),-1,'i4');idx[i,j]=np.arange(len(i))
ee=np.mean([np.load(f'ee/ee{m}.npy') for m in range(5,11)],axis=0)
def cell(x,y):
 return np.floor((46-y)*120).astype(int)*10000+np.floor((x-122)*120).astype(int)
lookup=pd.Series(ee,index=cell(122+(j+.5)/200,46-(i+.5)/200)).groupby(level=0).mean()
proj=Transformer.from_crs(4326,'+proj=laea +lat_0=36 +lon_0=138 +datum=WGS84 +units=m',always_xy=True)
T=pd.read_csv('tax16/records.csv')
T=T[T.unc.isna()|T.unc.between(0,5000)].copy()
# One random fine location per eligible 500 m cell, prior to forest and terrain filters.
U=pd.DataFrame(dict(lat=46-(i+rng.random(len(i)))/200,lon=122+(j+rng.random(len(j)))/200,pair='random',g=0,unc=np.nan,dataset='random'))
d=pd.concat([T[['lat','lon','unc','pair','g','dataset']],U],ignore_index=True)
d['i']=np.floor((46-d.lat)*200).astype(int);d['j']=np.floor((d.lon-122)*200).astype(int)
d=d[idx[d.i,d.j]>=0].copy()
d['ee']=cell(d.lon,d.lat).map(lookup)
d['x'],d['y']=proj.transform(d.lon.values,d.lat.values)
d['block']=np.floor(d.x/50000).astype(int)*10000+np.floor(d.y/50000).astype(int)
d['fine']=np.floor((46-d.lat)*400).astype(int)*20000+np.floor((d.lon-122)*400).astype(int)
d['z']=np.nan
for (a,b),h in d.groupby([d.lat.astype(int),d.lon.astype(int)]):
 p=Path(f'dem/{a}_{b}.tif')
 if not p.exists():continue
 with rio.open(p) as src:
  ii,jj=rio.transform.rowcol(src.transform,h.lon.values,h.lat.values)
  d.loc[h.index,'z']=src.read(1)[ii.clip(0,src.height-1),jj.clip(0,src.width-1)]
print('DEM missing',d.z.isna().sum())
d=d[d.z.between(200,4000)&d.ee.notna()].copy()
for name,stem in [('am','100m'),('pm','250m_early_afternoon')]:
 for ext,suffix in [('',''),('_quality','q'),('_equal_elevation_difference','d')]:
  with rio.open(f'v16f/kiri_slope_cloud_{stem}{ext}.tif') as src:
   ii,jj=rio.transform.rowcol(src.transform,d.lon.values,d.lat.values)
   vals=np.empty(len(d),'f4')
   for k in range(0,src.height,1024):
    pick=(ii>=k)&(ii<k+1024)
    vals[pick]=src.read(1,window=((k,min(k+1024,src.height)),(0,src.width)))[ii[pick]-k,jj[pick]]
   vals[vals==src.nodata]=np.nan
   d[name+suffix]=vals if suffix=='q' else vals/10000
for key in ['tas_jja','pr_jja','tas_djf','pr_djf']:d[key]=q[key][idx[d.i,d.j]]
d=d.dropna(subset=['am','pm','amd','pmd','amq','pmq','ee','tas_jja','pr_jja','tas_djf','pr_djf']).sort_values('unc',kind='stable')
Z=q['z']
def match(tax,setting):
 t=d[d.pair==tax]
 occupied=t.loc[t.g==1,'fine']
 a=t[t.g==1].drop_duplicates('fine')
 b=(d[d.pair=='random'] if setting.startswith('random') else t[t.g==0])
 b=b[~b.fine.isin(occupied)].drop_duplicates('fine')
 if setting!='all_land':
  a=a[(a.amq==1)&(a.pmq==1)]
  b=b[(b.amq==1)&(b.pmq==1)]
 if setting in ['precise250','precise100','known1km','random250','random1km']:
  lim={'random250':250,'random1km':1000,'precise250':250,'precise100':100,'known1km':1000}[setting]
  a=a[a.unc.between(1,lim)]
  if setting.startswith('precise'):b=b[b.unc.between(1,lim)]
 if setting.startswith('random'):b=b[b.block.isin(a.block)]
 a=a.reset_index(drop=True);b=b.reset_index(drop=True)
 tree=cKDTree(b[['x','y']].values)
 nb=tree.query_ball_point(a[['x','y']].values,10000 if setting=='wide' else 5000)
 A=np.repeat(np.arange(len(a)),[len(l) for l in nb])
 if not len(A):return None
 B=np.concatenate(nb).astype(int)
 def ab(k):return a[k].values[A],b[k].values[B]
 def diff(k):return np.subtract(*ab(k))
 dz=abs(diff('z'));dist=np.hypot(diff('x'),diff('y'))
 tol=10 if setting in ['tight','random_tight'] else (50 if setting=='wide' else 25)
 good=(dz<=tol)&(diff('block')==0)&(dist>=250)
 if setting=='same_source':good&=np.equal(*ab('dataset'))
 A,B,dz,dist=[x[good] for x in [A,B,dz,dist]]
 # Require a continuous upland corridor and no substantial intervening valley.
 floor=np.minimum(*ab('z'))-200
 ok=np.ones(len(A),bool)
 for w in np.linspace(0,1,31):
  x,y=ab('lon');xx=((x*w+y*(1-w)-122)*200).astype(int)
  x,y=ab('lat');yy=((46-x*w-y*(1-w))*200).astype(int)
  r=idx[yy,xx];ok&=(r>=0)&(Z[r]>=floor)
 used=set();taken=set();ix=[]
 for k in np.argsort(dz/tol+dist/5000,kind='stable'):
  if ok[k] and A[k] not in used and B[k] not in taken:
   ix.append(k);used.add(A[k]);taken.add(B[k])
 return a.iloc[A[ix]],b.iloc[B[ix]],dz[ix],dist[ix]

R=[];N=[];splits=[]
for tax in ['fern','lichen']:
 for setting in ['target','random','tight','random_tight','same_source','all_land','wide','precise100','precise250','known1km','random250','random1km']:
  p=match(tax,setting)
  if p is None or len(p[0])==0:
   N.append(dict(taxon=tax,setting=setting,pairs=0,blocks=0));continue
  a,b,dz,dist=p
  block=a.block.values;ub=np.unique(block);m=len(ub)
  print(tax,setting,len(a),m)
  N.append(dict(taxon=tax,setting=setting,pairs=len(a),blocks=m,dz=np.median(dz),maxdz=dz.max(),distance=np.median(dist),within250=((a.unc.between(1,250)).sum()),ee_ties=(a.ee.values==b.ee.values).sum()))
  if m<5 or len(a)<20:continue
  for seed in range(16,36 if setting in ['target','tight','random','random250','random1km'] else 17):
   folds={v:k%5 for k,v in enumerate(np.random.default_rng(seed).permutation(ub))}
   f=np.array([folds[t] for t in block])
   C=['z','tas_jja','pr_jja','tas_djf','pr_djf']
   M={'climate':[],'EE':['ee'],'100':['am'],'250':['pm'],'both':['am','pm'],'EE_both':['ee','am','pm'],'diff':['amd','pmd']}
   result={}
   for key,cols in M.items():
    cols=C+cols
    x=a[cols].values-b[cols].values
    pred=np.zeros(len(x))
    for k in range(5):
     tr=f!=k
     scale=x[tr].std(axis=0);xx=x/np.where(scale>1e-9,scale,1)
     clf=LogisticRegression(C=.1,fit_intercept=False,max_iter=500)
     clf.fit(np.vstack([xx[tr],-xx[tr]]),np.repeat([1,0],tr.sum()))
     pred[~tr]=clf.decision_function(xx[~tr])
    result[key]=pd.DataFrame(dict(win=(pred>0)+.5*(pred==0),loss=np.logaddexp(0,-pred),block=block)).groupby('block').mean()
   for key,t in result.items():
    splits.append(dict(taxon=tax,setting=setting,seed=seed,model=key,accuracy=t.win.mean(),delta=(t.win-result['EE'].win).mean(),delta_loss=(t.loss-result['EE'].loss).mean()))
   if seed==16:original=result
  result=original
  for k,t in result.items():
   delta=t-result['EE']
   lo,hi=np.quantile(np.random.default_rng(16).choice(delta.win.values,(5000,m)).mean(1),[.025,.975])
   R.append(dict(taxon=tax,setting=setting,model=k,pairs=len(a),blocks=m,accuracy=t.win.mean(),loss=t.loss.mean(),delta=delta.win.mean(),lo=lo,hi=hi,delta_loss=delta.loss.mean(),pair_accuracy=np.average(t.win,weights=np.unique(block,return_counts=True)[1])))
pd.DataFrame(R).to_csv(out/'scores.csv',index=False)
pd.DataFrame(N).to_csv(out/'coverage.csv',index=False)
pd.DataFrame(splits).to_csv(out/'splits.csv',index=False)
assert len(R)

