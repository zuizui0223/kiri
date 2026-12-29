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
from affine import Affine
def at(a, t, lon, lat):
    """Bilinear value at points, missing neighbours left out."""
    c, r = (np.asarray(lon) - t.c) / t.a - .5, (np.asarray(lat) - t.f) / t.e - .5; i, j = np.floor(r).astype(int), np.floor(c).astype(int); S = W = 0
    for di in (0, 1):
        for dj in (0, 1): w = (1 - abs(r - i - di)) * (1 - abs(c - j - dj)); v = a[np.clip(i + di, 0, a.shape[0] - 1), np.clip(j + dj, 0, a.shape[1] - 1)]; k = np.isfinite(v); S = S + np.where(k, w * np.nan_to_num(v), 0); W = W + w * k
    return np.where(W > .3, S / np.maximum(W, 1e-9), np.nan)
proj=Transformer.from_crs(4326,'+proj=laea +lat_0=36 +lon_0=138 +datum=WGS84 +units=m',always_xy=True)
T=pd.read_csv('tax16/records.csv')
V=pd.read_csv('bio16/records.csv')
V=V[(V.family==8305)|(V.cls==7228684)].copy()
V['pair']=np.where(V.family==8305,'lichen','fern')
V['g']=((V.genus==2605982)|(V.family==2372)).astype(int)
T=pd.concat([T,V]).drop_duplicates('key')
T=T[T.unc.isna()|T.unc.between(0,5000)].copy()
# One random fine location per eligible 500 m cell, prior to forest and terrain filters.
U=pd.DataFrame(dict(lat=46-(i+rng.random(len(i)))/200,lon=122+(j+rng.random(len(j)))/200,pair='random',g=0,unc=np.nan,dataset='random'))
d=pd.concat([T[['lat','lon','unc','pair','g','dataset']],U],ignore_index=True)
d['i']=np.floor((46-d.lat)*200).astype(int);d['j']=np.floor((d.lon-122)*200).astype(int)
d=d[d.i.between(0,4399)&d.j.between(0,4999)]
d=d[idx[d.i,d.j]>=0].copy()
d['x'],d['y']=proj.transform(d.lon.values,d.lat.values)
d['block']=np.floor(d.x/50000).astype(int)*10000+np.floor(d.y/50000).astype(int)
d['fine']=np.floor((46-d.lat)*1000).astype(int)*30000+np.floor((d.lon-122)*1000).astype(int)
d['z']=np.nan
for (a,b),h in d.groupby([d.lat.astype(int),d.lon.astype(int)]):
 p=Path(f'dem/{a}_{b}.tif')
 if not p.exists():continue
 with rio.open(p) as src:
  ii,jj=rio.transform.rowcol(src.transform,h.lon.values,h.lat.values)
  d.loc[h.index,'z']=src.read(1)[ii.clip(0,src.height-1),jj.clip(0,src.width-1)]
print('DEM missing',d.z.isna().sum())
d=d[d.z.between(200,4000)].copy()
for name,stem,band in [('S','100m_japan_may_oct',2),('W','100m_japan_nov_apr',3),('sq','100m_japan_may_oct_quality',1),('wq','100m_japan_nov_apr_quality',1),('s','500m_total_estimate',1),('w','500m_nov_apr_day',3)]:
 with rio.open(f'v16f/kiri_slope_cloud_{stem}.tif') as src:
  print(stem,src.descriptions,src.nodata,src.transform)
  ii,jj=rio.transform.rowcol(src.transform,d.lon.values,d.lat.values)
  vals=np.full(len(d),np.nan,'f4')
  for k in range(0,src.height,1024):
   pick=(ii>=k)&(ii<min(k+1024,src.height))&(jj>=0)&(jj<src.width)
   if pick.any():vals[pick]=src.read(band,window=((k,min(k+1024,src.height)),(0,src.width)))[ii[pick]-k,jj[pick]]
  vals[vals==src.nodata]=np.nan
  d[name]=vals if name.endswith('q') else vals/10000
C=['z','tas_jja','pr_jja','tas_djf','pr_djf']
for key in C[1:]:d[key]=q[key][idx[d.i,d.j]]
occupied={t:d.loc[(d.pair==t)&(d.g==1),'fine'] for t in ['fern','lichen']}
d=d[(d.sq==1)|(d.wq==1)].copy()
for col,months in [('Es',range(5,11)),('Ew',[11,12,1,2,3,4])]:
 vals=[]
 for m in months:
  x=np.load(f'ee/ee_{m:02d}.npz')
  vals.append(at(x['a'],Affine(*x['t']),d.lon,d.lat))
 d[col]=np.mean(vals,axis=0)
D=d.dropna(subset=C).sort_values('unc',kind='stable')
Z=q['z']
def match(tax,setting):
 t=d[d.pair==tax]
 a=t[t.g==1].drop_duplicates('fine')
 b=(d[d.pair=='random'] if setting.startswith('random') else t[t.g==0])
 b=b[~b.fine.isin(occupied[tax])].drop_duplicates('fine')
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
 tol={'exact':0,'one':1,'rounded':1,'five':5,'tight':10}.get(setting,25)
 good=(dz<=tol)&(diff('block')==0)&(dist>=250)
 if setting=='rounded':good&=np.equal(*map(np.rint,ab('z')))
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
 for k in np.argsort(dz/max(1,tol)+dist/5000,kind='stable'):
  if ok[k] and A[k] not in used and B[k] not in taken:
   ix.append(k);used.add(A[k]);taken.add(B[k])
 return a.iloc[A[ix]],b.iloc[B[ix]],dz[ix],dist[ix]

R=[];N=[]
for season,cols in [('both',['S','W']),('summer',['S']),('winter',['W'])]:
 low=[k.lower() for k in cols];ee=['E'+k for k in low]
 d=D.dropna(subset=cols+low+ee)
 for k in low:d=d[d[k+'q']==1]
 for tax in ['fern','lichen']:
  for setting in ['target','tight','exact','rounded','one','five','same_source','precise100','precise250','wide','random','random250']:
   p=match(tax,setting)
   meta=dict(season=season,taxon=tax,setting=setting)
   if p is None or not len(p[0]):
    N.append(dict(**meta,pairs=0,blocks=0));continue
   a,b,dz,dist=p
   block=a.block.values;ub=np.unique(block);m=len(ub)
   meta.update(pairs=len(a),blocks=m)
   print(meta)
   N.append(dict(**meta,dz=np.median(dz),maxdz=dz.max(),distance=np.median(dist),case100=a.unc.between(1,100).sum(),unknown=a.unc.isna().sum(),both100=(a.unc.between(1,100).values&b.unc.between(1,100).values).sum()))
   if m<2 or len(a)<5:continue
   M={'climate':[],'EE':ee,'500':low,'100':cols,'EE100':ee+cols,'500100':low+cols}
   if season=='both':M.update(summer=['S'],winter=['W'])
   result={}
   for key,extra in M.items():
    x=a[C+extra].values-b[C+extra].values
    pred=np.zeros(len(x))
    for v in ub:
     tr=block!=v
     scale=np.sqrt(np.mean(x[tr]**2,axis=0));xx=x/np.where(scale>1e-9,scale,1)
     clf=LogisticRegression(C=.1,fit_intercept=False,max_iter=500)
     clf.fit(np.vstack([xx[tr],-xx[tr]]),np.repeat([1,0],tr.sum()))
     pred[~tr]=clf.decision_function(xx[~tr])
    result[key]=pd.DataFrame(dict(win=(pred>0)+.5*(pred==0),loss=np.logaddexp(0,-pred),block=block)).groupby('block').mean()
   boot=np.random.default_rng(22).integers(m,size=(10000,m))
   for key,t in result.items():
    row=dict(**meta,model=key,accuracy=t.win.mean(),loss=t.loss.mean(),pair_accuracy=np.average(t.win,weights=np.unique(block,return_counts=True)[1]))
    for ref in ['EE','500','climate']:
     delta=t-result[ref]
     lo,hi=np.quantile(delta.win.values[boot].mean(1),[.025,.975])
     row.update({ref+'_delta':delta.win.mean(),ref+'_lo':lo,ref+'_hi':hi,ref+'_dloss':delta.loss.mean()})
    R.append(row)
pd.DataFrame(R).to_csv(out/'scores.csv',index=False,float_format='%.7g')
pd.DataFrame(N).to_csv(out/'coverage.csv',index=False)
assert len(R)
