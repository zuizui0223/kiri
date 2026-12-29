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
import shutil
shutil.copyfile('precision/audit.csv',out/'audit.csv')
T=pd.read_csv('tax16/records.csv')
V=pd.read_csv('bio16/records.csv')
V=V[(V.family==8305)|(V.cls==7228684)].copy()
V['pair']=np.where(V.family==8305,'lichen','fern')
V['g']=((V.genus==2605982)|(V.family==2372)).astype(int)
old=pd.concat([T,V]).drop_duplicates('key')
old=old[old.unc.gt(0)&old.unc.le(100)].copy()
old['source']='prior'
new=pd.read_csv('precision/points.csv')
counts=[]
def count(x,label):
 for (tax,g),h in x.groupby(['pair','g']):
  counts.append(dict(stage=label,taxon=tax,target=g,records=len(h),fine_cells=h.fine.nunique(),parent_cells=h.parent.nunique()))
def grid(x):
 x=x.copy()
 r=np.floor((46-x.lat)*1000+1e-9).astype(int);c=np.floor((x.lon-122)*1000+1e-9).astype(int)
 x['fine']=r*30000+c;x['i']=r//5;x['j']=c//5;x['parent']=x.i*5000+x.j
 return x
old=grid(old);new=grid(new)
count(old,'previous');count(new,'retrieved_before_cross_source_dedup')
# A single representative per fine cell and group prevents repeated exports counting twice.
T=pd.concat([old,new],ignore_index=True)
assert (T.unc.gt(0)&T.unc.le(100)).all()
T=T[T.i.between(0,4399)&T.j.between(0,4999)].sort_values('unc',kind='stable')
T['provisional']=T.basis.eq('needs_id')
T=T.sort_values(['provisional','unc'],kind='stable')
T=T.drop_duplicates(['pair','g','fine'])
count(T,'pooled_unique')
T=T[idx[T.i,T.j]>=0].copy()
count(T,'upland_grid')
T=T[T.parent.isin(T.parent[T.g==1])]
P=T[T.g==1].drop_duplicates('parent')
u=np.repeat(P.i.to_numpy()*5,25)+np.tile(np.arange(25)//5,len(P))
v=np.repeat(P.j.to_numpy()*5,25)+np.tile(np.arange(25)%5,len(P))
U=grid(pd.DataFrame(dict(lat=46-(u+.5)/1000,lon=122+(v+.5)/1000,pair='available',g=0,unc=0)))
d=pd.concat([T,U],ignore_index=True)
# Sample all terrain and covariates at identical fine-cell centres.
d['lat']=46-(d.fine//30000+.5)/1000;d['lon']=122+(d.fine%30000+.5)/1000
d['x'],d['y']=proj.transform(d.lon.values,d.lat.values)
px,py=proj.transform(122+(d.j.to_numpy()+.5)/200,46-(d.i.to_numpy()+.5)/200)
d['block']=np.floor(px/50000).astype(int)*10000+np.floor(py/50000).astype(int)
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
from heatpath22 import attach
d=attach(d,out)
D=d.dropna(subset=C).sort_values('unc',kind='stable')

def match(tax,setting,tol):
 t=d[d.pair==tax]
 a=t[t.g==1]
 b=d[d.pair=='available'] if setting.startswith('forest') else t[t.g==0]
 if setting.endswith('confirmed'):
  a=a[a.basis!='needs_id'];b=b[b.basis!='needs_id']
 if setting.endswith('30'):
  a=a[a.unc<=30];b=b[b.unc<=30]
 b=b[~b.fine.isin(occupied[tax])]
 p=a.reset_index().merge(b.reset_index(),on='parent',suffixes=('_a','_b'))
 p['dz']=abs(p.z_a-p.z_b)
 p['dist']=np.hypot(p.x_a-p.x_b,p.y_a-p.y_b)
 p=p[(p.dz<=(1 if tol==.99 else tol))&(p.dist>=np.maximum(100,p.unc_a+p.unc_b))].copy()
 if tol==0.99:p=p[np.rint(p.z_a)==np.rint(p.z_b)]
 if setting=='same_source':p=p[p.dataset_a==p.dataset_b]
 if not len(p):return None
 p['tie']=np.random.default_rng(22).random(len(p))
 p=p.sort_values(['dz','tie']).drop_duplicates('parent')
 a=d.loc[p.index_a];b=d.loc[p.index_b]
 assert np.array_equal(a[low+C[1:]].values,b[low+C[1:]].values)
 assert np.array_equal(a.parent.values,b.parent.values)
 return a,b,p.dz.to_numpy(),p.dist.to_numpy()

R=[];N=[];diagnostics=[]
for season,cols in [('both',['S','W']),('summer',['S'])]:
 low=[k.lower() for k in cols];ee=['E'+k for k in low]
 d=D.dropna(subset=cols+low+ee)
 for k in low:d=d[d[k+'q']==1]
 count(d[d.pair!='available'],season)
 for tax in ['fern','lichen']:
  for setting,tol in [(k,v) for k in ['observed','forest','observed30','forest30','same_source','confirmed','forest_confirmed'] for v in [0,.99,1,5,10,25]]:
   p=match(tax,setting,tol)
   for support in (['original','dualDEM'] if setting in ['observed','forest'] and tol in [1,5,10,25] else ['original']):
    meta=dict(support=support,season=season,taxon=tax,setting=setting,metres='rounded' if tol==.99 else str(tol))
    if p is None:
     N.append(dict(**meta,pairs=0,blocks=0));continue
    a,b,dz,dist=p
    meta['eligible']=len(a)
    mask=np.isfinite(a.sunrun.values)&np.isfinite(b.sunrun.values)
    if support=='dualDEM':mask&=np.abs(a.z30.values-b.z30.values)<=tol
    a=a[mask];b=b[mask];dz=dz[mask];dist=dist[mask]
    if not len(a):
     N.append(dict(**meta,pairs=0,blocks=0));continue
    meta['median_dz30']=np.median(abs(a.z30.values-b.z30.values))
    block=a.block.values;ub=np.unique(block);m=len(ub)
    meta.update(pairs=len(a),blocks=m)
    N.append(dict(**meta,dz=np.median(dz),maxdz=dz.max(),distance=np.median(dist),median_unc=a.unc.median(),new_sites=(~a.fine.isin(old.loc[(old.pair==tax)&(old.g==1),'fine'])).sum()))
    if m<2 or len(a)<5:continue
    base=low+cols
    runbase=base+['sunrun']
    add=runbase+['topo']
    full=add+['hot']
    M={'V22':base,'run':runbase,'terrain':add,'hot':runbase+['hot'],'additive':full,
       'interaction':add+['cross'],'joint':full+['cross'],
       'replace':base+['topo','hot','cross'],
       'sync':full+['overlap'],'syncBeam':base+['topo','hourlySun','hourlyHot','overlap'],
       'both':full+['cross','overlap']}
    if tol==10 and setting in ['observed','forest']:
     for k in ['mild','severe','relative','extreme','hourlyHot']:
      M[k]=add+['cross',k]
     for v in ['S','topo','sunrun','hot','mild','severe','relative','extreme','days','hourlyHot','overlap']:
      diff=a[v].values-b[v].values
      diagnostics.append(dict(**meta,feature=v,different=int(np.sum(abs(diff)>1e-8)),median_abs=np.median(abs(diff)),mean_abs=np.mean(abs(diff)),median_signed=np.median(diff),target_mean=a[v].mean(),control_mean=b[v].mean()))
    result={}
    for key,extra in M.items():
     keys=C+[c for c in extra if c!='cross']
     raw=a[keys].values-b[keys].values
     pred=np.zeros(len(raw))
     for v in ub:
      tr=block!=v
      x=raw
      if 'cross' in extra:
       # Center using training sites only. Difference of products, not product of differences.
       cs=(a.S.values[tr].mean()+b.S.values[tr].mean())/2
       ct=(a.topo.values[tr].mean()+b.topo.values[tr].mean())/2
       ab=(a.S.values-cs)*(a.topo.values-ct)-(b.S.values-cs)*(b.topo.values-ct)
       x=np.column_stack([raw,ab])
      scale=np.sqrt(np.mean(x[tr]**2,axis=0));xx=x/np.where(scale>1e-9,scale,1)
      clf=LogisticRegression(C=.1,fit_intercept=False,max_iter=500)
      clf.fit(np.vstack([xx[tr],-xx[tr]]),np.repeat([1,0],tr.sum()))
      pred[~tr]=clf.decision_function(xx[~tr])
     result[key]=pd.DataFrame(dict(win=(pred>0)+.5*(pred==0),loss=np.logaddexp(0,-pred),block=block)).groupby('block').mean()
    boot=np.random.default_rng(22).integers(m,size=(10000,m))
    for key,t in result.items():
     row=dict(**meta,model=key,accuracy=t.win.mean(),loss=t.loss.mean(),pair_accuracy=np.average(t.win,weights=np.unique(block,return_counts=True)[1]))
     for ref in ['V22','run','additive']:
      delta=t-result[ref]
      lo,hi=np.quantile(delta.win.values[boot].mean(1),[.025,.975])
      row.update({ref+'_delta':delta.win.mean(),ref+'_lo':lo,ref+'_hi':hi,ref+'_dloss':delta.loss.mean()})
     R.append(row)
pd.DataFrame(diagnostics).to_csv(out/'contrasts.csv',index=False)
pd.DataFrame(R).to_csv(out/'scores.csv',index=False,float_format='%.7g')
pd.DataFrame(N).to_csv(out/'coverage.csv',index=False)
pd.DataFrame(counts).to_csv(out/'counts.csv',index=False)
print(pd.DataFrame(counts).to_string(index=False))
print(pd.DataFrame(N).query("season=='both' and setting in ('observed','forest')").to_string(index=False))
