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
T=T[T.pair=='lichen']
T=T[T.i.between(0,4399)&T.j.between(0,4999)].sort_values('unc',kind='stable')
T['provisional']=T.basis.eq('needs_id')
T=T.sort_values(['provisional','unc'],kind='stable')
T=T.drop_duplicates(['pair','g','fine'])
count(T,'pooled_unique')
T=T[idx[T.i,T.j]>=0].copy()
count(T,'upland_grid')
# Stratified availability sampling within annuli. Recheck using actual grid-centre distances.
edges=[100,500,2000,10000,50000]
u=[]
for left,right in zip(edges,edges[1:]):
 h=T[T.g==1].drop_duplicates('fine')
 lat=np.repeat(h.lat.values,400);lon=np.repeat(h.lon.values,400)
 ang=rng.uniform(0,2*np.pi,len(lat));r=np.sqrt(rng.uniform(left**2,right**2,len(lat)))
 u.append(pd.DataFrame(dict(lat=lat+r*np.cos(ang)/111320,lon=lon+r*np.sin(ang)/(111320*np.cos(np.deg2rad(lat))))))
U=grid(pd.concat(u)).drop_duplicates('fine')
U=U[U.i.between(0,4399)&U.j.between(0,4999)]
U=U[idx[U.i,U.j]>=0].assign(pair='available',g=0,unc=0)
d=pd.concat([T[['fine','parent','i','j','pair','g','unc','source','dataset']],U],ignore_index=True)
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

DD=d.copy()
for panel in ['both','summer']:
 d=DD[DD.sq==1].dropna(subset=C+['S']).copy()
 if panel=='both':d=d[d.wq==1].dropna(subset=['W'])
 print(panel,'cases',int((d.g==1).sum()),'controls',int(((d.g==0)&(d.pair=='lichen')).sum()))
 d=d.sort_values(['unc','fine'],kind='stable')
 from pyproj import Geod
 geod=Geod(ellps='WGS84')
 rows=[]
 for tax in ['lichen']:
  t=d[d.pair==tax]
  a=t[t.g==1].reset_index(drop=True)
  for setting in ['observed','forest']:
   b=d[d.pair=='available'] if setting=='forest' else t[t.g==0]
   if setting=='national':b=b[b.source!='iNat']
   b=b[~b.fine.isin(occupied[tax])].reset_index(drop=True)
   # Bound the candidate set in horizontal and vertical coordinates.
   tree=cKDTree(np.c_[b.x,b.y,b.z*5000])
   nb=tree.query_ball_point(np.c_[a.x,a.y,a.z*5000],52000,p=np.inf)
   A=np.repeat(np.arange(len(a)),list(map(len,nb)))
   B=np.concatenate(nb).astype(int)
   def ab(k):return a[k].values[A],b[k].values[B]
   _,_,dist=geod.inv(*[a.lon.values[A],a.lat.values[A],b.lon.values[B],b.lat.values[B]])
   dz=abs(np.subtract(*ab('z')))
   ok=(dz<=10)&(dist>=np.add(*ab('unc')))
   if setting=='same_source':ok&=np.equal(*ab('dataset'))
   for band,(left,right) in enumerate(zip(edges,edges[1:])):
    ix=np.flatnonzero(ok&(dist>=left)&(dist<right))
    taken=set();used=set()
    for k in ix[np.lexsort((rng.random(len(ix)),dz[ix]))]:
     if A[k] in used or B[k] in taken:continue
     taken.add(B[k]);used.add(A[k])
     rows.append(dict(taxon=tax,setting=setting,band=band,case=a.fine.values[A[k]],control=b.fine.values[B[k]],dist=dist[k],dz=dz[k],block=a.block.values[A[k]]))
    print(tax,setting,band,len(used))
 p=pd.DataFrame(rows)
 assert p.dz.max()<=10
 v=d[d.fine.isin(set(p.case)|set(p.control))].drop_duplicates('fine')[['fine','lat','lon','i','j','x','y','S','W']+C].copy()
 v['la']=np.rint((46-(v.i+.5)/200)*4).astype(int);v['lo']=np.rint((122+(v.j+.5)/200)*4).astype(int)
 Path(panel).mkdir(exist_ok=True)
 print('sites',len(v),'weather cells',len(v.drop_duplicates(['la','lo'])))
 v.to_csv(f'{panel}/sites.csv',index=False)
 p.to_csv(f'{panel}/pairs.csv',index=False)
