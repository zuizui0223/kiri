from gate import *
from scipy.stats import spearmanr
r=pd.read_csv('results/thermal_sites.csv',dtype={'key':str})
r=r[r.period=='all'].set_index('key')
d=pd.read_csv('ref/events.csv.gz',parse_dates=['utc'],dtype={'key':str})
assert len(r)==27 and len(d)==1458
d['area']=d.key.map(r.area)
d['season']=(d.month%12)//3
d['cold']=d.month.isin([11,12,1,2,3,4])
d['usable']=d.flag.eq('ok')
tiles={}
for f in glob.glob('tiles/*/tiles*.npz'):
 with np.load(f) as p:
  for j in p.files:tiles[int(j)]=f
print('missing',sorted(set(d.index[d.usable])-set(tiles)))

db={}
for f in glob.glob('era/*/prof*.npz'):
 with np.load(f) as p:
  cols={int(y*1440+x):i for i,(y,x) in enumerate(p['col'])}
  for t,v in zip(p['t'],p['val'],strict=True):db[pd.Timestamp(t)]=(v,cols)
# Profiles at 50 m intervals, only columns resolving the station.
grid=np.arange(-2000,12050,50);mid=40
for key,g in d.groupby('key'):
 site=r.loc[key];ids,w=bilinear_corners(np.array([site.x]),np.array([site.y]))
 for i in g.index:
  if i not in tiles or not d.at[i,'usable'] or d.at[i,'w']<=0:continue
  v,col=db[d.at[i,'utc']]
  val=np.zeros((2,len(grid)));den=np.zeros(len(grid))
  for k,wt in zip(ids.ravel(),w.ravel()):
   h,c,t=v[:,:,col[k]][:,::-1]
   if site.z<=h[0] or site.z>h[-1]:continue
   ok=(grid+site.z>=h[0])&(grid+site.z<=h[-1])
   den+=ok*wt
   for a,b in zip(val,[c,t]):a+=wt*ok*np.interp(grid+site.z,h,b)
  if den[mid]<=.5:continue
  c,t=val/np.where(den>.5,den,np.nan)
  assert abs(c[mid]-d.at[i,'contact'])<.001

  cloud=c>=.10
  starts=np.where(cloud & ~np.r_[False,cloud[:-1]])[0]
  ends=np.where(cloud & ~np.r_[cloud[1:],False])[0]
  with np.load(tiles[i]) as p:q,tb=p[str(i)]
  n=(q>=0).sum((1,2))
  def contrast(x):
   a=np.where(n>=5,x.sum((1,2))/np.maximum(n,1),np.nan)
   return a[0]-np.nanmean(a[1:])
  b=q==1
  score=np.zeros_like(tb)
  d.loc[i,'layers']=len(ends)
  if len(ends) and b.any():
   # Match B10 to ERA5 cloud layer tops, ties favor higher layer.
   dist=abs(tb[b,None]-t[ends][None,:])
   j=len(ends)-1-dist[:,::-1].argmin(axis=1)
   lo,hi=starts[j],ends[j]
   err=dist[np.arange(len(j)),j]
   hit=(lo<=mid)&(hi>=mid)
   cens=(lo==0)|~np.isfinite(c[np.maximum(0,lo-1)])
   score[b]=hit*np.exp(-.5*(err/5)**2)
   d.loc[i,['top_rel','bottom_rel','hit','bound','errorK']]=[np.median(grid[hi]),np.median(grid[lo]),hit.mean(),cens.mean(),np.median(err)]
   local=np.zeros_like(b)
   local[0]=b[0]
   if local.any():
    ix=local[b]
    d.loc[i,['local_top','local_bottom','local_hit','local_bound']]=[np.median(grid[hi[ix]]),np.median(grid[lo[ix]]),hit[ix].mean(),cens[ix].mean()]
  d.loc[i,'layer']=contrast(score)
  d.loc[i,'geometry']=contrast(b*float(cloud[mid]))
  assert abs(contrast(b)-d.at[i,'optical'])<1e-5
d.to_csv('out/layers.csv.gz',index=False)
print('local',d.local_hit.count(),d.local_hit.mean(),d.local_bound.mean())
a=pd.read_csv('results/cv_inputs.csv',dtype={'key':str,'period':str})
out=[]
for tag,z in a.groupby('period'):
 s=d[d.usable].copy()
 if tag=='outside':s=s[~s.year.isin([2023,2024])]
 if tag.isdigit():s=s[s.year!=int(tag)]
 z=z.set_index('key').copy()
 z['full']=z.base+z.delta
 for k in ['geometry','layer']:
  # Missing tiles retain the original thermal contribution.
  change=((s[k]-s.thermal).fillna(0)*s.w).groupby(s.key).sum()
  z[k]=z.full+z.base*change/(5+z.mass)
 assert z.notna().all().all()
 out.append(z.reset_index())
a=pd.concat(out)
a.to_csv('out/stations.csv',index=False)
for k in ['base','full','geometry','layer']:
 a['e']=100*(a[k]-a.y)
 rows=[]
 for (tag,area),g in a.groupby(['period','area']):
  i,j=np.triu_indices(len(g),1)
  y=g.y.values;p=g[k].values
  win=(p[i]-p[j])*(y[i]-y[j])
  win=win[y[i]!=y[j]]
  rows.append([tag,area,g.e.std(ddof=0),spearmanr(p,y).statistic,(win>0).sum()+.5*(win==0).sum(),len(win)])
 f=pd.DataFrame(rows,columns='period area rmse rho correct pairs'.split())
 f.to_csv('out/'+k+'.csv',index=False)
 print(k,f[f.period=='main'].to_string(index=False))
 print(f.groupby('period').agg({'rmse':'mean','rho':'mean','correct':'sum','pairs':'sum'}).round(6).to_string())
