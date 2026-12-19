import numpy as np,pandas as pd,glob,os
os.makedirs('out',exist_ok=True)
from scipy.special import expit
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


dem=pd.read_csv('dem.csv',dtype={'key':str})
wind=pd.read_csv('wind.csv',index_col='i')
assert set(wind.index)==set(d.index[d.usable&(d.w>0)])
assert dem.z.between(-100,5000).all()
grid=np.arange(1,122).reshape(11,11)
a,b=np.hstack([grid[:,:-1].ravel(),grid[:-1,:].ravel()]),np.hstack([grid[:,1:].ravel(),grid[1:,:].ravel()])
for key,g in d.groupby('key'):
 z,dx1,dx2,dy1,dy2=dem[dem.key==key].pivot(index='j',columns='k',values='z').values.T.copy()
 dx=(dx1-dx2)/600;dy=(dy1-dy2)/600
 d.loc[g.index,'dem_error']=z[0]-r.at[key,'z']
 z[0]=r.at[key,'z']
 lo=np.where(z[a]<z[b],a,b);hi=np.where(lo==a,b,a)
 for i in g.index.intersection(wind.index):
  with np.load(tiles[i]) as f:q,t=f[str(i)]
  n=(q>=0).sum((1,2))
  c=np.where(n>=5,(q==1).sum((1,2))/np.maximum(n,1),np.nan)
  assert abs(c[0]-np.nanmean(c[1:])-d.at[i,'optical'])<1e-5
  h=hi[(c[lo]<.5)&(c[hi]>=.5)&(z[hi]-z[lo]>=50)]
  l=lo[(c[lo]<.5)&(c[hi]>=.5)&(z[hi]-z[lo]>=50)]
  d.at[i,'edges']=len(h)
  if len(h)<3:continue
  mid=(z[h]+z[l])/2
  pooled=np.median(mid)
  d.at[i,'pooled_m']=pooled
  d.at[i,'bracket']=np.median(z[h]-z[l])
  def score(base):
   x=c*expit((z-base)/150)
   return x[0]-np.nanmean(x[1:])
  d.at[i,'pool']=score(pooled)
  d.at[i,'dem']=score(pooled)+c[0]*(expit((z[0]+d.at[i,'dem_error']-pooled)/150)-expit((z[0]-pooled)/150))
  if abs(d.at[i,'dem_error'])<=150:d.at[i,'aligned']=score(pooled)
  d.at[i,'static']=score(np.median(z[1:]))
  d.at[i,'mask']=d.at[i,'optical']
  # Fixed median terrain with identical valid footprint and spatially uniform cloud cover.
  f=np.where(np.isfinite(c),np.nanmean(c[1:]),np.nan)*expit((z-np.median(z[1:]))/150)
  d.at[i,'terrain']=f[0]-np.nanmean(f[1:])
  u,v=wind.loc[i,['u','v']]
  for k,U,V in [('slope',u,v),('rotated',-v,u)]:
   d.at[i,k]=score(pooled)
   if np.hypot(U,V)<1:continue
   rise=(dx*U+dy*V)/np.hypot(U,V)
   side=(rise[h]+rise[l])/2
   up=mid[side>.01];lee=mid[side<-.01]
   if min(len(up),len(lee))<2:continue
   w,e=np.median(up),np.median(lee)
   d.at[i,k]=score(np.where(rise>.01,w,np.where(rise<-.01,e,pooled)))
   d.at[i,k+'_diff']=w-e
   if k=='slope':
    d.loc[i,['windward_m','lee_m','station_rise']]=[w,e,rise[0]]
d.to_csv('out/events.csv.gz',index=False)
for k in ['edges','pooled_m','bracket','slope_diff','rotated_diff']:
 x=d.dropna(subset=[k])
 print('audit',k,len(x),x.key.nunique(),x[k].median(),x[k].mean(),x.w.sum()/d.loc[d.usable,'w'].sum())
print('DEM abs error',d.groupby('key').dem_error.first().abs().describe())
print('side',d.dropna(subset=['slope_diff']).groupby('area').slope_diff.agg(['count','mean','median']))
a=pd.read_csv('results/cv_inputs.csv',dtype={'key':str,'period':str})
out=[]
for tag,z in a.groupby('period'):
 s=d[d.usable].copy()
 if tag=='outside':s=s[~s.year.isin([2023,2024])]
 if tag.isdigit():s=s[s.year!=int(tag)]
 z=z.set_index('key').copy()
 z['full']=z.base+z.delta
 for k in ['pool','slope','rotated','static','mask','terrain','dem','aligned']:
  # Unresolved boundaries retain original thermal contrast.
  change=((s[k]-s.thermal).fillna(0)*s.w).groupby(s.key).sum()
  z[k]=z.full+z.base*change/(5+z.mass)
 assert z.notna().all().all()
 out.append(z.reset_index())
a=pd.concat(out)
a.to_csv('out/stations.csv',index=False)
print('INPUTS')
print(a[a.period.isin(['main','outside'])][['key','period','pool','slope','rotated','static','mask','terrain','dem','aligned']].to_csv(index=False,float_format='%.10f'))
print('STOP')
for k in ['base','full','pool','slope','rotated','static','mask','terrain','dem','aligned']:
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
