from pathlib import Path
import numpy as np,pandas as pd,base64,zlib,io
out=Path('airport_out');out.mkdir(exist_ok=True)
def load(key):
 s=[Path('lag/airport_'+key+str(i)+'.txt').read_text().strip() for i in range(3)]
 a=['']*sum(map(len,s))
 for i in range(3):a[i::3]=s[i]
 return zlib.decompress(base64.b64decode(''.join(a)))
d=pd.read_csv(io.BytesIO(load('obs')))
v=np.frombuffer(load('profiles'),'u1').reshape(len(d),3,86)
assert not d.duplicated(['site','utc']).any()
grid=np.arange(-2000,6501,100)
def layers(i,r,rh,cc,sat):
 ok=v[i,2]>=25
 good=ok&(v[i,0]>=rh)&(v[i,1]>=2*cc)
 edges=np.diff(np.r_[0,good,0])
 raw=[];mismatch=0
 cap=r.cth-r.z if sat and r.cth>=0 else np.inf
 for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
  if b-a<2:continue
  base=max(-r.z,grid[a]-50)
  top=grid[b-1]+50
  if cap<=base:
   mismatch=1
   continue
  thick=min(top,cap)-base
  raw.append((base,base+thick,int(a==0 or not ok[a-1]),int(top<cap and (b==len(ok) or not ok[b])),int(cap<=top)))
 # lowest layer with some part at or above the site, without bridging dry gaps
 valid=[x for x in raw if x[1]>=0]
 if not valid:return [np.nan]*3+[0,0,0,0,0,0,0,mismatch]
 lo,hi,left,right,hit=valid[0]
 return [r.z+lo,r.z+hi,hi-lo,1,len(valid),int(lo<=0),left,right,hit,max(0,lo),mismatch]
d['date']=(pd.to_datetime(d.utc)+pd.Timedelta(hours=8)).dt.strftime('%Y-%m-%d')
for k,rh,cc,sat in [('fusion',85,10,True),('profile',85,10,False),('loose',80,5,True),('tight',90,20,True)]:
 u=np.array([layers(i,r,rh,cc,sat) for i,r in enumerate(d.itertuples())])
 d[k]=np.maximum(0,u[:,0]-d.z)
 if k=='fusion':
  d['bounded']=u[:,6];d['capped']=u[:,8];d['depth']=u[:,2]
d['fallback']=d.fusion.fillna(d.lcl)
d.to_csv(out/'matched.csv',index=False)
rng=np.random.default_rng(18);stats=[];counts=[];diff=[]
def compare(panel,g,name):
 q=g.dropna(subset=[name])
 if not len(q):return
 for k in ['fusion','profile','loose','tight','lcl','fallback','lclMatched']:
  a=q.dropna(subset=['fusion' if k=='lclMatched' else k])
  if not len(a):continue
  pred=a['lcl' if k=='lclMatched' else k]
  e=pred-a[name]
  stats.append([panel,name,k,len(q),len(a),a.date.nunique(),e.mean(),e.abs().mean(),e.abs().median(),np.sqrt((e**2).mean()),(e.abs()<=300).mean(),pred.median(),a[name].median()])
 for k in ['fusion','fallback']:
  a=q.dropna(subset=[k])
  if not len(a):continue
  delta=(a[k]-a[name]).abs()-(a.lcl-a[name]).abs()
  t=delta.groupby(a.date).agg(['sum','size']).values
  z=t[rng.integers(len(t),size=(3000,len(t)))].sum(axis=1)
  diff.append([panel,name,k,len(a),delta.mean(),*np.quantile(z[:,0]/z[:,1],[.025,.975])])
 for cut in [300,600,1000]:
  y=g[name]<cut
  for k in ['fusion','profile','loose','tight','lcl','fallback']:
   p=g[k]<cut
   counts.append([panel,name,k,cut,len(g),y.sum(),p.sum(),(p&y).sum(),(p&~y).sum(),(~p&y).sum(),(~p&~y).sum(),(y&g[k].isna()).sum()])
for panel,g in [('all',d),('exact',d[d.offset==0]),('knownTop',d[d.cth>=0]),('unbounded',d[d.bounded==0]),('low600',d[d.observed<600]),*d.groupby(d.date.str[:4]),*d.groupby('site')]:
 for name in ['observed','ceiling']:compare(panel,g,name)
r=pd.DataFrame(stats,columns='panel target model available n days bias mae medae rmse within300 pred_median obs_median'.split())
r.to_csv(out/'errors.csv',index=False)
pd.DataFrame(counts,columns='panel target model threshold n events predicted tp fp fn tn missed_no_estimate'.split()).to_csv(out/'counts.csv',index=False)
pd.DataFrame(diff,columns='panel target model n mae_delta_vs_lcl lo hi'.split()).to_csv(out/'paired.csv',index=False)
print(r[r.panel=='all'].round(3).to_string(index=False))
# Year and airport held out. Does reducing the LCL bias also improve on a constant?
a=d.dropna(subset=['observed']).copy()
ev=a[a.date.str.startswith('2026')].copy()
for site in ev.site.unique():
 train=a[(a.site!=site)&a.date.str.startswith('2025')]
 assert len(train)>0
 j=ev.site==site
 ev.loc[j,'constant']=train.observed.median()
 ev.loc[j,'corrected']=(ev.loc[j,'lcl']+(train.observed-train.lcl).median()).clip(lower=0)
ev.to_csv(out/'transfer_predictions.csv',index=False)
res=[]
for site,g in [('all',ev),*ev.groupby('site')]:
 for k in ['constant','lcl','corrected']:
  err=g[k]-g.observed
  rec=[site,k,len(g),err.mean(),err.abs().mean(),np.median(abs(err)),(err.abs()<=300).mean()]
  for ref in ['constant','lcl']:
   t=(err.abs()-(g[ref]-g.observed).abs()).groupby(g.date).agg(['sum','size']).values
   h=t[rng.integers(len(t),size=(3000,len(t)))].sum(1)
   rec.extend(np.quantile(h[:,0]/h[:,1],[.025,.975]))
  res.append(rec)
pd.DataFrame(res,columns='site model n bias mae medae within300 vsConstantLo vsConstantHi vsLclLo vsLclHi'.split()).to_csv(out/'transfer.csv',index=False)
