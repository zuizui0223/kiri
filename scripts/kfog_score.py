"""Kyushu 2024: surface fog (FG and visibility), no species or observed weather predictors."""
import numpy as np,pandas as pd,os
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
out=Path("out");out.mkdir(exist_ok=True)
obs=pd.read_csv("in/obs.csv.gz",parse_dates=["valid"])
obs=obs[~obs.station.isin(['RJOI','RJDC','RJOF','RJOZ'])].copy()
obs['utc']=obs.valid.dt.round('h')
obs['gap']=(obs.valid-obs.utc).abs().dt.total_seconds()
obs=obs[(obs.gap<=600)&obs.utc.dt.hour.isin([0,6,18,21])&(obs.utc.dt.year==2024)]
obs=obs.sort_values("gap").drop_duplicates(["station","utc"])
print('RAW',obs.groupby('station').fog.agg(['size','count','sum']))
print('RJFG missing examples',obs.loc[(obs.station=='RJFG')&obs.fog.isna(),'metar'].head(4).tolist())
clear=obs.metar.fillna('').str.split(' RMK').str[0].str.contains(r'\bCAVOK\b') & obs.fog.isna()
print('CAVOK recoded',clear.sum())
obs.loc[clear,'fog']=0.
# Recover prevailing visibility in metres after wind and optional variable direction.
from japan_weather_pilot import label
# RJFG ends in FG: exclude ICAO station identifiers from weather tokens.
obs.metar=obs.metar.str.replace(r'^((?:METAR |SPECI )?)(RJ[A-Z]{2})\s+', 'METAR ',regex=True)
assert label(6.21,'METAR 270000Z 10013KT 070V130 9999 FEW010')==0
assert label(.25,'METAR 270000Z 10013KT 0400 FG')==1
obs['fog']=[label(v,m) for v,m in zip(obs.vsby,obs.metar)]
obs.loc[clear,'fog']=0.
vis=pd.to_numeric(obs.metar.str.split(" RMK").str[0].str.extract(r'\b(?:VRB|\d{3})\d{2,3}(?:G\d{2,3})?(?:KT|MPS)\s+(?:\d{3}V\d{3}\s+)?(\d{4})(?:NDV)?\b',expand=False),errors='coerce')
take=vis.notna()
obs.loc[take,'fog']=[label(v/1609.344,m) for v,m in zip(vis[take],obs.metar[take])]
assert obs[obs.station=='RJFG'].fog.count()>650
quality=obs.groupby('station').fog.agg(['size','count','sum']).reset_index()
quality['keep']=(quality['count']>=650)&(quality['count']>=.8*quality['size'])
print('BEGINquality');print(quality.to_csv(index=False));print('ENDquality')
quality.to_csv(out/'quality.csv',index=False)
obs=obs[obs.station.isin(quality.loc[quality.keep,'station'])].dropna(subset=['fog'])
d=obs[['station','utc','fog','lat','lon']].copy().sort_values(['station','utc']).reset_index(drop=True)
d['utc']=d.utc.dt.tz_localize(None)
assert len(d)>3000 and d.fog.sum()>5
print(d.groupby('station').fog.agg(['size','sum']))
d['hour']=(d.utc.dt.hour+9)%24
d['early']=d.hour.isin([3,6]).astype(float)
def build():
 from global_land_mask import globe
 import rasterio as rio
 tiles={}
 def terrain(x,y):
  z=np.zeros(x.shape)
  for i,j in set(zip(np.floor(x).astype(int),np.floor(y).astype(int))):
   take=(np.floor(x)==i)&(np.floor(y)==j)
   if (i,j) not in tiles:
    name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
    import requests
    url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
    for k in range(4):
     r=requests.get(url,timeout=45)
     if r.ok or r.status_code==404:break
    if r.status_code==404:tiles[i,j]=None
    else:
     r.raise_for_status()
     with rio.MemoryFile(r.content) as m,m.open() as ds:tiles[i,j]=(ds.read(1),ds.transform)
   if tiles[i,j] is not None:
    a,tr=tiles[i,j];z[take]=a[tuple(np.clip(ix,0,n-1) for ix,n in zip(rio.transform.rowcol(tr,x[take],y[take]),a.shape))]
  return z

 for station,g in d.groupby('station'):
  b=g.iloc[0];x,y=b.lon,b.lat
  zz=terrain(np.array([x]),np.array([y]))[0]
  d.loc[g.index,'z']=zz
 for part in range(10):
  with np.load(f'in/profile{part}.npz') as f,np.load(f'in/surface{part}.npz') as s:
   times=f['t'];assert np.array_equal(times,s['t'])
   p=f['data']
   g=d[d.utc.isin(pd.DatetimeIndex(times))]
   t=times.searchsorted(g.utc.to_numpy('datetime64[h]'))
   assert np.array_equal(times[t],g.utc.to_numpy('datetime64[h]'))
   y=(g.lat.values-f['lat'][0])*4;x=(g.lon.values-f['lon'][0])*4
   j=y.astype(int);i=x.astype(int)
   mci=below=0
   fields=np.stack([s['v'+str(k)] for k in range(7)])
   met=0
   for dy in [0,1]:
    for dx in [0,1]:
     w=(1-abs(y-j-dy))*(1-abs(x-i-dx))
     met=met+fields[:,t,j+dy,i+dx]*w
     H=p[t,0,j+dy,i+dx,::-1];C=p[t,1,j+dy,i+dx,::-1]
     mci=mci+w*np.array([np.interp(z,h,c,right=np.nan) for z,h,c in zip(g.z,H,C)])
     below=below+w*(g.z.values<H[:,0])
   d.loc[g.index,['T','Td','u','v','blh','lcc','rain']]=met.T
   d.loc[g.index,'mci']=mci
   d.loc[g.index,'below']=below
 for station,g in d.groupby('station'):
  b=g.iloc[0];x,y=b.lon,b.lat
  speed=np.hypot(g.u,g.v).values
  theta=np.arange(16)*np.pi/8
  along=np.arange(1,81)
  dx=1/(111*np.cos(np.radians(y)));dy=1/111
  X=x-np.outer(g.u.values/np.maximum(speed,.01),along)*dx
  Y=y-np.outer(g.v.values/np.maximum(speed,.01),along)*dy
  d.loc[g.index,'sea']=globe.is_ocean(Y,X).mean(axis=1)
  zz=terrain(np.array([x]),np.array([y]))[0]
  ring=terrain(x+np.cos(theta)*3*dx,y+np.sin(theta)*3*dy)
  upstream=terrain(X[:,:5].ravel(),Y[:,:5].ravel()).reshape(len(g),5)
  d.loc[g.index,'z']=zz
  d.loc[g.index,'bowl']=np.median(ring)-zz
  d.loc[g.index,'rise']=zz-upstream.mean(axis=1)


build()
d['rain']=np.maximum(d.rain*1000,0)
d['dep']=np.maximum(d['T']-d.Td,0)
d['speed']=np.hypot(d.u,d.v)
d['lograin']=np.log1p(d.rain)
d['logblh']=np.log1p(d.blh.clip(lower=0))
d['sat']=np.exp(-d.dep/2)
d['valley']=d.sat*d.early*np.exp(-d.speed/3)*d.bowl.clip(0,200)/200
d['marine']=d.sat*d.sea*np.minimum(d.speed/4,1)
d['lift']=d.sat*d.rise.clip(0,200)/200*np.minimum(d.speed/4,1)
d['wetcloud']=d.lcc*d.sat
assert d.notna().all().all(),d.isna().sum()
d.to_csv(out/'sample.csv.gz',index=False)
from sklearn.model_selection import LeaveOneGroupOut
base=['mci','early']
met=base+['lcc','dep','speed','logblh','lograin','sat','wetcloud']
models={'MCI':base,'weather':met,'terrain':met+['valley','marine','lift']}
for k in ['valley','marine','lift']:models[k+'Only']=met+[k]
for k,cols in models.items():
 X=d[cols].values
 for tr,te in LeaveOneGroupOut().split(X,d.fog,d.station):
  scale=StandardScaler().fit(X[tr])
  model=LogisticRegression(max_iter=1000).fit(scale.transform(X[tr]),d.fog.values[tr])
  d.loc[te,k]=model.predict_proba(scale.transform(X[te]))[:,1]
d.to_csv(out/'predictions.csv.gz',index=False)
def export(name,tab):
 tab.to_csv(out/(name+'.csv'),index=False)
 print('BEGIN'+name)
 print(tab.to_csv(index=False,float_format='%.7g'))
 print('END'+name)
sites=d.groupby('station').agg(n=('fog','size'),events=('fog','sum'),height=('z','first'),below=('below','mean'),observed=('fog','mean'),raw=('mci','mean'),MCI=('MCI','mean'),weather=('weather','mean'),terrain=('terrain','mean'),early=('early','sum')).reset_index()
export('sites',sites)
def loss(g,k):
 return -np.log(np.where(g.fog,g[k],1-g[k]).clip(1e-12)).sum()
spatial=[]
rows=[]
for sample,q in [('all',d),('dry',d[d.rain<.1]),('early',d[d.early==1]),('day',d[d.early==0]),('mainland',d[~d.station.isin(['RJFG','RJFC','RJFE','RJDB'])]),('noRJFG',d[d.station!='RJFG']),('regular',d[d.station.isin(sites.station[sites.n>=1400])])]:
 if q.fog.nunique()<2:continue
 gs=list(q.groupby('station'))
 for k in models:
  pred=q[k]
  m=q.groupby('station')[['fog',*models]].mean()
  for ref in (['MCI','weather'] if k=='terrain' else ['MCI'] if k in ['MCI','weather'] else ['weather']):
   a,b=np.array([[loss(g,ref),loss(g,k)] for _,g in gs]).T
   w=np.random.default_rng(71).multinomial(len(a),np.ones(len(a))/len(a),5000)
   low,high=np.percentile(100*(1-w@b/(w@a)),[2.5,97.5])
   delta=100*((m.fog-m[ref]).abs()-(m.fog-m[k]).abs()).values
   ci=np.percentile(w@delta/len(delta),[2.5,97.5])
   spatial.append([sample,k,ref,len(delta),delta.mean(),*ci,(delta>0).sum(),spearmanr(m.fog,q.groupby('station').mci.mean()).statistic])
   rows.append([sample,k,ref,len(q),int(q.fog.sum()),len(m),roc_auc_score(q.fog,pred),average_precision_score(q.fog,pred),b.sum()/len(q),100*(1-b.sum()/a.sum()),low,high,sum(b<a),100*(m.fog-m[k]).abs().mean(),spearmanr(m.fog,m[k]).statistic])
export('metrics',pd.DataFrame(rows,columns='sample model ref n fg stations auc ap logloss gain lo hi wins mae_pp rho'.split()))
export('spatial',pd.DataFrame(spatial,columns='sample model ref stations mae_decrease_pp lo hi wins raw_mci_rho'.split()))
export('hours',d.groupby('hour').agg(n=('fog','size'),fg=('fog','sum'),sites=('station','nunique'),observed=('fog','mean'),MCI=('MCI','mean'),terrain=('terrain','mean')).reset_index())
