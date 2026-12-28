"""V1.8.1 to observed daytime fog. No Taiwan extrapolation or case sampling."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio
from scipy.stats import spearmanr,rankdata
from scipy.optimize import nnls
out=Path('results');out.mkdir(exist_ok=True)
def read(f):return pd.read_csv(f,dtype={'sid':str})
s=read('st/stations.csv').query("country=='JP'").copy()
s['panel']='JP'
b=read('wx/sites.csv').rename(columns={'station':'sid'})
b=b.drop(columns=['near','radius'])
b['panel']='airport';b['name']=b.sid
s=pd.concat([s,b],ignore_index=True).set_index('sid')
assert len(s)==72 and s.index.is_unique
with rasterio.open("map/kiri_slope_cloud_500m_total_estimate.tif") as ds:
 def sample(row):
  i,j=ds.index(row.lon,row.lat)
  w=ds.read(ds.descriptions.index("total_low_cloud_estimate")+1,window=((i-1,i+2),(j-1,j+2)),masked=True)
  return w.mean()*1e-4 if w.count()>=4 else np.nan
 s['K']=s.apply(sample,axis=1)
assert s.K.dropna().between(0,1).all()
p=pd.concat([read(x) for x in sorted(Path('profiles').glob('profile*.csv.gz'))],ignore_index=True)
p['t']=pd.to_datetime(p.t,utc=True)
keys=['sid','t']
assert len(p.groupby(keys))==180*len(s) and not p.duplicated(keys+['level']).any()
p=p.join(s.elev,on='sid')
p['surface']=p.geopotential_at_surface/9.80665
p['distance']=(p.z-p.elev).abs()
p=p[p.z>=p.surface-5].sort_values('distance').drop_duplicates(keys)
assert len(p)==180*len(s)
p['water']=np.log1p(100000*p.specific_cloud_liquid_water_content.clip(lower=0))
p['humid']=np.clip((p.rh-70)/30,0,1)
p['base']=np.exp(-np.maximum(p.surface+p.cloud_base_height-p.elev,0)/200).fillna(0)
p['near']=(p.distance<=200).astype(float)
p['height_weight']=np.exp(-np.maximum(p.distance-200,0)/300)
p['water']*=p.height_weight
p['humid']*=p.height_weight
p['contact']=p.base*p.humid*(1-np.exp(-p.water))
p['season']=p.t.dt.strftime('%Y-%m')
q=p.groupby(['sid','season'])[['water','humid','base','contact','near']].mean().groupby('sid').mean()
s=s.join(q)
a=pd.read_csv('ap/data.csv.gz',dtype=str)
a['sid']=a.station
a['t']=pd.to_datetime(a.valid,utc=True)
vis=pd.to_numeric(a.vsby,errors='coerce')*1609.344
a['fog']=((vis<1000)&a.metar.str.contains(r'\bFG\b',na=False)).astype(float).where(vis.notna())
g=pd.concat([read(x) for x in Path('truth').glob('truth_*.csv.gz')])
g['t']=pd.to_datetime(g.t,utc=True,errors='coerce')
g=pd.concat([g[keys+['fog']],a[keys+['fog']]],ignore_index=True)
g=g[g.sid.isin(s.index)&g.t.dt.month.between(5,10)&g.t.dt.hour.isin([0,3,6])&(g.t.dt.minute==0)&(g.t>='2023-08-01')&(g.t<'2025-11-01')].drop_duplicates(keys).dropna()
paired=p.merge(g[keys],on=keys,validate='1:1')
s.update(paired.groupby(['sid','season'])[['water','humid','base','contact','near']].mean().groupby('sid').mean())
g['season']=g.t.dt.strftime('%Y-%m')
g['sampled']=g.t.dt.day.isin([3,10,17,24])
for tag,flag in [('matched',True),('other',False)]:
 a=g[g.sampled==flag]
 report=a.groupby('sid').fog.agg(['size','sum'])
 s[tag]=100*a.groupby(['sid','season']).fog.mean().groupby('sid').mean()
 s[tag+'_n']=report['size'];s[tag+'_events']=report['sum']
 s[tag+'_months']=a.groupby('sid').season.nunique()
s['eligible']=(s.K.notna()&(s.matched_n>=90)&(s.matched_months>=12))
print(s[s.panel=='JP'][['name','elev','K','near','matched_n','matched_events','matched_months','eligible']].to_string(index=False))
spec={'constant':[],'V181':['K'],'ERA':['water','humid','base'],'combined':['K','water','humid','base'],'K_water':['K','water'],'K_rh':['K','humid'],'K_base':['K','base'],'contact':['K','contact']}
score=[];detail=[];pairs=[];omit=[];compare=[]
def rho(x,y):
 return spearmanr(x,y).statistic if np.ptp(x)>1e-12 and np.ptp(y)>1e-12 else np.nan
def fit(X,y,train,test):
 if X.shape[1]==0:return np.full(len(test),y[train].mean())
 mu=X[train].mean(0);sd=X[train].std(0).clip(1e-8)
 Z=np.clip((X-mu)/sd,-3,3)
 # Nonnegative, shrink each standardized effect, unpenalized intercept.
 W=Z[train];W0=W.mean(0)
 A=np.vstack([W-W0,np.sqrt(len(train))*np.eye(X.shape[1])])
 B=np.r_[y[train]-y[train].mean(),np.zeros(X.shape[1])]
 beta=nnls(A,B)[0]
 return np.clip(y[train].mean()+(Z[test]-W0)@beta,0,100)
for panel in ['JP','airport']:
 d=s[(s.panel==panel)&s.eligible].copy()
 P=np.radians(d[['lat','lon']].values)
 D=6371*np.hypot(P[:,0,None]-P[:,0],(P[:,1,None]-P[:,1])*np.cos((P[:,0,None]+P[:,0])/2))
 y=d.matched.values
 assert len(d)>=5
 for radius in [125,0]:
  masks=[np.where(D[i]>radius)[0] for i in range(len(d))]
  assert min(map(len,masks))>=2
  pred={}
  for name,features in spec.items():
   X=d[features].values
   pred[name]=np.array([fit(X,y,tr,[i])[0] for i,tr in enumerate(masks)])
   if panel=='JP' and radius==125 and name in ('V181','ERA','combined'):
    for i in range(len(d)):
     for j in range(i):
      tr=np.where((D[i]>radius)&(D[j]>radius))[0]
      if len(tr)<2:continue
      pi,pj=fit(X,y,tr,[i,j])
      for tag in ['matched','other']:
       v=d[tag].values
       if not np.isfinite(v[[i,j]]).all() or v[i]==v[j]:continue
       pairs.append(dict(model=name,target=tag,n_train=len(tr),concordance=.5+.5*np.sign((v[i]-v[j])*(pi-pj))))
  if radius==125:
   detail.append(d[['name','panel','elev','K','near','matched_n','matched_events','matched','other_n','other_events','other']].assign(n_train=list(map(len,masks)),**pred))
  for tag in ['matched','other']:
   for group,idx in [('all',np.ones(len(d),bool)),('elev400',d.elev.values>=400),('elev800',d.elev.values>=800)]:
    ix=np.where(idx&(d[tag+'_months'].values>=12))[0]
    if len(ix)<3:continue
    obs=d[tag].values[ix]
    for k,val in pred.items():
     x=val[ix]
     score.append(dict(panel=panel,radius=radius,target=tag,group=group,model=k,n=len(ix),events=d[tag+'_events'].values[ix].sum(),reports=d[tag+'_n'].values[ix].sum(),mae=abs(x-obs).mean(),bias=(x-obs).mean(),rho=rho(x,obs),raw_kiri_rho=rho(d.K.values[ix],obs)))
    if radius==125 and panel=='JP' and group=='all':
     for ref in ['V181','ERA','constant']:
      x=pred['combined'][ix];b=pred[ref][ix]
      for i in range(len(ix)):
       m=np.arange(len(ix))!=i
       omit.append(dict(target=tag,ref=ref,omitted=d.name.values[ix[i]],mae=(abs(x-obs)-abs(b-obs))[m].mean(),rho=rho(x[m],obs[m])-rho(b[m],obs[m])))
      rng=np.random.default_rng(181);draw=rng.integers(len(ix),size=(10000,len(ix)))
      delta=abs(x-obs)-abs(b-obs)
      def boot(z):
       R=rankdata(z[draw],axis=1);R-=R.mean(1,keepdims=True)
       return R/np.where(np.linalg.norm(R,axis=1,keepdims=True)>0,np.linalg.norm(R,axis=1,keepdims=True),np.nan)
      lo,hi=np.quantile(delta[draw].mean(1),[.025,.975])
      rl,rh=np.nanquantile(((boot(x)-boot(b))*boot(obs)).sum(1),[.025,.975]) if ref!='constant' else (np.nan,np.nan)
      compare.append(dict(target=tag,ref=ref,delta=delta.mean(),lo=lo,hi=hi,wins=(delta<0).sum(),rho=rho(x,obs)-rho(b,obs),rho_lo=rl,rho_hi=rh))
for k,t in dict(metrics=pd.DataFrame(score),predictions=pd.concat(detail),paired=pd.DataFrame(compare),omit=pd.DataFrame(omit),pairs=pd.DataFrame(pairs).groupby(['target','model']).concordance.agg(['size','mean']).reset_index(),coverage=s[['name','panel','eligible','matched_n','matched_months','near']]).items():
 t.to_csv(out/(k+'.csv'),index=False)
print(pd.DataFrame(score).query("panel=='JP' and radius==125 and group=='all'").round(4).to_string(index=False))
