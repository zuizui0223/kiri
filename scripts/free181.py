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
from scipy.optimize import isotonic_regression
assert len(p.groupby(keys))==240*len(s) and not p.duplicated(keys+['level']).any()
s.loc[s.panel=='JP','massif']=s.loc[s.panel=='JP','name'].replace({'TAKAYAMA':'Hida','MATSUMOTO':'Hida','MATSUMOTO AP':'Hida','IIDA':'Ina','SUWA':'Ina'})
p=p.join(s.elev,on='sid')
p['surface']=p.geopotential_at_surface/9.80665
p['distance']=(p.z-p.elev).abs()
p=p[p.z>=p.surface-5].sort_values('distance').drop_duplicates(keys)
assert len(p)==240*len(s)
# Fixed lapse-rate and hydrostatic pressure, conserve total water in parcel.
dz=p.elev-p.z
T=p.temperature-0.0065*dz
P=p.level*np.exp(-9.80665*dz/(287.05*(T+p.temperature)*0.5))
es=6.112*np.exp(17.67*(T-273.15)/(T-29.65))
qs=.622*es/(P-.378*es)
liquid=p.specific_cloud_liquid_water_content.clip(lower=0)
p['sat']=np.clip((p.specific_humidity/qs-.85)/.15,0,1)
p['liq']=p.sat*(1-np.exp(-1e5*(liquid+p.specific_humidity-qs).clip(lower=0)))
p['water']=np.log1p(100000*p.specific_cloud_liquid_water_content.clip(lower=0))
p['humid']=np.clip((p.rh-70)/30,0,1)
p['base']=np.exp(-np.maximum(p.surface+p.cloud_base_height-p.elev,0)/200).fillna(0)
p['near']=(p.distance<=200).astype(float)
p['height_weight']=np.exp(-np.maximum(p.distance-200,0)/300)
p['water']*=p.height_weight
p['humid']*=p.height_weight
p['contact']=p.base*p.humid*(1-np.exp(-p.water))
flow=pd.concat([read(x) for x in sorted(Path('flow').glob('flow*.csv.gz'))],ignore_index=True)
flow['t']=pd.to_datetime(flow.t,utc=True,format="ISO8601")
p=p.merge(flow,on=keys,validate='one_to_one').join(s.K,on='sid')
assert len(p)==240*len(s) and p.upcloud.notna().all()
# Relative proxies, not event labels or reconstructed local observations.
wet=np.exp(-np.maximum(0,p.temp-p.dew)/2)
shelter=np.clip((p.ring-p.elev)/400,0,1)
cooling=np.clip((p.prev-p.temp)/3,0,1)
stable=np.clip((p.temperature-p.temp)/3,0,1)
rise=np.clip((p.elev-p.upz)/500,0,1)
p['surface_contact']=p.K*p.base*(p.sat+p.liq)/2
p['pooling']=wet*np.exp(-p.speed/3)*(.25+.75*shelter)*(.5*cooling+.5*stable)
p['transport']=(1-np.exp(-1e5*p.upcloud.clip(lower=0)))*np.clip(p.speed/6,0,1)*(.25+.75*rise)*wet
factors=['surface_contact','pooling','transport']
a=pd.read_csv('ap/data.csv.gz',dtype=str)
a['sid']=a.station
a['t']=pd.to_datetime(a.valid,utc=True)
vis=pd.to_numeric(a.vsby,errors='coerce')*1609.344
a['fog']=((vis<1000)&a.metar.str.contains(r'\bFG\b',na=False)).astype(float).where(vis.notna())
g=pd.concat([read(x) for x in Path('truth').glob('truth_*.csv.gz')])
g['t']=pd.to_datetime(g.t,utc=True,errors='coerce')
g=pd.concat([g[keys+['fog']],a[keys+['fog']]],ignore_index=True)

for u in [g,p]:
 u['local']=u.t+pd.Timedelta(hours=9)
 u['month']=u.local.dt.strftime('%Y-%m')
 u['hour']=u.local.dt.hour
g=g[g.sid.isin(s.index)&g.local.dt.month.between(5,10)&(g.t.dt.minute==0)&(g.local>='2023-08-01')&(g.local<'2025-11-01')].dropna(subset=['fog']).drop_duplicates(keys)
g['sampled']=g.local.dt.day.isin([3,10,17,24])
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

def allocate(k,m,w):
 # Project local weights, add strictly monotone Kiri component.
 unique,i=np.unique(k,return_inverse=True)
 n=np.bincount(i)
 z=isotonic_regression(np.bincount(i,weights=w)/n,weights=n).x[i]
 z=.5*z/z.mean()+.5*k/k.mean()
 v=m+(z-1)*min(m,(100-m)/max(1e-10,z.max()-1))
 assert abs(v.mean()-m)<1e-8 and np.all(np.sign(np.subtract.outer(k,k))==np.sign(np.subtract.outer(v,v)))
 return v
scores=[];details=[];pairs=[];folds=[]
for panel,period,hours in [('JP','day',[9,12,15]),('JP','dawn',[6]),('JP','pooled',[6,9,12,15]),('airport','day',[9,12,15])]:
 d=s[(s.panel==panel)&s.K.notna()&(s.massif!='outside')].copy()
 obs=g[g.hour.isin(hours)]
 for label,flag in [('matched',True),('other',False)]:
  r=obs[obs.sampled==flag]
  d[label]=100*r.groupby(['sid','month']).fog.mean().groupby('sid').mean()
  d[label+'_months']=r.groupby('sid').month.nunique()
  d[label+'_events']=r.groupby('sid').fog.sum()
  d[label+'_n']=r.groupby('sid').size()
 d=d[(d.matched_months>=12)&(d.matched_n>=30*len(hours))&(d.other_months>=12)]
 if 6 in hours:
  d=d[d.index.isin(obs[obs.hour.eq(6)&obs.sampled].groupby('sid').filter(lambda x:x.month.nunique()>=12).sid)]
 q=p[p.hour.isin(hours)].merge(obs[keys],on=keys,validate='one_to_one')
 d=d.join(q.groupby(['sid','month'])[['water','humid','base','sat','liq','distance']+factors].mean().groupby('sid').mean())
 d=d.reset_index()
 P=np.radians(d[['lat','lon']].values)
 D=6371*np.hypot(P[:,0,None]-P[:,0],(P[:,1,None]-P[:,1])*np.cos((P[:,0,None]+P[:,0])/2))
 models=['ERA','RHbase','regional','rank','corrected','free','fitted','contact_only','valley_only','flow_only','no_contact','no_valley','no_flow']
 for radius in [125,0]:
  context=dict(panel=panel,period=period,radius=radius)
  y=d.matched.to_numpy()
  pred={k:np.full(len(d),np.nan) for k in models}
  for group,ix in d.groupby('massif').indices.items():
   # Remove whole neighbouring groups when any site lies within the buffer.
   blocked=d.massif[D[ix].min(0)<=radius]
   tr=np.where(~d.massif.isin(blocked))[0]
   train=d.iloc[tr].groupby('massif')[['humid','base','matched']].mean()
   assert len(train)>=2
   for key,cols in [('ERA',['water','humid','base']),('RHbase',['humid','base'])]:
    pred[key][ix]=fit(d[cols].values,y,tr,ix)
   X=np.vstack([train[['humid','base']].values,d.iloc[ix][['humid','base']].mean().values])
   m=fit(X,train.matched.values,np.arange(len(train)),[len(train)])[0].clip(.0001,99.9999)
   a=d.iloc[ix]
   pred['regional'][ix]=m
   pred['rank'][ix]=m*a.K.values/a.K.mean()
   pred['corrected'][ix]=allocate(a.K.values,m,(.1+a.sat+a.liq).values)
   # Normalize components separately per group. Flat 0.01 offset bounds rare-event leverage.
   rel=(a[factors]+.01)/(a[factors].mean()+.01)
   for key,which in [('free',factors),('contact_only',factors[:1]),('valley_only',factors[1:2]),('flow_only',factors[2:]),('no_contact',factors[1:]),('no_valley',factors[::2]),('no_flow',factors[:2])]:
    pred[key][ix]=m*rel[which].mean(axis=1).values
    assert abs(pred[key][ix].mean()-m)<1e-8 and pred[key][ix].max()<=100
   pred['fitted'][ix]=fit(d[['water','humid','base']+factors].values,y,tr,ix)
   folds.append(dict(**context,massif=group,n_test=len(ix),n_train=len(tr),train_groups=len(train),mean=m))
  assert np.isfinite(list(pred.values())).all()
  details.append(d.assign(**context,**pred))
  for tag in ['matched','other']:
   v=d[tag].values
   for name,x in pred.items():
    rows=[]
    for group,ix in d.groupby('massif').indices.items():
     for i in ix:
      for j in ix:
       if i<=j or v[i]==v[j]:continue
       rows.append(dict(**context,target=tag,model=name,massif=group,a=d.name[i],b=d.name[j],correct=.5+.5*np.sign((x[i]-x[j])*(v[i]-v[j]))))
    pairs.extend(rows)
    scores.append(dict(**context,target=tag,model=name,n=len(d),groups=d.massif.nunique(),events=d[tag+'_events'].sum(),reports=d[tag+'_n'].sum(),mae=np.abs(v-x).mean(),gap_mae=np.mean([abs((v[i]-v[j])-(x[i]-x[j])) for ix in d.groupby('massif').indices.values() for i in ix for j in ix if i>j]),rho=rho(v,x),pairs=len(rows),informative=len(set(r['massif'] for r in rows)),concordance=np.mean([r['correct'] for r in rows]) if rows else np.nan))
cols=['panel','period','radius','massif','name','elev','K','distance','sat','liq','matched','other']+factors+models
for k,t in dict(scores=pd.DataFrame(scores),predictions=pd.concat(details)[cols],folds=pd.DataFrame(folds),pairs=pd.DataFrame(pairs)).items():
 t.to_csv(out/(k+'.csv'),index=False)
print(pd.DataFrame(scores).query("radius==125 and model in ['ERA','corrected','free','fitted']").round(4).to_string(index=False))
