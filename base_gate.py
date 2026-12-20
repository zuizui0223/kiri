import runpy
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr,rankdata
from scipy.special import logit,expit
d=pd.read_csv('dem/sites.csv',dtype={'key':str})
terrain=np.load('dem/terrain.npz')
relief20=np.ptp(np.column_stack([d.center,terrain['ring'][:,:,terrain['rr']<=20].reshape(len(d),-1)]),axis=1)
d['ok']=(relief20>=300)&(d.relief<200)&((d.center-d.z).abs()<=100)
d.to_csv('dem/sites.csv',index=False)
runpy.run_path('orog_features.py')
Path('out').rename('feat')
runpy.run_path('orog_obs.py')
Path('out').rename('obs')
out=Path('out')
out.mkdir()

met=pd.read_csv('feat/weather.csv.gz',dtype={'key':str},parse_dates=['time'])
meta=pd.read_csv('feat/meta.csv',dtype={'key':str}).set_index('key')
def read(folder,field):
 a=pd.read_csv('obs/'+folder+'.csv.gz',dtype={'key':str,'MESS_DATUM':str})
 a['time']=pd.to_datetime(a.MESS_DATUM,format='%Y%m%d%H')
 return a.set_index(['key','time'])[field].astype(float).replace(-999,np.nan)
g=met.set_index(['key','time']).join(read('visibility','V_VV')).join(read('precipitation','R1')).join(read('air_temperature','RF_TU')).reset_index()
assert len(g)==len(met)
g['low']=(g.V_VV<1000).where(g.V_VV>=0)
g['dry']=(g.low.eq(True)&g.R1.lt(.1)).where(g.low.notna()&g.R1.ge(0))
g['fog']=(g.dry.eq(True)&g.RF_TU.ge(95)).where(g.dry.notna()&g.RF_TU.between(0,100))
g['fog']=g.fog.astype(float)
g['month']=g.time.dt.month
g['wx']=g.speed*g.exposure
g['hit']=g.base<=g.key.map(meta.z)
g['wet']=g.duration/3
g.groupby(['key',g.time.dt.hour])[['low','dry','fog']].count().to_csv(out/'coverage.csv')

old=pd.read_csv('results/orog/main.csv',dtype={'key':str})
def distances(a,b):
 lat,lon=np.radians(a.y.values[:,None]),np.radians(a.x.values[:,None])
 y,x=np.radians(b.y.values),np.radians(b.x.values)
 return 12742*np.arcsin(np.sqrt(np.sin((lat-y)/2)**2+np.cos(lat)*np.cos(y)*np.sin((lon-x)/2)**2))
def regions(a):
 return fcluster(linkage(squareform(distances(a,a),checks=False),method='complete'),200,criterion='distance')
def regress(x,y,target):
 mu=x.mean(0);sd=x.std(0)+1e-6
 X=(x-mu)/sd
 return y.mean()+(target-mu)/sd@np.linalg.solve(X.T@X+4*np.eye(X.shape[1]),X.T@(y-y.mean()))
def features(b):
 return [np.log(b.mci.mean()+.001),np.log(b.mci.std()+.001),b.terrain.std()]
rows=[];stations=[]
valid=g.dropna(subset='fog')
counts=valid.groupby('key').time.size()
keys=counts[(counts>=584)&(valid.groupby('key').month.nunique()>=10)].index
m=meta.loc[keys].copy()
for cluster,b in m.groupby(regions(m)):
 if len(b)<3:continue
 v=valid[valid.key.isin(b.index)]
 v=v[v.groupby('time').key.transform('size')==len(b)]
 if v.time.nunique()<365:continue
 b=b.join(v.groupby('key').agg(obs=('fog','mean'),mci=('mci','mean'),wx=('wx','sum'),speed=('speed','sum')))
 b['terrain']=b.wx/b.speed
 train=old[distances(old,b).min(1)>100].copy()
 panels=[a for _,a in train.groupby(regions(train)) if len(a)>=3]
 if len(panels)<2:continue
 X=np.array([features(a) for a in panels]);T=np.array(features(b))
 mean=expit(regress(X[:,0:1],np.array([logit(np.clip(a.obs.mean(),.001,.999)) for a in panels]),T[:1]))
 # Equal weight across stations and timestamps. Cloud-free columns contribute zero.
 base=v.base.to_numpy()
 proxy=np.array([(base<=alt).mean() for alt in b.z])
 normalized=proxy*b.mci.mean()/max(proxy.mean(),1e-12)
 scale=np.std(normalized,ddof=1)/max(b.mci.std(),1e-12)
 b['cloud_proxy']=normalized
 b['gate']=scale
 b['observed_ratio']=b.obs.std()/b.mci.std()
 score=rankdata(b.mci*np.exp(b.terrain))
 score=(score-score.mean())/score.std(ddof=1)
 amplitude=min(scale*b.mci.std(),mean/max(-score.min(),1e-8),(1-mean)/max(score.max(),1e-8))
 b['new']=mean+amplitude*score
 b['region']=cluster
 stations.append(b)
 for name,p in [('mci',b.mci),('calibration',mean+b.mci-b.mci.mean()),('wind',mean+min(b.mci.std(),mean/max(-score.min(),1e-8),(1-mean)/max(score.max(),1e-8))*score),('new',b.new)]:
    y=b.obs.astype(float)
    rows.append(dict(region=cluster,n=len(b),hours=v.time.nunique(),train=len(train),train_regions=len(panels),scale=scale,model=name,mae=(p-y).abs().mean(),center=((p-p.mean())-(y-y.mean())).abs().mean(),rho=spearmanr(p,y).statistic,sd=p.std(),obs_sd=y.std(),sd_error=abs(p.std()-y.std())))
r=pd.DataFrame(rows)
print(r.to_string(index=False));r.to_csv(out/'regions.csv',index=False)
pd.concat(stations).to_csv(out/'stations.csv')
print(r.groupby('model')[['mae','center','rho','sd_error']].mean())
