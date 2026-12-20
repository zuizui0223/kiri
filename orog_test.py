import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import spearmanr
out=Path('out');out.mkdir(exist_ok=True)
met=pd.read_csv('feat/weather.csv.gz',dtype={'key':str},parse_dates=['time'])
meta=pd.read_csv('feat/meta.csv',dtype={'key':str}).set_index('key')
def read(folder,field):
 a=pd.read_csv('obs/'+folder+'.csv.gz',dtype={'key':str,'MESS_DATUM':str})
 a['time']=pd.to_datetime(a.MESS_DATUM,format='%Y%m%d%H')
 return a.set_index(['key','time'])[field].astype(float).replace(-999,np.nan)
g=met.set_index(['key','time']).join(read('visibility','V_VV')).join(read('weather_phenomena','WW')).join(read('precipitation','R1')).join(read('air_temperature','RF_TU')).reset_index()
assert len(g)==len(met)
g['low']=(g.V_VV<1000).where(g.V_VV>=0)
g['dry']=(g.low.eq(True)&g.R1.lt(.1)).where(g.low.notna()&g.R1.ge(0))
g['fog']=(g.dry.eq(True)&g.RF_TU.ge(95)).where(g.dry.notna()&g.RF_TU.between(0,100))
g['coded']=(g.WW.isin([130,135])&g.low.eq(True)).where(g.WW.ge(0)&g.low.notna())
for field in ['low','dry','fog','coded']:g[field]=g[field].astype(float)
g['month']=g.time.dt.month
g['wx']=g.speed*g.exposure
g['hit']=g.base<=g.key.map(meta.z)
g['wet']=g.duration/3
g.groupby(['key',g.time.dt.hour])[['low','dry','fog']].count().to_csv(out/'coverage.csv')
metrics=[];panels=[]
def test(outcome,hours,limit=.8):
 a=g[g.time.dt.hour.isin(hours)].dropna(subset=[outcome])
 r=a.groupby('key').time.size()
 k=r[(r>=365*len(hours)*limit)&(a.groupby('key').month.nunique()>=10)].index
 if len(k)<3:return
 a=a[a.key.isin(k)]
 shared=a.groupby('time').key.transform('size')==len(k)
 print(outcome,hours,len(k),a[shared].time.nunique())
 for subset,b in [('common',a[shared]),('available',a)]:
    if b.time.nunique()<60:continue
    s=b.groupby('key').agg(n=('time','size'),obs=(outcome,'mean'),mci=('mci','mean'),below=('below','mean'),wx=('wx','sum'),speed=('speed','sum'),cloud=('contact','mean'),base_sd=('base','std'),base_mean=('base','mean'),sat=('wet','mean')).join(meta[['name','z','relief','sep','x','y']])
    s['terrain']=s.wx/s.speed
    testname=outcome+'_'+''.join(map(str,hours))+'_'+subset
    s['test']=testname
    for model,score in [('old',0),('terrain_only',s.terrain),('cloud_only',2*s.cloud),('sat_only',2*s.sat),('joint',s.terrain+2*s.cloud+2*s.sat)]:
        p=s.mci*np.exp(score)
        p=p*s.mci.mean()/p.mean()
        assert abs(p.mean()-s.mci.mean())<1e-10 and p.max()<=1
        s[model]=p
        y=s.obs
        e=p-y
        metrics.append(dict(test=testname,model=model,n=len(s),times=b.time.nunique(),obs=y.mean(),mean=p.mean(),obs_sd=y.std(),sd=p.std(),mae=e.abs().mean(),rmse=np.sqrt((e**2).mean()),center_mae=(e-e.mean()).abs().mean(),rho=spearmanr(y,p).statistic))
    panels.append(s)
for target in ['fog','dry','low']:
 for hours in [[6,12],[6],[12]]:test(target,hours)
test('coded',[6,12],.5)
s=pd.concat(panels)
s.to_csv(out/'station.csv')
a=pd.DataFrame(metrics)
a.to_csv(out/'metrics.csv',index=False)
print(a[a.model.isin(['old','joint'])].round(5).to_string(index=False))

from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
outcomes=[]
for label,b in s.groupby('test'):
 if not label.endswith('_common'):continue
 lat,lon=np.radians(b.y.to_numpy()),np.radians(b.x.to_numpy())
 km=12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
 clusters=fcluster(linkage(squareform(km,checks=False),method='complete'),200,criterion='distance')
 for num,r in b.groupby(clusters):
    if len(r)<3:continue
    for model in ['old','joint']:
        v=r[model];y=r.obs
        e=v-y
        outcomes.append(dict(test=label,group=num,keys=' '.join(r.index),n=len(r),model=model,obs_sd=y.std(),sd=v.std(),mae=e.abs().mean(),center_mae=(e-e.mean()).abs().mean(),rho=spearmanr(y,v).statistic))
pd.DataFrame(outcomes).to_csv(out/'groups.csv',index=False)

b=s[s.test=='fog_612_common'].copy()
assert len(b)==33 and (b.n==552).all()
lat,lon=np.radians(b.y.to_numpy()),np.radians(b.x.to_numpy())
km=12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
b['region']=fcluster(linkage(squareform(km,checks=False),method='complete'),200,criterion='distance')
b.to_csv(out/'main.csv')
def calc(g):
 y=g.obs
 def stats(p):
    return np.array([abs(y.std()-p.std()),abs(p-y).mean(),spearmanr(y,p).statistic])
 return (stats(g.old)-stats(g.joint))*[1,1,-1]
leave=pd.DataFrame([calc(b[b.region!=i]) for i in sorted(b.region.unique())],columns=['sd_error_gain','mae_gain','rho_gain'],index=sorted(b.region.unique()))
leave.to_csv(out/'leave.csv')
print(leave)
print(b[['name','obs','old','joint','sat','terrain','cloud','below']].round(4).to_string())
