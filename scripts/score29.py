"""Sparse fog-contact diagnostics, no station-level coordinates in results."""
from pathlib import Path
import numpy as np,pandas as pd
from sat_contact import stages
from sklearn.metrics import average_precision_score,roc_auc_score
inp=Path('in');truth=Path('truth');stations='st/stations.csv'
out=Path('results');out.mkdir(exist_ok=True)
st = pd.read_csv(stations, dtype={"sid": str, "code": str})
f = pd.concat([pd.read_csv(x, dtype={"sid": str}) for x in sorted(inp.rglob("features_*.csv.gz"))])
f["t"] = pd.to_datetime(f.t, utc=True)
g = pd.concat([pd.read_csv(x, dtype={"sid": str}) for x in sorted(Path(truth).glob("truth_*.csv.gz"))])
g["t"] = pd.to_datetime(g.t, utc=True, errors="coerce")
g = g.dropna(subset=["t"]).sort_values("t")
m = pd.merge_asof(f.sort_values("t"), g, on="t", by="sid", direction="nearest", tolerance=pd.Timedelta("30min"))
m = m.merge(st[["sid", "name", "country", "elev"]], on="sid")
m = m[(m.l2 == 1) & (m.l1 == 1) & m.CloudMask.notna()].reset_index(drop=True)

assert len(m)==12040 and m.fog.count()==7113 and m.fog.sum()==112
def load(pattern):
 d=pd.concat([pd.read_csv(f,dtype={'sid':str}) for f in Path('aux').glob(pattern)],ignore_index=True)
 d['t']=pd.to_datetime(d.t,utc=True)
 return d
m=m.merge(pd.read_csv('aux/dem.csv',dtype={'sid':str}),on='sid',validate='m:1')
m['offset']=m.dem-m.elev
m['base']=m.cbh_era5+m.zsfc_era5
m['liquid']=stages(m).S1.astype(int)
def geom(d,z,top):
 return (d.liquid.eq(1)&(d.base<=z+100)&(top>=z-100)&(top>=d.base)).astype(int)
m['original']=stages(m).S2.astype(int)
m['station']=geom(m,m.elev,m.CldTopHght)
m['terrain']=geom(m,m.dem,m.CldTopHght)
m['median3']=geom(m,m['median'],m.CldTopHght)
m['highRH']=(m.rh>=98).astype(float).where(m.rh.notna())
rows=[];rates=[]
def score(d,panel,keys):
 for target in ['fog','highRH']:
  for sub,v in [('all',d),('JP',d[d.country=='JP']),('TW',d[d.country=='TW']),('aligned',d[d.offset.abs()<=100])]:
   a=v.dropna(subset=[target]+keys)
   if not len(a):continue
   for k in keys:
    y=a[target].values;x=a[k].values
    hit=int(np.sum(x*y));pos=int(y.sum());calls=int(x.sum())
    q=a.groupby('sid')[[target,k]].mean()
    rows.append(dict(panel=panel,target=target,subset=sub,model=k,n=len(y),stations=len(q),positive=pos,calls=calls,hits=hit,
       precision=hit/calls if calls else np.nan,recall=hit/pos if pos else np.nan,
       f1=2*hit/(calls+pos) if calls+pos else np.nan,mae=100*abs(q[k]-q[target]).mean(),
       rho=q[k].rank().corr(q[target].rank()) if q[k].nunique()>1 and q[target].nunique()>1 else np.nan))
score(m,'history',['liquid','original','station','terrain','median3'])
for name,a in m.groupby('name'):
 v=a.dropna(subset=['fog'])
 rates.append(dict(name=name,elev=a.elev.iloc[0],dem=a.dem.iloc[0],n=len(v),fog=v.fog.sum(),station=v.station.sum(),terrain=v.terrain.sum(),missing_base=a.base.isna().mean(),missing_top=a.CldTopHght.isna().mean()))
pd.DataFrame(rates).to_csv(out/'sites.csv',index=False)
# Three-hour sampled windows, with three consecutive hourly fog labels.
# Compare current contact held constant against actual observed fog-hour counts.
hourly=g[['sid','t','fog']].dropna().drop_duplicates(['sid','t'])
win=m.copy()
for i in (1,2):
 z=hourly.rename(columns={'fog':f'h{i}'}).copy()
 z['t']-=pd.Timedelta(hours=i)
 win=pd.merge_asof(win.sort_values('t'),z.sort_values('t'),on='t',by='sid',direction='nearest',tolerance=pd.Timedelta('29min'))
win=win.dropna(subset=['fog','h1','h2']).copy()
win['hours']=win.fog+win.h1+win.h2
windows=[]
for sub,w in [('all',win),('JP',win[win.country=='JP']),('TW',win[win.country=='TW']),('aligned',win[win.offset.abs()<=100])]:
 for key in ['original','station','terrain','median3']:
  e=3*w[key]-w.hours
  windows.append(dict(subset=sub,model=key,windows=len(w),obs=w.hours.sum(),pred=3*w[key].sum(),mae=e.abs().mean(),station_mae=100*e.groupby(w.sid).mean().abs().mean()/3))
pd.DataFrame(windows).to_csv(out/'windows.csv',index=False)
# Two endpoint detections do not imply uninterrupted fog.
a=m.dropna(subset=['fog']).sort_values(['sid','t']).copy()
g=a.groupby('sid')
ok=g.t.diff().eq(pd.Timedelta(hours=3))
for k in ['fog','original','terrain','station']:a[k]=a[k]*g[k].shift()
a['highRH']=np.nan
score(a[ok],'both_3h_endpoints',['original','terrain','station'])
prof=load('profile*.csv')
assert prof.t.nunique()==58 and not prof.duplicated(['sid','t','level']).any()
p=prof.merge(m[['sid','t','dem','elev','zsfc_era5']],on=['sid','t'])
p=p[p.z>=p.zsfc_era5-5].copy()
p['ql']=1000*p.specific_cloud_liquid_water_content.clip(lower=0)
d=m[m.t.isin(prof.t.unique())].copy()
for h in ['dem','elev']:
 p['dist']=(p.z-p[h]).abs()
 near=p[p.dist<=200].sort_values('dist').drop_duplicates(['sid','t'])
 near=near[['sid','t','ql','rh','dist']].rename(columns={'ql':'q_'+h,'rh':'r_'+h,'dist':'dist_'+h})
 d=d.merge(near,on=['sid','t'],how='left',validate='1:1')
 good=d['q_'+h].notna()&d['r_'+h].notna()
 d['layer_'+h]=((d['q_'+h]>=.01)&(d['r_'+h]>=90)).astype(float).where(good)
 d['hybrid_'+h]=np.maximum(d['terrain' if h=='dem' else 'station'],d['layer_'+h])
score(d,'profile',['original','terrain','layer_dem','hybrid_dem'])
score(d,'height_match',['station','terrain','layer_elev','layer_dem','hybrid_elev','hybrid_dem'])
flow=load('flow*.csv')
d=d.merge(flow,on=['sid','t'],how='left',validate='1:1')
valid=d[['prev','adv','CldTopHght']].gt(0).all(axis=1)
top=d[valid].copy()
tab=[]
for label,v in [('all',top),('moving',top[top.pixels>=.5])]:
 tab.append(dict(sample=label,n=len(v),time_count=v.t.nunique(),prev_mae=(v.prev-v.CldTopHght).abs().mean(),adv_mae=(v.adv-v.CldTopHght).abs().mean()))
for row,(label,x) in zip(tab,[('all',top),('moving',top[top.pixels>=.5])]):
 delta=(x.adv-x.CldTopHght).abs()-(x.prev-x.CldTopHght).abs()
 g=delta.groupby(x.t)
 n=g.size().values;sums=g.sum().values
 draw=np.random.default_rng(29).integers(len(n),size=(10000,len(n)))
 row['delta']=delta.mean()
 row['lo'],row['hi']=np.quantile(sums[draw].sum(1)/n[draw].sum(1),[.025,.975])
 row['improved']=(delta<0).sum()
 row['worse']=(delta>0).sum()
pd.DataFrame(tab).to_csv(out/'motion.csv',index=False)
for key in ['prev','adv']:
 d[key+'_contact']=geom(d,d.dem,d[key]).where(d[key]>0)
 d[key+'_layer']=np.maximum(d[key+'_contact'],d.layer_dem)
score(d,'flow_match',['terrain','prev_contact','adv_contact','hybrid_dem','prev_layer','adv_layer'])
pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
pd.DataFrame([dict(times=prof.t.nunique(),flow_times=flow.t.nunique(),paired=len(d),fog_labels=d.fog.count(),fog_events=d.fog.sum(),profile_support=d.layer_dem.count(),height_ok=(st.sid.isin(m[m.offset.abs()<=100].sid)).sum(),distinct=st.sid.nunique())]).to_csv(out/'coverage.csv',index=False)
print(pd.DataFrame(rows).query("subset=='all' and target=='fog'").round(4).to_string(index=False))
