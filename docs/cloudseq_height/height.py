import pandas as pd,numpy as np
from pathlib import Path
import hashlib
files=[]
def read(path):
    files.append(path)
    return pd.read_csv(path,dtype={'STATION':str},parse_dates=['slot'])
raw=pd.concat([read(f'{j}/surface_route_pairs.csv.gz') for j in [16611130362,16610747448]])
p=pd.concat([read(f'{j}/predictions.csv.gz').assign(phase=k) for j,k in [(16983270310,'night'),(16982880216,'day')]])
keys=['STATION','slot']
d=p.merge(raw,on=keys,validate='one_to_one',suffixes=('','_obs'))
assert len(d)==len(p)==18740 and d.fog.eq(d.fog_obs).all()
d['year']=d.slot.dt.year
assert d.groupby('STATION').ELEVATION.nunique().max()==1
assert d.ELEVATION.notna().all()
models=['physical','base','cloud','unordered']
bands=[0,500,1000,1500,np.inf]
def band(x):
    return pd.cut(x,bands,right=False,labels=['under500','500_999','1000_1499','1500plus'])
d['band']=band(d.ELEVATION)
assert d.band.notna().all()
sample=[]
for (year,phase,z),q in d.groupby(['year','phase','band'],observed=True):
    for arm in models:
        sample.append([year,phase,z,arm,len(q),q.STATION.nunique(),q[q.fog==1].STATION.nunique(),
                       int(q.fog.sum()),q.fog.mean(),q[arm].mean(),(q[arm]-q.fog).mean(),((q[arm]-q.fog)**2).mean()])
s=pd.DataFrame(sample,columns='year phase band arm reports sites positive_sites events observed predicted bias brier'.split())
s.to_csv('sample.csv',index=False,float_format='%.9f')
site=d.groupby(['phase','panel','STATION']).agg(z=('ELEVATION','first'),n=('fog','size'),events_sample=('fog','sum'),
        **{k:(k,'mean') for k in models}).reset_index()
allrefs=[]
for phase,art in [('night',16983270310),('day',16982880216)]:
    for panel in ['outside','extra']:
        for step in [1,3]:
            name=f'{art}/{panel}{step}.csv'
            files.append(name)
            ref=pd.read_csv(name,dtype={'STATION':str})
            a=site[(site.phase==phase)&(site.panel==panel)].merge(ref,on='STATION',validate='one_to_one',suffixes=('','_ref'))
            assert len(a)==len(ref) and np.allclose(a.rate,a.events/a.known)
            for k in models: assert np.allclose(a[k],a[k+'_ref'])
            a['step']=step
            a['sample_rate']=a.events_sample/a.n
            allrefs.append(a)
r=pd.concat(allrefs,ignore_index=True)
r['band']=band(r.z)
r['year']=r.panel.map({'extra':2024,'outside':2023})
high=r[(r.z>=1500)].copy()
high[['year','phase','STATION','z','step','n','events_sample','events','known','rate']+models].to_csv('high.csv',index=False,float_format='%.9f')
results=[]
for (year,phase,step,z),q in r.groupby(['year','phase','step','band'],observed=True):
    for arm in models+['sample_rate']:
        err=(q[arm]-q.rate)*100
        total=(err**2).sum()
        loo=((total-err**2).clip(lower=0)/(len(q)-1))**.5 if len(q)>1 else pd.Series([np.nan])
        results.append([year,phase,step,z,arm,len(q),sum(q.events>0),q.rate.mean()*100,q[arm].mean()*100,err.mean(),
                        abs(err).mean(),np.mean(err**2)**.5,loo.min(),loo.max(),max(err**2)/total if total else np.nan])
o=pd.DataFrame(results,columns='year phase step band arm sites positives observed_pct predicted_pct bias_pp mae_pp rmse_pp loo_min loo_max max_squared_share'.split())
o.to_csv('reference.csv',index=False,float_format='%.8f')
h=d.query('ELEVATION>=1500')
assert (len(h),h.STATION.nunique(),h.fog.sum())==(606,5,0)
assert len(high[high.step==3])==6 and len(high[high.step==1])==2
assert s.query("arm=='base'").events.sum()==186
Path('height.sha256').write_text(''.join(hashlib.sha256(Path(x).read_bytes()).hexdigest()+'  '+x+'\n' for x in files))
print(o.query("step==3 and band=='1500plus'").round(3).to_string(index=False))
print(s.query("band=='1500plus'").round(5).to_string(index=False))
diagnostics=[]
for phase,a in high[high.step==3].groupby('phase'):
    for arm in models:
        err=((a[arm]-a.rate)*100)**2
        for j in a.index:
            diagnostics.append([phase,arm,a.loc[j,'STATION'],err.loc[j]/err.sum(),np.sqrt(err.drop(j).mean())])
loo=pd.DataFrame(diagnostics,columns=['phase','arm','removed','share','remaining_rmse_pp'])
assert (loo.query("arm=='base' and removed=='60010099999'").share>.9999).sum()==2
loo.to_csv('influence.csv',index=False,float_format='%.9f')
