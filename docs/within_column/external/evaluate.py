import numpy as np, pandas as pd, hashlib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sys import argv
def load(path):
    return pd.concat([pd.read_csv(Path(path)/f'part{k}.csv') for k in range(12)],ignore_index=True)
r=load('../repeat')
r['p']=r.pair.str[0]
q=load('..')
q=q[q.lo.isin([15302099999,15316099999])].copy()
q['p']=q.lo.map({15302099999:'Predeal',15316099999:'Cuntu'}).str[0]
w=pd.read_csv('../transfer/obs24/events.csv')
assert not w.duplicated(['pair','slot']).any()
w['p']=w.pair.str[0]
q=q.merge(w[['p','slot','tl','th','wh','highfog']],on=['p','slot','highfog'],validate='one_to_one')
assert len(q)==288
obs=pd.concat([r,q],ignore_index=True).rename(columns={'tl':'obs_l','th':'obs_h','wh':'obs_w'})
obs.slot=pd.to_datetime(obs.slot)
obs['year']=obs.slot.dt.year
obs['day']=obs.slot.dt.date
obs['dz']=(obs.zh-obs.zl)/1000
obs['cloud']=obs.czh-obs.czl
obs['obs_g']=(obs.obs_h-obs.obs_l)/obs.dz
key=['slot','p']
hrs=pd.read_csv('../transfer/hours.csv',dtype=str)
hrs.slot=pd.to_datetime(hrs.slot,format='%Y%m%d%H')
assert len(hrs.merge(obs,on=key,validate='one_to_one'))==len(hrs)==len(obs)==740
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
m=pd.concat([pd.read_csv(f'../transfer/met{k}.csv',parse_dates=['slot']) for k in range(20)])
d=obs.merge(m,on=key,validate='one_to_one').sort_values(key).reset_index(drop=True)
assert len(d)==740 and d.obs_g.notna().all()

import hashlib
geo=pd.read_csv('terrain.csv')
geo['error']=geo.dem-geo.z
geo[['version','p','level','lat','lon','move_m','z','dem','error','source']].to_csv('alignment.csv',index=False,float_format='%.6f')
names=[f'met{k}.csv' for k in range(16)]
if '--internal' not in argv:
    ext=pd.concat([pd.read_csv(n,parse_dates=['slot']) for n in names],ignore_index=True)
    ev=pd.read_csv('events.csv',parse_dates=['slot'])
    assert not ext.duplicated(['slot','pair']).any()
    assert len(ext)==len(ext.merge(ev[ev.shard>=0],on=['slot','pair','highfog']))==sum(ev.shard>=0)
    ext['p']=ext.pair.str[0]
    ext['day']=ext.slot.dt.date
    ext['dz']=(ext.zh-ext.zl)/1000
    ext['cloud']=ext.czh-ext.czl
    ext['obs_g']=(ext.obs_h-ext.obs_l)/ext.dz
    ext=ext.dropna(subset=['tl','th','ul','uh','vl','vh','cloud']).sort_values(key)
    print(ext.groupby(['p','year'])[['highfog','obs_g']].count())
    d=pd.concat([d,ext],ignore_index=True)
    Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names+['terrain.csv','events.csv','counts.csv']))
def features(d,version):
    d=d.copy()
    dem=geo[geo.version==version].set_index(['p','level'])
    angle=0
    d['raw']=(d.th-d.tl)/d.dz
    d['shear']=np.hypot(d.uh-d.ul,d.vh-d.vl)
    d['tlower']=d.tl-273.15
    decl=np.radians(23.44)*np.sin(2*np.pi*(d.slot.dt.day_of_year-81)/365.25)
    for lev in 'lh':
        a=dem.xs(lev,level=1).loc[d.p].reset_index(drop=True)
        u=d['u'+lev];v=d['v'+lev]
        speed=np.hypot(u,v)
        d['wind'+lev]=speed
        d['lift'+lev]=u*a.sx+v*a.sy
        az=np.degrees(np.arctan2(-u,-v))%360
        sectors=np.floor(az/22.5+.5).astype(int)%16
        barrier=a[[f's{k}' for k in range(16)]].to_numpy()[np.arange(len(d)),(sectors-angle)%16]
        d['shelter'+lev]=barrier*speed
        lat=np.radians(a.lat)
        hour=np.radians(15*(d.slot.dt.hour-12)+a.lon)
        up=np.sin(lat)*np.sin(decl)+np.cos(lat)*np.cos(decl)*np.cos(hour)
        east=-np.cos(decl)*np.sin(hour)
        north=np.cos(lat)*np.sin(decl)-np.sin(lat)*np.cos(decl)*np.cos(hour)
        sun=np.maximum(up,0)
        d['solar'+lev]=sun
        d['shade'+lev]=np.where(up>0,np.maximum(0,up-a.sx*east-a.sy*north)/np.sqrt(1+a.sx**2+a.sy**2)-sun,0)
        d['pool'+lev]=np.maximum(-a.tpi,0)*np.maximum(-up,0)/(1+speed)
    return d
weather=['raw','tlower','windl','windh','shear','solarl']
terrain=weather+['liftl','lifth','shelterl','shelterh','shadel','shadeh','pooll','poolh']

def correct(train,test,cols):
    model=make_pipeline(StandardScaler(),Ridge(alpha=30))
    model.fit(train[cols],train.obs_g-train.raw)
    return test.raw+model.predict(test[cols])
def predictions(train,test):
    for name,cols in [('weather',weather),('terrain',terrain)]:
        test[name]=correct(train,test,cols)
        for yr in train.year.unique():
            target=train.year.eq(yr)
            train.loc[target,name]=correct(train[~target],train[target],cols)
    assert train[['weather','terrain']].notna().all().all()
variants={k:features(d,k) for k in ['catalog','reference']}
rows=[];scores=[]
for (pair,yr),g in d.groupby(['p','year']):
    tr=d[(d.p.isin(['C','P']))&(d.p!=pair)&(d.year!=yr)&(d.year<=2023)]
    assert not set(tr.slot)&set(g.slot) and tr.p.ne(pair).all()
    for version in variants:
        train=variants[version].loc[tr.index].copy()
        test=variants[version].loc[g.index].copy()
        predictions(train,test)
        y=test.highfog
        for method in ['raw','weather','terrain']:
            err=test[method]-test.obs_g
            for wind in (False,True):
                cols=['cloud',method]+(['windh'] if wind else [])
                clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',tol=1e-9,max_iter=1000))
                clf.fit(train[cols],train.highfog)
                s=clf.decision_function(test[cols])
                rows.append([pair,yr,version,method,int(wind),len(test),int(sum(y==0)),test.day[y==0].nunique(),err.count(),err.abs().mean(),np.sqrt(np.mean(err**2)),roc_auc_score(y,s),balanced_accuracy_score(y,s>0)])
                if wind:
                    scores.append(test[['p','year','slot','day','highfog','both_codes']].assign(model=version+'_'+method,score=s))
r=pd.DataFrame(rows,columns='pair year geometry method wind n low low_days temp_n mae rmse auc balanced'.split())
base=pd.read_csv('../terrain/folds.csv')
for row in r.query('geometry=="catalog" and pair in ["C","P"]').itertuples():
    q=base[(base.pair==row.pair)&(base.year==row.year)&(base.method==row.method)&(base.wind==row.wind)]
    assert np.isclose(q.auc.item(),row.auc,atol=1e-6)
r.to_csv('folds.csv',index=False,float_format='%.7f')
avg=r.groupby(['pair','wind','geometry','method'])[['mae','rmse','auc','balanced']].mean().reset_index()
avg.to_csv('means.csv',index=False,float_format='%.7f')
print(avg.query('wind==1').round(4).to_string(index=False))
print(r.query('year==2024 and wind==1 and geometry=="reference"').round(4).to_string(index=False))
z=pd.concat(scores).pivot(index=['p','year','slot','day','highfog','both_codes'],columns='model',values='score').reset_index()
rng=np.random.default_rng(245)
checks=[]
for pair,t in z.groupby('p'):
    for base in ['reference_raw','reference_weather','catalog_terrain']:
        changes=[];point=[];codes=[]
        for yr,g in t.groupby('year'):
            a,b=[g[g.highfog==k] for k in (1,0)]
            def mat(c):
                return .5+.5*np.sign(a[c].values[:,None]-b[c].values)
            diff=mat('reference_terrain')-mat(base)
            point.append(diff.mean())
            sub=diff[np.ix_(a.both_codes.to_numpy(bool),b.both_codes.to_numpy(bool))]
            if sub.size:codes.append(sub.mean())
            dates=pd.Index(g.day.unique())
            w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=5000)
            u,v=w[:,dates.get_indexer(a.day)],w[:,dates.get_indexer(b.day)]
            den=u.sum(1)*v.sum(1)
            changes.append(np.einsum('ij,jk,ik->i',u,diff,v)/np.where(den,den,np.nan))
        boot=np.mean(changes,axis=0)
        checks.append([pair,base,np.mean(point),sum(x>0 for x in point),*np.nanquantile(boot,[.025,.975]),np.isfinite(boot).sum(),len(codes),np.mean(codes) if codes else np.nan])
c=pd.DataFrame(checks,columns='pair baseline auc_delta years_better p025 p975 valid_draws code_years code_delta'.split())
c.to_csv('sensitivity.csv',index=False,float_format='%.7f')
print(c.round(4).to_string(index=False))
