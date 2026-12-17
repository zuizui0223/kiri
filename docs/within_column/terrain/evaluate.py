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
dem=pd.read_csv('terrain.csv').set_index(['p','level'])
angle=int(argv[1]) if len(argv)>1 else 0
assert 0<=angle<16
if angle:
    theta=angle*np.pi/8
    dem['sx'],dem['sy']=dem.sx*np.cos(theta)+dem.sy*np.sin(theta),dem.sy*np.cos(theta)-dem.sx*np.sin(theta)
d['raw']=(d.th-d.tl)/d.dz
d['shear']=np.hypot(d.uh-d.ul,d.vh-d.vl)
d['tlower']=d.tl-273.15
decl=np.radians(23.44)*np.sin(2*np.pi*(d.slot.dt.dayofyear-81)/365.25)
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
weather=['raw','tlower','windl','windh','shear','solarl']
terrain=weather+['liftl','lifth','shelterl','shelterh','shadel','shadeh','pooll','poolh']
assert np.isfinite(d[terrain+['cloud','obs_g']]).all().all()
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
rows=[];out=[]
for (pair,yr),test in d.groupby(['p','year']):
    test=test.copy()
    train=d[(d.p!=pair)&(d.year!=yr)&(d.year<=2023)].copy()
    assert not set(train.slot)&set(test.slot)
    predictions(train,test)
    y=test.highfog
    for method in ['raw','weather','terrain']:
        err=test[method]-test.obs_g
        for wind in (False,True):
            cols=['cloud',method]+(['windh'] if wind else [])
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',tol=1e-9,max_iter=1000))
            clf.fit(train[cols],train.highfog)
            score=clf.decision_function(test[cols])
            test[method+str(int(wind))]=score
            rows.append([pair,yr,len(test),int(sum(y==0)),method,int(wind),err.abs().mean(),np.sqrt(np.mean(err**2)),err.mean(),test[method].corr(test.obs_g),roc_auc_score(y,score),balanced_accuracy_score(y,score>0)])
    out.append(test)
r=pd.DataFrame(rows,columns='pair year n low method wind mae rmse bias corr auc balanced'.split())
r['period']=np.where(r.year.eq(2024),'2024','2021-23')
if angle:
    r.to_csv(f"rotation{angle}.csv",index=False,float_format="%.7f")
    raise SystemExit
r.to_csv('folds.csv',index=False,float_format='%.7f')
means=r.groupby(['period','wind','method'])[['mae','rmse','bias','corr','auc','balanced']].mean()
means.to_csv('means.csv',float_format='%.7f')
print(means.round(4))
print(r.query('year==2024').round(4).to_string(index=False))
ref=pd.read_csv('../transfer/scores.csv')
for a in r[r.method=='raw'].itertuples():
    orig=ref[(ref.source=='era')&(ref.pair==a.pair)&(ref.year==a.year)&(ref.model==('additive' if a.wind else 'gradient'))]
    assert np.isclose(orig.auc.item(),a.auc,atol=1e-6)
rng=np.random.default_rng(217)
ci=[]
for t in out:
    dates=pd.Index(t.day.unique())
    w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=5000)
    a,b=[t[t.highfog==k] for k in [1,0]]
    u,v=w[:,dates.get_indexer(a.day)],w[:,dates.get_indexer(b.day)]
    n=u.sum(1)*v.sum(1)
    def compare(c):
        return .5+.5*np.sign(a[c].values[:,None]-b[c].values)
    for base in ['weather','raw']:
        z=(t.terrain-t.obs_g).abs()-(t[base]-t.obs_g).abs()
        mat=w[:,dates.get_indexer(t.day)]
        mae=(mat@z.values)/mat.sum(1)
        for wind in ['0','1']:
            diff=compare('terrain'+wind)-compare(base+wind)
            boot=np.einsum('ij,jk,ik->i',u,diff,v)[n>0]/n[n>0]
            ci.append([t.p.iloc[0],t.year.iloc[0],base,wind,len(boot),diff.mean(),*np.quantile(boot,[.025,.975]),z.mean(),*np.quantile(mae,[.025,.975])])
pd.DataFrame(ci,columns='pair year reference wind draws auc_change auc_lo auc_hi mae_change mae_lo mae_hi'.split()).to_csv('date_check.csv',index=False,float_format='%.7f')
