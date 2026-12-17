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
geo=pd.read_csv('../external/terrain.csv')
geo['error']=geo.dem-geo.z
names=[f'../external/met{k}.csv' for k in range(16)]
ext=pd.concat([pd.read_csv(n,parse_dates=['slot']) for n in names],ignore_index=True)
ev=pd.read_csv('../external/events.csv',parse_dates=['slot'])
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
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
files=[f'humidity{k}.csv' for k in range(20)]
q=pd.concat([pd.read_csv(f,dtype={'slot':str}) for f in files])
q.slot=pd.to_datetime(q.slot,format='%Y%m%d%H')
d=features(d.merge(q,on=['slot','p'],validate='1:1'),'reference')
assert len(d)==len(q)==1187
assert d[['ql','qh']].ge(0).all().all() and d[['ql','qh']].lt(.04).all().all()
Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in files+['hours.csv']))
for l in 'lh':
    # Water saturation approximation. No clipping at 100%.
    pressure=1013.25*(1-2.25577e-5*(d['z'+l]+2))**5.25588
    qv=d['q'+l]
    tc=d['t'+l]-273.15
    d['rh'+l]=pressure*qv/(.622+.378*qv)/(6.112*np.exp(17.67*tc/(tc+243.5)))
d['drh']=d.rhh-d.rhl
d['rhmean']=(d.rhl+d.rhh)/2
base=['cloud','raw','windh']
wet=base+['drh','rhmean']
flow=wet+['ul','vl','uh','vh','windl','shear','solarl']
land=['liftl','lifth','shelterl','shelterh','shadel','shadeh','pooll','poolh']
mods={'dry_flow':base+flow[len(wet):],'vectors':base+['ul','vl','uh','vh'],'base':base,'humidity':wet,'flow':flow,'terrain':flow+land,'conditional':flow+land,'mlp_flow':flow,'mlp_terrain':flow+land}
assert np.isfinite(d[flow+land]).all().all()
def fit(tr,te,name,cols):
    scale=StandardScaler().fit(tr[cols])
    def design(t):
        X=scale.transform(t[cols])
        if name=='conditional':
            # Products of train-standardized terms, followed by train-only rescaling.
            interaction=[X[:,cols.index(f)]*X[:,cols.index(c)] for f in land for c in ['raw','rhmean','drh']]
            X=np.column_stack([X]+interaction)
        return X
    X,Y=design(tr),design(te)
    if name=='conditional':
        scaler=StandardScaler().fit(X)
        X,Y=scaler.transform(X),scaler.transform(Y)
    if name.startswith('mlp'):
        y=tr.highfog
        weights=compute_sample_weight('balanced',y)
        out=[]
        for seed in range(5):
            clf=MLPClassifier(hidden_layer_sizes=(12,6),activation='tanh',solver='lbfgs',alpha=5,max_iter=2500,random_state=seed)
            clf.fit(X,y,sample_weight=weights)
            out.append(clf.predict_proba(Y)[:,1])
        return np.mean(out,axis=0)
    return LogisticRegression(C=1,class_weight='balanced',tol=1e-9,max_iter=1000).fit(X,tr.highfog).predict_proba(Y)[:,1]
out=[];rows=[]
ref=pd.read_csv('../external/folds.csv')
for (p,yr),te in d.groupby(['p','year']):
    tr=d[(d.p.isin(['C','P']))&(d.p!=p)&(d.year!=yr)&(d.year<=2023)]
    assert not set(te.slot)&set(tr.slot) and tr.p.ne(p).all()
    a=te[['p','year','slot','day','highfog','both_codes']].copy()
    for name,cols in mods.items():
        a[name]=fit(tr,te,name,cols)
        auc=roc_auc_score(a.highfog,a[name])
        if name=='base':
            orig=ref[(ref.pair==p)&(ref.year==yr)&(ref.geometry=='reference')&(ref.method=='raw')&(ref.wind==1)]
            assert np.isclose(auc,orig.auc.item(),atol=1e-6)
        rows.append([p,yr,name,len(te),int((te.highfog==0).sum()),auc,balanced_accuracy_score(a.highfog,a[name]>.5)])
    out.append(a)
r=pd.DataFrame(rows,columns='pair year model n low auc balanced'.split())
r.to_csv('folds.csv',index=False,float_format='%.7f')
means=r.groupby(['pair','model'])[['auc','balanced']].mean()
means.to_csv('means.csv',float_format='%.7f')
print(means.round(4))
z=pd.concat(out,ignore_index=True)
# Paired day bootstrap with the same draws for all contrasts within a pair-year.
rng=np.random.default_rng(20261217)
comp=[('vectors','base'),('dry_flow','base'),('flow','dry_flow'),('humidity','base'),('flow','humidity'),('terrain','flow'),('conditional','terrain'),('conditional','flow'),('conditional','base'),('mlp_terrain','mlp_flow'),('mlp_terrain','base')]
checks=[]
for p,q in z.groupby('p'):
    by=[]
    for year,g in q.groupby('year'):
        a,b=[g[g.highfog==label] for label in (1,0)]
        dates=pd.Index(g.day.unique())
        W=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=5000)
        u,v=W[:,dates.get_indexer(a.day)],W[:,dates.get_indexer(b.day)]
        n=u.sum(1)*v.sum(1)
        def credit(col):
            return .5+.5*np.sign(a[col].values[:,None]-b[col].values)
        stats={}
        for model,base in comp:
            diff=credit(model)-credit(base)
            boot=np.einsum('ij,jk,ik->i',u,diff,v)/np.where(n>0,n,np.nan)
            c=diff[np.ix_(a.both_codes.values.astype(bool),b.both_codes.values.astype(bool))]
            stats[model,base]=(diff.mean(),boot,c.mean() if c.size else np.nan)
        by.append(stats)
    for model,base in comp:
        delta,bs,c=zip(*(x[model,base] for x in by))
        bs=np.mean(bs,axis=0)
        checks.append([p,model,base,np.mean(delta),sum(x>0 for x in delta),np.isfinite(bs).sum(),*np.nanquantile(bs,[.025,.975]),np.isfinite(c).sum(),np.nanmean(c)])
res=pd.DataFrame(checks,columns='pair model comparator gain years_better draws lo hi code_years codes_gain'.split())
res.to_csv('contrasts.csv',index=False,float_format='%.7f')
print(res[res.pair.isin(['A','S'])].round(4).to_string(index=False))
