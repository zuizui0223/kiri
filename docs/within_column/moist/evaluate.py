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


files=[f'../humidity/humidity{k}.csv' for k in range(20)]
q=pd.concat([pd.read_csv(f,dtype={'slot':str}) for f in files])
q.slot=pd.to_datetime(q.slot,format='%Y%m%d%H')
d=features(d.merge(q,on=['slot','p'],validate='1:1'),'reference')
assert len(d)==len(q)==1187
assert d[['ql','qh']].ge(0).all().all() and d[['ql','qh']].lt(.04).all().all()
hours=pd.read_csv('../humidity/hours.csv',dtype=str)
hours.slot=pd.to_datetime(hours.slot,format='%Y%m%d%H')
d=hours.merge(d,on=key,validate='one_to_one',sort=False)
assert len(d)==1187 and d[key].equals(hours)
d['uplift']=d.lifth.clip(lower=0)-d.liftl.clip(lower=0)
d['wetlift']=d.lifth.clip(lower=0)*d.qh-d.liftl.clip(lower=0)*d.ql
d['down']=(-d.lifth).clip(lower=0)-(-d.liftl).clip(lower=0)
d['qflux']=d.qh*d.windh-d.ql*d.windl
d['col']=d.p.map({'A':46.5,'S':50.75,'C':45.25,'P':45.5})
base=['cloud','raw','windh','ul','vl','uh','vh','windl','shear','solarl']
lift=['uplift','wetlift']
ridge=pd.read_csv('../froude/ridge.csv')
n2=9.80665/((d.th+d.tl)/2)*(d.raw/1000+9.80665/1004.)
sector=np.floor(np.degrees(np.arctan2(-d.ul,-d.vl))/22.5+.5).astype(int)%16
def regime(radius,cut=1,height='dem',turn=False,layer=False):
    a=ridge[ridge.radius==radius].set_index('p').loc[d.p].reset_index(drop=True)
    h=a[['h'+str(j) for j in range(16)]].to_numpy()[np.arange(len(d)),sector]
    if height=='pair':h=d.dz.values*1000
    speed=abs(d.ul*a.nx+d.vl*a.ny) if not turn else abs(d.ul*a.ny-d.vl*a.nx)
    if layer:
        speed=abs((d.ul+d.uh)*a.nx+(d.vl+d.vh)*a.ny)/2
    valid=(n2>0)&(h>0)&(d.windl>0)
    fr=speed/(np.sqrt(n2.where(valid))*h)
    return np.select([fr>=cut,fr<cut],['over','blocked'],default='unknown'),fr

dry=n2.copy()
g=9.80665
T=(d.th+d.tl)/2
L=2.5e6
eps=.622
Rd=287.05
def es(T):
    return 6.112*np.exp(17.67*(T-273.15)/(T-29.65))
def pressure(z):
    return 1013.25*(1-2.25577e-5*(z+2))**5.25588
def humidity(q,T,z):
    return pressure(z)*q/(eps+(1-eps)*q)/es(T)
rl=humidity(d.ql,d.tl,d.zl)
rh=humidity(d.qh,d.th,d.zh)
meanRH=(rl+rh)/2
rs=eps*es(T)/(pressure((d.zh+d.zl)/2)-es(T))
factor=1+L*rs/(Rd*T)
gamma=g*factor/(1004+eps*L**2*rs/(Rd*T**2))
water=(d.qh/(1-d.qh)-d.ql/(1-d.ql))/(1000*d.dz)
sat=g*(factor/T*(d.raw/1000+gamma)-water)
assert np.isfinite(sat).all() and (gamma>0).all() and (gamma<g/1004).all()
cases=[]
mods={'dry_flow':base,'lift':base+lift}
variants={'dry':dry,'moist':sat.where(meanRH>=.90,dry),'rh80':sat.where(meanRH>=.80,dry),
          'rh95':sat.where(meanRH>=.95,dry),'saturated':sat,'both90':sat.where(np.minimum(rl,rh)>=.9,dry),
          'no_water':(sat+g*water).where(meanRH>=.9,dry)}
for name,n2 in variants.items():
    group,fr=regime(6000)
    for (pair,year),t in d.groupby(['p','year']):
        ix=t.index
        cases.append([name,pair,year,len(ix),sum(group[ix]=='over'),sum(group[ix]=='blocked'),sum(group[ix]=='unknown'),sum(n2.loc[ix]<=0),sum(meanRH.loc[ix]>=.9)])
    d[name+'B']=(group=='blocked').astype(float)
    d[name+'U']=(group=='unknown').astype(float)
    d[name+'BC']=d[name+'B']*d.cloud
    d[name+'UC']=d[name+'U']*d.cloud
    mods[name]=base+[name+s for s in ['B','U','BC','UC']]
    if name in ['moist','dry']:
        d[name+'log']=np.log1p(fr).fillna(0)
        d[name+'logC']=d[name+'log']*d.cloud
        mods[name+'_continuous']=base+[name+'U',name+'log',name+'logC']
        for col in lift:d[name+col]=d[col]*(group=='over')
        mods[name+'_lift']=mods[name]+lift+[name+col for col in lift]
        d[name+'group']=group
d['group']=d.moistgroup
d['wet']=(meanRH>=.9).astype(float)
d['wetC']=d.wet*d.cloud
mods['humidity']=base+['wet','wetC']
mods['unclassified']=base+['moistU','moistUC']
pd.DataFrame(cases,columns='variant pair year n over blocked unknown nonstable rh90'.split()).to_csv('support.csv',index=False)
d.groupby(['p','drygroup','moistgroup']).size().to_csv('transition.csv')
def fit(tr,te,name,cols):
    scale=StandardScaler().fit(tr[cols])
    X,Y=scale.transform(tr[cols]),scale.transform(te[cols])
    return LogisticRegression(C=1,class_weight='balanced',tol=1e-9,max_iter=1000).fit(X,tr.highfog).predict_proba(Y)[:,1]
out=[];rows=[]
ref=pd.read_csv('../humidity/folds.csv')
for (p,yr),te in d.groupby(['p','year']):
    tr=d[(d.p.isin(['C','P']))&(d.p!=p)&(d.year!=yr)&(d.year<=2023)]
    assert not set(te.slot)&set(tr.slot) and tr.p.ne(p).all()
    a=te[['p','year','slot','day','highfog','both_codes','group']].copy()
    for name,cols in mods.items():
        a[name]=fit(tr,te,name,cols)
        auc=roc_auc_score(a.highfog,a[name])
        if name=='dry_flow':
            orig=ref[(ref.pair==p)&(ref.year==yr)&(ref.model=='dry_flow')]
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

prev=pd.read_csv('../froude/folds.csv')
for old,new in [('main','dry'),('split','dry_lift'),('continuous','dry_continuous')]:
    assert np.allclose(prev[prev.model==old].auc,r[r.model==new].auc,atol=1e-6)
comp=[(m,'dry_flow') for m in mods if m!='dry_flow']+[('moist',c) for c in ['dry','humidity','unclassified']]+[('moist_lift','dry_lift'),('moist_continuous','dry_continuous')]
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
rows=[]
for spec in ['stable','codes','humid']:
    s=d[d.group.ne('unknown')] if spec=='stable' else d[d.both_codes] if spec=='codes' else d[d.wet==1]
    for (p,yr),te in s.groupby(['p','year']):
        tr=s[(s.p.isin(['C','P']))&(s.p!=p)&(s.year!=yr)&(s.year<=2023)]
        if tr.highfog.nunique()<2 or te.highfog.nunique()<2:continue
        for model in ['dry_flow','dry','moist','moist_lift']:
            score=fit(tr,te,model,mods[model])
            rows.append([spec,p,yr,model,len(te),roc_auc_score(te.highfog,score)])
checks=pd.DataFrame(rows,columns='spec pair year model n auc'.split())
checks.to_csv('restricted.csv',index=False,float_format='%.7f')
print(checks.groupby(['spec','pair','model']).auc.agg(['mean','count']))
