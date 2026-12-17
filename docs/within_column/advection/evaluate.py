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
mods={'dry_flow':base,'lift':base+lift,'uplift':base+['uplift'],'wetlift':base+['wetlift'],'down':base+['down'],'qflux':base+['qflux']}
def sample(fields,x,y):
    # Bilinear if all four vertices support the station height.
    ix=np.clip(np.floor(x).astype(int),0,23)
    iy=np.clip(np.floor(y).astype(int),0,23)
    n=np.arange(len(x))
    dx,dy=x-ix,y-iy
    val=np.zeros(len(x))
    for i in [0,1]:
        for j in [0,1]:
            weight=(dx if i else 1-dx)*(dy if j else 1-dy)
            val+=np.where(weight==0,0,fields[n,iy+j,ix+i]*weight)
    return np.where((x>=0)&(x<=24)&(y>=0)&(y<=24),val,np.nan)
if '--lift' not in argv:
    files=[f'adv{i}.npz' for i in range(20)]
    parts=[np.load(f) for f in files]
    idx=np.concatenate([f['ids'] for f in parts])
    assert np.array_equal(np.sort(idx),np.arange(2*len(d)))
    cloud=np.concatenate([f['cf'] for f in parts])[np.argsort(idx)].reshape(2,len(d),2,25,25)
    assert np.isfinite(cloud[:,:,:,12,12]).all()
    assert np.nanmin(cloud)>=0 and np.nanmax(cloud)<1.0001
    Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files+['../humidity/hours.csv']))
    for f,h in zip(cloud,[1,3]):
        current=f[:,1,12,12]-f[:,0,12,12]
        d[f'local{h}']=current
        for label,sign in [('adv',-1),('reverse',1)]:
            y=[]
            for i,l in enumerate('lh'):
                dx=sign*d['u'+l].values*3600*h/(27800*np.cos(np.radians(d.col.values)))
                dy=-sign*d['v'+l].values*3600*h/27800
                y.append(sample(f[:,i],12+dx,12+dy))
            diff=y[1]-y[0]
            d[f'ok_{label}{h}']=np.isfinite(diff)
            d[f'{label}{h}']=np.where(np.isfinite(diff),diff,current)
    flags=['ok_adv1','ok_adv3','ok_reverse1','ok_reverse3']
    d['both']=d[flags[:2]].all(axis=1)
    d['common']=d[flags].all(axis=1)
    d.groupby('p')[flags+['both','common']].mean().to_csv('support.csv',float_format='%.6f')
    adv=['adv1','adv3']
    # Secondary comparison to the cloud contrast alone, without the wind baseline.
    mods.update(cloud=['cloud'],cloud_adv=['cloud']+adv,cloud_lift=['cloud']+lift,cloud_joint=['cloud']+adv+lift)
    mods.update(local=base+['local1','local3'],advection=base+adv,reverse=base+['reverse1','reverse3'],
                joint=base+adv+lift,lag_lift=base+['local1','local3']+lift,adv1h=base+['adv1'],adv3h=base+['adv3'])
else:d['both']=d['common']=True
def fit(tr,te,name,cols):
    scale=StandardScaler().fit(tr[cols])
    X,Y=scale.transform(tr[cols]),scale.transform(te[cols])
    return LogisticRegression(C=1,class_weight='balanced',tol=1e-9,max_iter=1000).fit(X,tr.highfog).predict_proba(Y)[:,1]
out=[];rows=[]
ref=pd.read_csv('../humidity/folds.csv')
for (p,yr),te in d.groupby(['p','year']):
    tr=d[(d.p.isin(['C','P']))&(d.p!=p)&(d.year!=yr)&(d.year<=2023)]
    assert not set(te.slot)&set(tr.slot) and tr.p.ne(p).all()
    a=te[['p','year','slot','day','highfog','both_codes','both','common']].copy()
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
comp=[(m,'dry_flow') for m in mods if m!='dry_flow']
if 'joint' in mods:
    comp+=[('cloud_joint','cloud'),('cloud_adv','cloud'),('cloud_lift','cloud'),('advection','local'),('advection','reverse'),('joint','lag_lift'),('joint','advection'),('joint','lift')]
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
# Sensitivity to fallback and incomplete temporal support, with refitting.
if 'joint' in mods:
    sensitivity=[]
    for support in ['both','common']:
        eligible=d[d[support]]
        for (p,yr),te in eligible.groupby(['p','year']):
            tr=eligible[(eligible.p.isin(['C','P']))&(eligible.p!=p)&(eligible.year!=yr)&(eligible.year<=2023)]
            for name in ['dry_flow','local','advection','reverse','lift','joint']:
                if name=='reverse' and support!='common':continue
                auc=np.nan
                if tr.highfog.nunique()==te.highfog.nunique()==2:
                    auc=roc_auc_score(te.highfog,fit(tr,te,name,mods[name]))
                sensitivity.append([support,p,yr,name,len(tr),len(te),int((te.highfog==0).sum()),auc])
    ss=pd.DataFrame(sensitivity,columns='support pair year model train n low auc'.split())
    ss.to_csv('supported.csv',index=False,float_format='%.7f')
    print(ss[ss.pair.isin(['A','S'])].groupby(['support','pair','model']).auc.agg(['mean','count']).round(4))
