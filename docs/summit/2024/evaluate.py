import pandas as pd,numpy as np
from pathlib import Path
import hashlib
s=pd.read_csv('../summit_sites.csv',dtype={'sid':str})

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss

def direct(root,year):
    L=np.load(root/'labels.npz')
    parts=[np.load(root/('summit%d.npz'%k)) for k in range(12)]
    for p in [L]+parts:assert np.array_equal(p['ids'],s.sid.values)
    slots=np.concatenate([p['slot'] for p in parts])
    idx=slots.argsort()
    assert np.array_equal(slots[idx],L['slot']) and len(set(slots))==384
    def get(k):
        return np.concatenate([p[k] for p in parts])[idx].transpose(1,0,2)[:,:,::-1].astype(float)
    Z,C,T=map(get,['z','cf','T'])
    assert np.all(np.diff(Z)>0) and np.all(np.isfinite(Z+C+T)) and C.min()>=0 and C.max()<=1.0001
    Y,Sun=L['y'],L['sun']
    rows=[]
    for i,r in s.iterrows():
        H=r.z+2
        for j,t in enumerate(slots[idx]):
            z,c,temp=Z[i,j],C[i,j],T[i,j]
            supported=z[0]<=H<=z[-1]
            cf=low=up=rise=last=np.nan
            if supported:
                cf=np.interp(H,z,c)
                low=c[z<H].max(initial=0)
                up=c[z>H].max(initial=0)
                start=max(1000,np.ceil(z[0]/10)*10)
                b=np.arange(start,H-300+1e-6,10)
                if len(b):
                    rise=np.max(np.interp(b+300,z,temp)-np.interp(b,z,temp))
                    last=np.interp(H,z,temp)-np.interp(H-300,z,temp)
            lower,upper=np.interp([H-300,H+300],z,c,left=np.nan,right=np.nan)
            rows.append([r.sid,t,Y[i,j],Sun[i,j],H-z[0],supported,cf,low,up,rise,last,lower,upper])
    d=pd.DataFrame(rows,columns='sid time fog sun offset valid cf low up rise last lower upper'.split())
    d['month']=d.time.dt.month
    d['hour']=d.time.dt.hour
    d['phase']=np.select([d.sun>=10,d.sun<=-5],['day','night'],default='twilight')
    d['known']=d.fog.notna()
    d['positive']=d.fog.eq(1)
    d['usable']=d.known&d.valid
    d['deep']=d.known&d.rise.notna()
    d['usable_fog']=d.usable&d.positive
    d['deep_fog']=d.deep&d.positive
    assert len(d)==18432 and d.sid.nunique()==48 and '60010099999' not in set(d.sid)

    assert d.time.dt.year.eq(year).all()
    assert np.array_equal(d.time.unique(),pd.date_range(f'{year}-01-01',f'{year+1}-01-01',freq='6h',inclusive='left').to_series().loc[lambda x:x.dt.day.isin([1,5,9,13,17,21,25,28])].values)
    return d,parts,idx

train,_,_=direct(Path('..'),2023)
test,parts,idx=direct(Path('.'),2024)
original=set(train.loc[train.deep,'sid'])
assert len(original)==5
def features(x):
    x=x.copy()
    x['inv']=x.rise.ge(1).astype(float)
    x['season_s']=np.sin(2*np.pi*x.month/12)
    x['season_c']=np.cos(2*np.pi*x.month/12)
    x['solar']=x.sun/90
    x['anycloud']=x[['low','up','cf']].max(axis=1)
    return x

base=['solar','season_s','season_c','anycloud']
models={'column':base,'height':base+['cf'],'profile':base+['cf','low','up'],'inversion':base+['cf','low','up','inv']}
fit=features(train[train.deep])
def nearby():
    lat,lon=parts[0]['lat'],parts[0]['lon']
    assert all(np.array_equal(p['lat'],lat) and np.array_equal(p['lon'],lon) for p in parts)
    def read(k):
        return np.concatenate([p[k] for p in parts])[idx,:,:,::-1]
    z,c=read('nz'),read('nc')
    assert np.all(np.diff(z)>0) and np.isfinite(z+c).all() and c.min()>=0 and c.max()<=1.0001
    frames=[]
    for i,r in s.iterrows():
        if train.loc[train.sid==r.sid,'usable'].any():continue
        h=r.z+2
        y=np.radians(lat[i,1:])
        y0=np.radians(r.lat)
        dx=np.radians(lon[i,1:]-r.lon)
        dist=12742*np.arcsin(np.sqrt(np.sin((y-y0)/2)**2+np.cos(y)*np.cos(y0)*np.sin(dx/2)**2))
        good=(dist<=40)&(np.median(z[:,i,:,0],axis=0)<=h)&(np.median(z[:,i,:,-1],axis=0)>=h)
        if not good.any():continue
        j=np.argmin(np.where(good,dist,np.inf))
        t=test[test.sid==r.sid].copy()
        t['km']=dist[j]
        t['grid_lat']=lat[i,j+1]
        t['grid_lon']=lon[i,j+1]
        t['cf']=[np.interp(h,b,v,left=np.nan,right=np.nan) for b,v in zip(z[:,i,j],c[:,i,j])]
        t['anycloud']=c[:,i,j].max(axis=1)
        t['eligible']=t.known&t.cf.notna()
        t['event']=t.eligible&t.positive
        frames.append(t)
    return pd.concat(frames)
proxy=nearby()
support=test.groupby('sid')['known positive usable usable_fog deep deep_fog'.split()].sum()
support['usable23']=train.groupby('sid').usable.sum()
support=support.join(proxy.groupby('sid').agg({'grid_lat':'first','grid_lon':'first','km':'first','eligible':'sum','event':'sum'}))
s.join(support,on='sid').to_csv('coverage.csv',index=False,float_format='%.5f')
print(support.sum(),(support>0).sum())
print(support.query('event>0 or deep_fog>0').to_string())
metrics=[]
def score(panel,data):
    x=features(data)
    if panel=='neighbor':x['anycloud']=data.anycloud
    for sid,t in x.groupby('sid'):
        tr=fit[fit.sid!=sid]
        assert tr.time.max()<t.time.min() and not tr.sid.eq(sid).any()
        for name,cols in models.items():
            if panel=='neighbor' and name not in ('column','height'):continue
            clf=LogisticRegression(C=1,max_iter=1000,tol=1e-8).fit(tr[cols],tr.fog)
            p=clf.predict_proba(t[cols])[:,1]
            for ph in ['all','day','night']:
                keep=t.phase.eq(ph) if ph!='all' else t.known
                y=t.fog[keep]
                if not len(y):continue
                q=p[keep]
                auc=roc_auc_score(y,q) if y.nunique()==2 else np.nan
                metrics.append([panel,sid,ph,name,len(y),int(y.sum()),auc,log_loss(y,q,labels=[0,1]),np.mean((y-q)**2),q.mean()])
score('original',test[test.deep&test.sid.isin(original)])
score('neighbor',proxy[proxy.eligible])
res=pd.DataFrame(metrics,columns='panel sid phase model n fog auc logloss brier mean_p'.split())
res.to_csv('scores.csv',index=False,float_format='%.8f')
g=res.dropna(subset=['auc']).groupby(['panel','phase','model'])
out=g[['auc','logloss','brier']].mean().join(g[['n','fog']].sum()).join(g.size().rename('sites'))
out.to_csv('means.csv',float_format='%.8f')
print(out.round(4))
for m in ['auc','logloss','brier']:
    p=res.query('phase=="all"').pivot(index=['panel','sid'],columns='model',values=m)
    print(m,(p.height-p.column).round(5).to_string())
names=['labels.npz']+['summit%d.npz'%k for k in range(12)]
Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names))

# Secondary vertical specificity diagnostic. Same time support for all heights.
offsets=[]
for sid in sorted(original):
    tr=fit[fit.sid.ne(sid)].dropna(subset=['lower','upper'])
    t=features(test[test.deep&test.sid.eq(sid)]).dropna(subset=['lower','upper'])
    if t.fog.nunique()<2:continue
    for shift,col in [(-300,'lower'),(0,'cf'),(300,'upper')]:
        cols=base+[col]
        clf=LogisticRegression(C=1,max_iter=1000,tol=1e-8).fit(tr[cols],tr.fog)
        q=clf.predict_proba(t[cols])[:,1]
        offsets.append([sid,shift,len(t),int(t.fog.sum()),roc_auc_score(t.fog,q),log_loss(t.fog,q),np.mean((t.fog-q)**2)])
off=pd.DataFrame(offsets,columns='sid shift_m n fog auc logloss brier'.split())
off.to_csv('offsets.csv',index=False,float_format='%.8f')
print(off.groupby('shift_m').mean(numeric_only=True))

# Repeat prior within-station contrasts, separately from transfer scoring.
matchdata=features(test[test.deep & test.sid.isin(original)])
matchdata['contact']=matchdata.cf.ge(.25).astype(float)
matchdata['below']=((matchdata.cf<.25)&(matchdata.low>=.25)&(matchdata.up<.25)).astype(float)
pairs=[]
for ph in ['all','day','night']:
    t=matchdata if ph=='all' else matchdata[matchdata.phase==ph]
    keys=['sid','month','hour']
    cols=['cf','contact','below','inv','rise']
    controls=t[t.fog.eq(0)].groupby(keys)[cols].mean()
    matched=t[t.fog.eq(1)].join(controls,on=keys,rsuffix='_ref').dropna(subset=['cf_ref'])
    for station,grp in matched.groupby('sid'):
        for metric in cols:
            pairs.append([ph,station,metric,len(grp),grp[metric].mean(),grp[metric+'_ref'].mean()])
paired=pd.DataFrame(pairs,columns='phase sid metric cases fog control'.split())
paired['delta']=paired.fog-paired.control
paired.to_csv('matched.csv',index=False,float_format='%.8f')
print(paired.groupby(['phase','metric'])[['fog','control','delta']].mean())
