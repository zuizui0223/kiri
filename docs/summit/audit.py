import pandas as pd,numpy as np
from pathlib import Path
import hashlib
s=pd.read_csv('summit_sites.csv',dtype={'sid':str})
L=np.load('labels.npz')
parts=[np.load('summit%d.npz'%k) for k in range(12)]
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
        rows.append([r.sid,t,Y[i,j],Sun[i,j],H-z[0],supported,cf,low,up,rise,last])
d=pd.DataFrame(rows,columns='sid time fog sun offset valid cf low up rise last'.split())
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
a=d.groupby('sid')['known positive usable usable_fog deep deep_fog'.split()].sum()
a['median_offset_m']=d.groupby('sid').offset.median()
s.join(a,on='sid').to_csv('support.csv',index=False,float_format='%.4f')
print(a.sum(),(a>0).sum())
print(s.join(a,on='sid').query('usable_fog>0')[['name','z','usable','usable_fog','deep_fog','median_offset_m']].round(1).to_string(index=False))
names=['labels.npz','summit_sites.csv']+['summit%d.npz'%k for k in range(12)]
Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names))
d['contact']=d.cf.ge(.25).astype(float)
d['below']=((d.cf<.25)&(d.low>=.25)&(d.up<.25)).astype(float)
d['inv']=d.rise.ge(1).astype(float)
d['c10']=d.cf.ge(.1).astype(float)
d['c50']=d.cf.ge(.5).astype(float)
out=[]
details=[]
def match(mask,label,cols):
    x=d[mask]
    keys=['sid','month','hour']
    neg=x[x.fog==0].groupby(keys)[cols].mean()
    pos=x[x.fog==1].join(neg,on=keys,rsuffix='_ctrl').dropna(subset=[cols[0]+'_ctrl'])
    if not len(pos):return
    by=pos.groupby('sid')
    n=by.size()
    k=len(n)
    ids=np.random.default_rng(202312).integers(k,size=(10000,k))
    for c in cols:
        f=by[c].mean()
        g=by[c+'_ctrl'].mean()
        diff=f-g
        lo,hi=np.nan,np.nan
        if k>1:
            lo,hi=np.quantile(diff.values[ids].mean(1),[.025,.975])
            loo=(diff.sum()-diff)/(k-1)
            loo_min,loo_max=loo.min(),loo.max()
        else:loo_min=loo_max=np.nan
        out.append([label,c,len(pos),k,f.mean(),g.mean(),diff.mean(),lo,hi,loo_min,loo_max,(diff>1e-9).sum(),(diff< -1e-9).sum(),np.average(diff,weights=n)])
        for i in n.index:details.append([label,c,i,n[i],f[i],g[i],diff[i]])
for phase in ['all','day','night']:
    m=(d.phase==phase) if phase!='all' else True
    match(d.usable&m,phase,['contact','below','cf','c10','c50'])
    match(d.deep&m,phase+'_deep',['inv','rise','last','contact'])
match(d.usable&(d.low>=.25),'lower_cloud',['contact','below'])
summary=pd.DataFrame(out,columns='sample metric cases sites fog control delta p025 p975 loo_min loo_max higher lower case_delta'.split())
detail=pd.DataFrame(details,columns='sample metric sid cases fog control delta'.split())
summary.to_csv('summary.csv',index=False,float_format='%.7f')
detail.to_csv('contrasts.csv',index=False,float_format='%.7f')
print(summary.round(3).to_string(index=False))

# Post-hoc comparison on a common support. No cutoff or penalty tuning.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
x=d[d.deep].copy()
x['season_s']=np.sin(2*np.pi*x.month/12)
x['season_c']=np.cos(2*np.pi*x.month/12)
x['solar']=x.sun/90
x['anycloud']=x[['low','up','cf']].max(axis=1)
base=['solar','season_s','season_c','anycloud']
models={'column':base,'height':base+['cf'],'profile':base+['cf','low','up'],'inversion':base+['cf','low','up','inv']}
metrics=[]
for sid in sorted(x.sid.unique()):
    train=x[x.sid!=sid]
    test=x[x.sid==sid]
    for name,cols in models.items():
        clf=LogisticRegression(C=1,max_iter=1000,tol=1e-8).fit(train[cols],train.fog)
        pred=clf.predict_proba(test[cols])[:,1]
        for ph in ['all','day','night']:
            keep=(test.phase==ph) if ph!='all' else test.fog.notna()
            y=test.fog[keep]
            p=pred[keep]
            assert y.nunique()==2
            metrics.append([sid,ph,name,len(y),int(y.sum()),roc_auc_score(y,p),log_loss(y,p),brier_score_loss(y,p)])
res=pd.DataFrame(metrics,columns='sid phase model n fog auc logloss brier'.split())
res.to_csv('transfer.csv',index=False,float_format='%.8f')
print(res.groupby(['phase','model']).mean(numeric_only=True))
for m in ['auc','logloss']:
    p=res.pivot(index=['phase','sid'],columns='model',values=m)
    print((p.inversion-p.profile).round(4))
