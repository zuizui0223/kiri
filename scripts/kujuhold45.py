"""Same 109 candidate cells. Outcomes never used to modify predictors."""
import numpy as np,pandas as pd
from pathlib import Path
out=Path('hold45')
out.mkdir(exist_ok=True)
m=pd.read_csv('layer45/map.csv').set_index('cell').astype('float32').astype(float)
d=pd.read_csv('test37/predictions.csv')
d=d[(d.site=='Kuju')&(d.model=='v12')].sort_values('cell')
d['year']=d.period.astype(int)
ref=d[d.year==2015].set_index('cell')
assert len(ref)==109
p=m.loc[ref.index]
assert np.allclose(ref.pred,p.v12)
p.mean().to_csv(out/'exposure.csv')
p.groupby((p.height//100)*100).mean().to_csv(out/'elevation.csv')
models=list(m.columns[:8])
scores=[];samples=[]
def score(kind,year,y,counts):
    y=y.reindex(ref.index).to_numpy()
    assert np.isfinite(y).all()
    h=ref.height.to_numpy()
    i,j=np.triu_indices(len(y),1)
    diff=y[i]-y[j]
    keep=(h[i]//50==h[j]//50)&(abs(diff)>1e-10)
    strict=keep&(abs(h[i]-h[j])<=10)
    samples.append([kind,year,*counts,keep.sum(),strict.sum(),100*y.mean()])
    for key in models:
        v=p[key].to_numpy()
        delta=v[i]-v[j]
        hit=np.where(abs(delta)<1e-8,.5,delta*diff>0)
        scores.append([kind,year,key,100*v.mean(),100*(v-y).mean(),100*abs(v-y).mean(),100*np.maximum(v-y,0).mean(),100*hit[keep].mean(),100*hit[strict].mean()])
c=pd.read_csv('test37/coverage.csv')
for yr,q in d.groupby('year'):
    n=c[(c.site=='Kuju')&(c.period.astype(str)==str(yr))].iloc[0]
    score('development' if yr==2015 else 'replay',yr,q.set_index('cell').obs,[n.n9,n.n12,n.n15])
fresh=pd.read_csv('new45/fresh.csv',parse_dates=['t'])
src=pd.read_csv('new45/source.csv',parse_dates=['t'])
assert src.t.is_unique
if len(src):
    assert src.t.dt.day.isin([5,15,25]).all()
    assert fresh.t.nunique()==len(src)
    for yr,q in fresh.groupby(fresh.t.dt.year):
        a=q.pivot(index='t',columns='cell',values='obs').reindex(columns=ref.index)
        assert a.notna().all().all()
        counts=[sum(a.index.hour==i) for i in [9,12,15]]
        if min(counts)>=4:
            score('unused',yr,a.groupby(a.index.hour).mean().mean(),counts)
        complete=a[a.index.normalize().isin([day for day,n in pd.Series(a.index.normalize()).value_counts().items() if n==3])]
        if len(complete)>=12:score('unused_complete',yr,complete.mean(),[len(complete)//3]*3)
pd.DataFrame(samples,columns='set year n9 n12 n15 pairs strict obs'.split()).to_csv(out/'coverage.csv',index=False)
t=pd.DataFrame(scores,columns='set year model pred bias mae excess rank_pct strict_pct'.split())
t.to_csv(out/'scores.csv',index=False)
prev=pd.read_csv('units44/scores.csv')
for key in ['v12','mountain']:
    check=prev[(prev.site=='Kuju')&(prev.model==key)].sort_values('year')
    cols=['bias','mae','rank_pct','strict_pct']
    assert np.allclose(t[(t.model==key)&t['set'].isin(['development','replay'])].sort_values('year')[cols],check[cols],atol=.001)
summary=t.groupby(['set','model']).mean(numeric_only=True).drop(columns='year')
summary.to_csv(out/'summary.csv')
print(summary.to_string())
# Resample whole camera days, preserving all cells and simultaneous hours.
rng=np.random.default_rng(45)
boot=[]
h=ref.height.to_numpy()
i,j=np.triu_indices(len(h),1)
same=h[i]//50==h[j]//50
i,j=i[same],j[same]
for source,path in [('unused','new45'),('fresh','fresh45')]:
    raw=pd.read_csv(path+'/fresh.csv',parse_dates=['t'])
    if not len(raw):continue
    for year,g in raw.groupby(raw.t.dt.year):
        x=g.pivot(index='t',columns='cell',values='obs').reindex(columns=ref.index)
        if min(sum(x.index.hour==t) for t in (9,12,15))<4:continue
        day,idx=np.unique(x.index.normalize(),return_inverse=True)
        weight=rng.multinomial(len(day),np.ones(len(day))/len(day),size=2000)[:,idx]
        Y=0
        for hr in [9,12,15]:
            k=x.index.hour==hr
            w=weight[:,k]
            Y=Y+(w@x.values[k])/np.where(w.sum(1)>0,w.sum(1),np.nan)[:,None]/3
        target=Y[:,i]-Y[:,j]
        valid=abs(target)>1e-10
        count=valid.sum(1)
        stats={}
        for name in ['screen','v12','mountain','uniform']:
            v=p[name].values
            delta=v[i]-v[j]
            hits=np.where(abs(delta)<1e-8,.5,delta*target>0)
            acc=(hits*valid).sum(1)/np.where(count>0,count,np.nan)
            stats[name]=np.array([np.abs(v-Y).mean(1),np.maximum(v-Y,0).mean(1),acc])*100
        for key in ['v12','mountain','uniform']:
            diff=stats['screen']-stats[key]
            keep=np.isfinite(diff).all(0)
            if not keep.any():continue
            a,b,c=diff[:,keep]
            boot.append([source,year,key,len(day),int(keep.sum()),*np.quantile(a,[.025,.975]),*np.quantile(b,[.025,.975]),*np.quantile(c,[.025,.975]),np.mean((a<0)&(b<0)&(c>0))])
pd.DataFrame(boot,columns='sample year control days valid mae_lo mae_hi excess_lo excess_hi rank_lo rank_hi joint_share'.split()).to_csv(out/'bootstrap.csv',index=False)
