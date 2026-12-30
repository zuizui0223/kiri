"""Fixed block sums. Reproduce fogloss10 first, then use only its predictions for allocation."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import fogloss10 as f

out=f.out
rows=[]
audit=[]
pairs=[]
def allocate(x,base,keys):
    group=x.groupby(keys)
    ratio=group[base].transform('sum')/group.no_shade.transform('sum')
    result=(x.no_shade*ratio).where(group.b.transform('size')>1,x[base])
    assert result.between(0,1).all()
    return result

def metrics(v):
    y=v[:,0]
    m=100*np.abs(v[:,1:]-y[:,None]).mean(0)
    r=np.corrcoef(rankdata(v,axis=0).T)[0,1:]
    return m,r

def evaluate(x,period):
    x=x.copy()
    x['band']=(x.e>=200).astype(int)
    x['nblock']=x.groupby('b').b.transform('size')
    x['npeer']=x.groupby(['b','band']).b.transform('size')
    x['new']=allocate(x,'prev',['b'])
    x['band_lock']=allocate(x,'prev',['b','band'])
    x['anchor10']=allocate(x,'full',['b'])
    for model,base,keys in [('new','prev',['b']),('band_lock','prev',['b','band']),('anchor10','full',['b'])]:
        drift=x.groupby(keys)[[model,base]].mean().diff(axis=1).iloc[:,1].abs().max()
        assert drift<1e-12
        audit.append(dict(period=period,model=model,max_drift=drift))
    x.to_csv(out/f'locked_{period}.csv')
    models=['prev','new','full','band_lock','anchor10']
    for name,mask in [('low',x.e<600),('mid',x.e>=200),('plain',x.e<200),
                      ('low_multi',x.nblock>=2),('mid_multi',(x.e>=200)&(x.nblock>=2))]:
        q=x[mask]
        if len(q)<3:continue
        v=q[['obs']+models].to_numpy()
        m,r=metrics(v)
        row=dict(period=period,group=name,n=len(q),blocks=q.b.nunique(),
                 eligible=(q.nblock>=2).sum(),eligible_blocks=q.loc[q.nblock>=2,'b'].nunique(),
                 peers=(q.npeer>=2).sum(),obs=100*q.obs.mean())
        for i,model in enumerate(models):
            row[model+'_mae']=m[i]
            row[model+'_rho']=r[i]
            row[model+'_mean']=100*q[model].mean()
        row.update(gain=m[0]-m[1],rank_gain=r[1]-r[0])
        groups=list(q.groupby('b').indices.values())
        if period in ('pooled','historic'):
            counts=[]
            for ids in groups:
                i,j=np.triu_indices(len(ids),1)
                if not len(i):continue
                signs=np.sign(v[ids[i]]-v[ids[j]])
                signs=signs[signs[:,0]!=0]
                if not len(signs):continue
                counts.append(signs)
            if counts:
                signs=np.concatenate(counts)
                pr=dict(period=period,group=name,blocks=len(counts),pairs=len(signs))
                for j,model in enumerate(models,1):
                    pr[model]=((1+signs[:,0]*signs[:,j])/2).sum()
                pairs.append(pr)
            if len(groups)>=5 and name in ('low','mid','plain'):
                rng=np.random.default_rng(1101)
                boot=[]
                for _ in range(3000):
                    ids=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
                    a,b=metrics(v[ids,:3])
                    boot.append([a[0]-a[1],b[1]-b[0]])
                (row['lo'],row['rlo']),(row['hi'],row['rhi'])=np.nanquantile(boot,[.025,.975],axis=0)
        rows.append(row)
        print('LOCK',period,name,len(q),row['eligible'],m.round(6),r.round(6))

evaluate(f.hist,'historic')
for year in ['pooled',*sorted(f.obs.year.unique())]:
    o=f.obs if year=='pooled' else f.obs[f.obs.year==year]
    a=f.pred.join(o.groupby(f.keys)[['sum','size']].sum(),how='inner')
    a=a[a['size']>=10].copy()
    a['obs']=a['sum']/a['size']
    h=a.reset_index().groupby(['s','jst']).filter(lambda x:len(x)==12)
    x=h.groupby('s')[['obs']+f.models].mean().join(f.meta)
    x=x[h.groupby('s').size()>=48]
    if len(x):evaluate(x,year)
s=pd.DataFrame(rows)
old=pd.read_csv('docs/fogloss10/scores.csv',dtype={'period':str})
s['period']=s.period.astype(str)
match=s.merge(old,on=['period','group'],suffixes=('','_old'),validate='1:1')
assert len(match)==len(old)
for k in ['n','blocks','prev_mae','prev_rho','full_mae','full_rho']:
    assert np.allclose(match[k],match[k+'_old'],atol=1e-6),k
s.to_csv(out/'redistribution.csv',index=False)
pd.DataFrame(audit).to_csv(out/'drift.csv',index=False)
pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)
