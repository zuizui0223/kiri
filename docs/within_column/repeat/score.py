import numpy as np,pandas as pd,hashlib
from pathlib import Path
rng=np.random.default_rng(202412)
e=pd.read_csv('events.csv')
names=['part%d.csv'%k for k in range(12)]
x=pd.concat([pd.read_csv(n) for n in names],ignore_index=True)
keys=['pair','slot','highfog']
assert not x.duplicated(keys[:2]).any()
assert set(map(tuple,x[keys].values))==set(map(tuple,e.loc[e.shard>=0,keys].values))
d=x.dropna(subset=['czl','czh']).copy()
assert d[['czl','czh']].min().min()>=0 and d[['czl','czh']].max().max()<=1.00001
d['score']=d.czh-d.czl
d['date']=d.slot.str[:10]
d['credit']=.5+.5*np.sign(d.score)*(2*d.highfog-1)
rows=[]
for (pair,year),g in d.groupby(['pair','year']):
    for mode,t in [('all',g),('codes',g[g.both_codes])]:
        a,b=[t[t.highfog==k] for k in (1,0)]
        if not len(a) or not len(b):continue
        V=.5+.5*np.sign(a.score.to_numpy()[:,None]-b.score.to_numpy()[None,:])
        dates=pd.Index(sorted(t.date.unique()))
        w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=5000)
        u,v=w[:,dates.get_indexer(a.date)],w[:,dates.get_indexer(b.date)]
        n=u.sum(1)*v.sum(1)
        boot=((u@V)*v).sum(1)[n>0]/n[n>0]
        rows.append([pair,year,mode,len(a),len(b),a.date.nunique(),b.date.nunique(),V.mean(),*np.quantile(boot,[.025,.975]),len(boot),a.credit.mean(),b.credit.mean(),(a.credit.mean()+b.credit.mean())/2,(t.score==0).sum()])
r=pd.DataFrame(rows,columns='pair year mode high low high_days low_days auc p025 p975 draws high_recall low_recall balanced ties'.split())
r.to_csv('scores.csv',index=False,float_format='%.7f')
print(len(x),len(d))
print(r.round(3).to_string(index=False))
print(r.groupby(['pair','mode'])[['auc','balanced']].mean())
Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ['events.csv','counts.csv']+names))

# Secondary ranks restricted to season/time overlap.
extra=[]
for (pair,year),g in d.groupby(['pair','year']):
    t=g.assign(month=pd.to_datetime(g.slot).dt.month,block=pd.to_datetime(g.slot).dt.hour//6)
    for cols in [['month'],['month','block']]:
        vals=[]
        for _,h in t.groupby(cols):
            a=h[h.highfog==1].score.to_numpy()
            b=h[h.highfog==0].score.to_numpy()
            if len(a)*len(b):
                credit=.5+.5*np.sign(a[:,None]-b[None,:])
                vals.append([len(a),len(b),credit.size,credit.sum()])
        nh,nl,n,correct=np.array(vals).reshape(-1,4).sum(axis=0)
        extra.append([pair,year,'_'.join(cols),nh,nl,n,correct/n if n else np.nan])
z=pd.DataFrame(extra,columns='pair year match high low comparisons auc'.split())
z.to_csv('restricted.csv',index=False,float_format='%.7f')
print(z.round(3).to_string(index=False))
