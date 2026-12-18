import pandas as pd,numpy as np
from scipy.stats import rankdata
d=pd.read_csv('sat_rank.csv',dtype={'STATION':str})
assert not d.duplicated(['STATION','year']).any()
models=['mci','equal0','equal1','moe0','moe1']
rng=np.random.default_rng(1218)
rows=[]
for scope,u in [('all',d)]+list(d.groupby('year'))+[(f'omit{i}',d[d.box!=i]) for i in range(4)]:
 x=u[['obs']+models].values
 def score(x):
    z=rankdata(x,axis=0)
    z-=z.mean(0)
    z/=np.linalg.norm(z,axis=0)
    return z[:,0]@z[:,1:]
 v=score(x)
 row=dict(scope=scope,n=len(x),**dict(zip(models,v)))
 groups=list(u.groupby('STATION').indices.values())
 if not str(scope).startswith('omit'):
    bs=np.array([score(x[np.concatenate([groups[i] for i in r])]) for r in rng.integers(len(groups),size=(2000,len(groups)))])
    for a,b in [(4,3),(4,2),(4,0)]:
        name=models[a]+'_'+models[b]
        row[name]=v[a]-v[b]
        row[name+'_lo'],row[name+'_hi']=np.quantile(bs[:,a]-bs[:,b],[.025,.975])
 rows.append(row)
pd.DataFrame(rows).to_csv('sat_scores.csv',index=False,float_format='%.4f')
# Compare only sites scored by exactly the same fitted model.
pairs=[]
for (year,box),g in d.groupby(['year','box']):
 x=g[['obs']+models].values
 i,j=np.where(x[:,0,None]>x[:,0])
 z=x[i,1:]-x[j,1:]
 pairs.append(dict(year=year,box=box,n=len(i),**dict(zip(models,(.5+.5*np.sign(z)).mean(0)))))
p=pd.DataFrame(pairs)
p.to_csv('sat_within.csv',index=False,float_format='%.5f')
print(p, p[models].mean(),np.average(p[models],axis=0,weights=p.n))
