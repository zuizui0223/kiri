import numpy as np,pandas as pd
from scipy.stats import rankdata
df=pd.read_csv('predictions.csv',dtype={'STATION':str})
assert not df.duplicated(['STATION','regime']).any()
models=list(df.columns[10:])
assert models[-1]=='pair'
rng=np.random.default_rng(61217)
rows=[]
for (panel,reg),g in df.groupby(['panel','regime']):
 for group,d in [('all',g),('500m',g[g.ELEVATION>=500])]:
    x=d[['obs']+models].to_numpy()
    assert np.isfinite(x).all()
    blocks=list(d.reset_index(drop=True).groupby('transfer_block').indices.values())
    assert sum(map(len,blocks))==len(d)
    def rho(a):
        z=rankdata(a,axis=0)
        z-=z.mean(0)
        z/=np.sqrt((z*z).sum(0))
        return z[:,0]@z[:,1:]
    r=rho(x)
    with np.errstate(invalid='ignore'):
        bs=np.array([rho(x[np.concatenate([blocks[k] for k in rng.integers(len(blocks),size=len(blocks))])]) for _ in range(2000)])
    row=dict(panel=panel,regime=reg,subset=group,n=len(d),blocks=len(blocks),zero=int((d.events==0).sum()),**dict(zip(models,r)))
    for j in [0,6]:
        lo,hi=np.nanquantile(bs[:,-1]-bs[:,j],[.025,.975])
        row.update({models[j]+'_delta_lo':lo,models[j]+'_delta_hi':hi})
    rows.append(row)
pd.DataFrame(rows).to_csv('scores.csv',index=False,float_format='%.4f')
