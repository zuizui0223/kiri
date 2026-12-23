"""Spatially buffered transfer of split-period SCL anomalies."""
import numpy as np
import pandas as pd
from pathlib import Path
from pyproj import Transformer
import json
p=Path('out')
assert len(list(p.glob('*.json')))==149
d=pd.concat([pd.read_csv(f) for f in sorted(p.glob('*.csv.gz'))],ignore_index=True)
assert d.tile.nunique()==95 and len(d)==22032*14
assert not d.duplicated(['mode','scale','tile','x','y']).any()
assert d.groupby(['tile','x','y']).size().eq(14).all()
loc=[]
for tile,g in d.groupby('tile'):
    proj=Transformer.from_crs(32600+int(tile[:2]),6933,always_xy=True)
    x,y=proj.transform(g.x.mean()+500,g.y.mean()-500)
    loc.append((tile,x/1000,y/1000))
loc=pd.DataFrame(loc,columns=['tile','east','north']).set_index('tile')
pos=loc.to_numpy()
dist=np.linalg.norm(pos[:,None]-pos[None,:],axis=2)
block=np.unique(np.floor(pos/300),axis=0,return_inverse=True)[1].ravel()
rng=np.random.default_rng(20261223)
n=block.max()+1
w=rng.multinomial(n,np.full(n,1/n),size=5000)[:,block]
out=[]
fold=[]
for mode,f in d.groupby('mode'):
    bands={}
    for scale,g in f.groupby('scale'):
        s=g.groupby('tile')[['u','v','c']].sum().loc[loc.index].to_numpy()
        u,v,c=s.T
        beta=np.zeros(len(u))
        for b in range(n):
            test=block==b
            train=dist[test].min(0)>250
            assert train.sum()>10 and not (test&train).any()
            beta[test]=np.clip(c[train].sum()/u[train].sum(),0,1)
        improvement=2*beta*c-beta**2*u
        bands[scale]=s,improvement
        for t,k,gain,vv in zip(loc.index,beta,improvement,v):
            fold.append([mode,scale,t,k,gain,vv])
        def metric(key,num,den,coef=np.nan):
            low,high=np.quantile((w@num)/(w@den),[.025,.975])
            bn=np.bincount(block,weights=num)
            out.append([mode,key,coef,num.sum()/den.sum(),low,high,int((bn>0).sum()),n,int((num>0).sum()),len(num)])
        metric(scale,improvement,v,np.median(beta))
    coarse=bands['500'][1]
    mid=bands['100_within_500'][1]
    fine=bands['20_within_100'][1]
    assert np.allclose(bands['20'][0],sum(bands[k][0] for k in ['500','100_within_500','20_within_100']))
    target=bands['20'][0][:,1]
    for key,gain in [('500_on20',coarse),('100_on20',coarse+mid),('20_on20',coarse+mid+fine),('extra20_on20',fine)]:
        metric(key,gain,target)
r=pd.DataFrame(out,columns='mode scale median_beta gain lo hi positive_blocks blocks positive_tiles tiles'.split())
q=Path('transfer')
q.mkdir(exist_ok=True)
r.to_csv(q/'summary.csv',index=False)
pd.DataFrame(fold,columns='mode scale tile beta reduction baseline'.split()).join(loc.assign(block=block),on='tile').to_csv(q/'tiles.csv',index=False)
(q/'README.md').write_text(Path('docs/S2_TRANSFER.md').read_text()+'\n\n'+r.round(5).to_markdown(index=False)+'\n')
print(r.to_string(index=False))
