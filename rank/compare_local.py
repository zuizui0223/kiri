import pandas as pd,numpy as np
from scipy.stats import rankdata
from sklearn.metrics.pairwise import haversine_distances
locations=pd.concat([pd.read_csv(f,dtype={'STATION':str}) for f in ['test_locations.csv','reverse_locations.csv']]).set_index('STATION',verify_integrity=True)
import sys
wet='--moist' in sys.argv
df=pd.concat([pd.read_csv(f,dtype={'STATION':str}) for f in (['moist.csv'] if wet else ['local.csv','reverse.csv'])])
assert not df.duplicated(['STATION','regime']).any()
models=['pair','local','moist','mlp_moist'] if wet else ['pair','local','cold','both']
rng=np.random.default_rng(1217)
out=[]
for (panel,regime),d in df.groupby(['panel','regime']):
 d=d.reset_index(drop=True)
 x=d[['obs']+models].to_numpy()
 assert np.isfinite(x).all()
 block,labels=pd.factorize(d.transfer_block)
 assert block.min()>=0
 n=len(labels)
 res=rng.integers(n,size=(2000,n))
 groups=[np.flatnonzero(block==i) for i in range(n)]
 def rho(a):
    z=rankdata(a,axis=0)
    z-=z.mean(0)
    z/=np.linalg.norm(z,axis=0)
    return z[:,0]@z[:,1:]
 def report(metric,est,bs,count,sites):
    row=dict(panel=panel,regime=regime,metric=metric,n=count,sites=sites,blocks=n,**dict(zip(models,est)))
    for a,b in [(1,0),(2,0),(3,0),(3,1),(3,2)]:
        delta=bs[:,a]-bs[:,b]
        key=models[a]+'_'+models[b]
        row[key]=est[a]-est[b]
        row[key+'_lo'],row[key+'_hi']=np.nanquantile(delta,[.025,.975])
    out.append(row)
 report('rho',rho(x),np.array([rho(x[np.concatenate([groups[j] for j in r])]) for r in res]),len(d),len(d))
 h=d.ELEVATION.to_numpy()
 dist=haversine_distances(np.radians(locations.loc[d.STATION,['LATITUDE','LONGITUDE']].values))*6371
 for limit in [50,100,200,0]:
    i,j=np.where(np.triu((np.abs(h[:,None]-h)<=limit)&(x[:,0,None]!=x[:,0]),1))
    if not limit:
        i,j=np.where(np.triu((np.abs(h[:,None]-h)<=100)&(x[:,0,None]!=x[:,0])&(dist<=200)&(dist>=1),1))
        if not len(i):
            out.append(dict(panel=panel,regime=regime,metric='local100',n=0,sites=0))
            continue
    diff=x[i]-x[j]
    ok=.5+.5*np.sign(diff[:,0,None]*diff[:,1:])
    w=np.array([np.bincount(r,minlength=n) for r in res],float)
    counts=np.zeros((n,n,5))
    np.add.at(counts,(block[i],block[j]),np.c_[np.ones(len(i)),ok])
    sums=np.einsum('bi,bj,ijm->bm',w,w,counts,optimize=True)
    with np.errstate(invalid='ignore'):
        report('pair_'+str(limit) if limit else 'local100',ok.mean(0),sums[:,1:]/sums[:,:1],len(i),len(np.unique(np.r_[i,j])))
pd.DataFrame(out).to_csv('moist_scores.csv' if wet else 'local_scores.csv',index=False,float_format='%.4f')
