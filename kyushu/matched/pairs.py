"""Run in kyushu/ after extract.py."""
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from scipy.stats import binomtest
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
q=d[(d.target==0)&d.species.notna()&d.annual.notna()].copy()
q['early']=q.year.le(2010)
b=q.groupby('unit').agg(dict(x='mean',y='mean',z='mean',annual='mean',species='nunique',key='size',early='mean',
                            datasetKey=lambda a:a.mode().iloc[0]))
assert len(b)==905
i,j=np.triu_indices(len(b),1)
X,Y,Z,M,S,N,E,D=b.to_numpy().T
X,Y,Z,M,S,N,E=[np.asarray(z,float) for z in (X,Y,Z,M,S,N,E)]
dist=np.hypot((X[i]-X[j])*94,(Y[i]-Y[j])*111)
dz=abs(Z[i]-Z[j])
dm=abs(M[i]-M[j])*100
same=(D[i]==D[j])&(np.minimum(S[i],5)==np.minimum(S[j],5))&(np.maximum(N[i],N[j])<=2*np.minimum(N[i],N[j]))&(abs(E[i]-E[j])<=.5)
def match(radius,height,gap,strict=False):
    use=(dist<=radius)&(dz<=height)&(dm>=gap)&same
    if strict: use &= (S[i]==S[j])&(N[i]==N[j])&(E[i]==E[j])
    left,right=i[use],j[use]
    h=np.where(M[left]>M[right],left,right)
    l=np.where(M[left]>M[right],right,left)
    n=len(h)
    A=coo_matrix((np.ones(n*2),(np.r_[h,l],np.tile(np.arange(n),2))),shape=(len(b),n))
    cost=dz[use]/height+dist[use]/radius+abs(np.log(N[h]/N[l]))+abs(E[h]-E[l])
    altitude=Z[h]-Z[l]
    con=[LinearConstraint(A,0,1),LinearConstraint(np.vstack([altitude-2,-altitude-2]),-np.inf,0)]
    fit=milp(-np.ones(n)+cost/(5*n),integrality=1,bounds=Bounds(0,1),constraints=con,
             options={'mip_rel_gap':0})
    assert fit.success
    keep=fit.x>.5
    h,l=h[keep],l[keep]
    assert len(set(np.r_[h,l]))==2*len(h) and np.all(M[h]>M[l])
    assert abs(np.mean(Z[h]-Z[l]))<=2.00001
    return n,h,l,dist[use][keep]

settings=[('primary',30,50,1),('tight',30,25,1),('local',20,50,1),('wide',50,50,1),
          ('small_gap',30,50,.5),('large_gap',30,50,2),('exact',30,50,1)]
pairs={name:match(r,z,m,name=='exact') for name,r,z,m in settings}
t=d[(d.target==1)&d.unit.isin(b.index)]
assert t.unit.nunique()==203
freq=t.groupby('species').unit.nunique()
targets=['family']+freq[freq>=20].index.tolist()
def block_test(values):
    # Distribution of the signed sum under independent midpoint-block flips
    mass=np.ones(1)
    for v in abs(values):
        if v: mass=(np.pad(mass,(0,2*v))+np.pad(mass,(2*v,0)))/2
    return mass[abs(np.arange(len(mass))-len(mass)//2)>=abs(values.sum())].sum()

rows=[];balance=[]
for name,r,z,m in settings:
    n,h,l,km=pairs[name]
    group=np.floor(X[h]+X[l])*1000+np.floor(Y[h]+Y[l])
    balance.append([name,r,z,m,n,len(h),len(set(group)),np.median(km),np.median(abs(Z[h]-Z[l])),
                    np.mean(Z[h]-Z[l]),np.median((M[h]-M[l])*100),np.mean((M[h]-M[l])*100),
                    np.mean(np.log(N[h]/N[l])),np.mean(S[h]-S[l]),np.mean(E[h]-E[l])])
    for tax in targets:
        y=b.index.isin(t.unit if tax=='family' else t[t.species==tax].unit).astype(int)
        diff=y[h]-y[l]
        pos,neg=(diff==1).sum(),(diff==-1).sum()
        p=binomtest(pos,pos+neg).pvalue if pos+neg else np.nan
        u=pd.DataFrame({'d':diff}).groupby(group).d.agg(['sum','size']).values
        boot=np.random.default_rng(602).choice(u,(9999,len(u)),axis=0).sum(1)
        lo,hi=np.quantile(100*boot[:,0]/boot[:,1],[.025,.975])
        loo=100*(diff.sum()-u[:,0])/(len(h)-u[:,1])
        rows.append([name,tax,len(h),y[h].sum(),y[l].sum(),pos,neg,(diff!=0).sum(),
                     100*diff.mean(),lo,hi,p,block_test(u[:,0]),loo.min(),loo.max()])
a=pd.DataFrame(balance,columns='scenario radius_km height_m gap_pp eligible pairs blocks km_med abs_z_med dz_mean gap_med gap_mean log_count_diff richness_diff early_diff'.split())
o=pd.DataFrame(rows,columns='scenario target pairs high low high_only low_only discordant diff_pp lo hi p_exact p_block loo_min loo_max'.split())
assert len(o)==56 and (o.high-o.low==o.high_only-o.low_only).all()
a.to_csv('matched/balance.csv',index=False,float_format='%.7f')
print(a.round(3).to_string(index=False))
print(o.query("target=='family' or scenario=='primary'").round(3).to_string(index=False))

from scipy.stats import false_discovery_control
o['q_block']=false_discovery_control(o.p_block)
o.to_csv('matched/results.csv',index=False,float_format='%.7f')
y=b.index.isin(t[t.species=='Vandenboschia quelpaertensis'].unit)
for side in (1,2):
    ids=np.unique(np.concatenate([v[side] for v in pairs.values()]))
    print('Unique Vq cells on side',side,y[ids].sum())
print('minimum BH',o.q_block.min())
