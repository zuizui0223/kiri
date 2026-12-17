from hourly import *
import hourly as h
import os
from scipy.special import logit
monthly=load('monthly')
def shift(z,groups,targets):
 q=np.zeros_like(z)
 for i in np.unique(groups):
    idx=groups==i
    lo,hi=-40.,40.
    for _ in range(45):
        mid=(lo+hi)/2
        if expit(z[idx]+mid).mean()<targets[i]:lo=mid
        else:hi=mid
    q[idx]=expit(z[idx]+mid)
 return q
out={2021:{},2022:{}}
for g in range(5):
 tr=[s for s in sites if fold(s)!=g]
 te=[s for s in sites if fold(s)==g]
 data=[load(f'aligned_{s}_{y}') for s in tr for y in [2012,2016]]
 x=np.vstack([r[0] for r in data]);k=np.concatenate([r[2] for r in data])
 model=HistGradientBoostingClassifier(max_iter=65,learning_rate=.07,max_leaf_nodes=9,min_samples_leaf=180,l2_regularization=5,early_stopping=False,random_state=16)
 model.fit(x,k)
 for s in te:
    n,k,_=A[s].sum(0)
    anchor=(k+.5)/(n+1)
    for year in out:
        a,b,y=load(f'aligned_{s}_{year}')
        z=logit(model.predict_proba(a)[:,1].clip(1e-5,1-1e-5))
        q=shift(z,b,monthly[s][:,2])
        adj=shift(logit(q),np.zeros_like(b),[anchor])
        assert abs(adj.mean()-anchor)<1e-10
        out[year][s]=(y,np.c_[q,np.full(len(y),anchor),adj])
h.labels=['shifted_history','past_rate','site_adjusted']
for year,d in out.items():
 name=f'anchor{year}'
 os.makedirs(name,exist_ok=True)
 os.chdir(name)
 h.report(d)
 os.chdir('..')
