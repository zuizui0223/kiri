from hourly import *
import hourly as h
import os
from scipy.special import logit
monthly=load('monthly')
out={}
for g in range(5):
 tr=[s for s in sites if fold(s)!=g]
 te=[s for s in sites if fold(s)==g and Path(f'aligned_{s}_2022.pkl').exists()]
 if not te:continue
 data=[load(f'aligned_{s}_{y}') for s in tr for y in [2012,2016]]
 x=np.vstack([r[0] for r in data]);k=np.concatenate([r[2] for r in data])
 model=HistGradientBoostingClassifier(max_iter=65,learning_rate=.07,max_leaf_nodes=9,min_samples_leaf=180,l2_regularization=5,early_stopping=False,random_state=16)
 model.fit(x,k)
 for s in te:
    a,b,y=load(f'aligned_{s}_2022')
    p=monthly[s][b,2]
    z=logit(model.predict_proba(a)[:,1].clip(1e-5,1-1e-5))
    q=np.zeros_like(z)
    for i in np.unique(b):
        idx=b==i
        lo,hi=-40.,40.
        target=p[idx].mean()
        for _ in range(45):
            mid=(lo+hi)/2
            if expit(z[idx]+mid).mean()<target:lo=mid
            else:hi=mid
        q[idx]=expit(z[idx]+mid)
        assert abs(q[idx].mean()-target)<1e-10
    out[s]=(y,np.c_[p,q])
h.labels=['monthly_ET','shifted_history']
os.makedirs('repeat',exist_ok=True)
os.chdir('repeat')
h.report(out)
