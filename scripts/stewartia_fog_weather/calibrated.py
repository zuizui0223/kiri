import hourly as h
from hourly import *
from scipy.special import logit
from pathlib import Path
out=load('hourly')
# Exploratory recalibration after examining 2021 errors. No test labels in the transform.
for s,(k,p) in out.items():
    _,b,_=load(f'aligned_{s}_2021')
    z=logit(p[:,[labels.index('history'),labels.index('history_MLP')]])
    q=np.zeros_like(z)
    for i in np.unique(b):
        a=z[b==i]
        target=p[b==i,0].mean()
        lo=np.full(2,-40.);hi=-lo
        for _ in range(45):
            mid=(lo+hi)/2
            below=expit(a+mid).mean(0)<target
            lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
        q[b==i]=expit(a+mid)
        assert np.max(abs(q[b==i].mean(0)-target))<1e-10
    out[s]=(k,np.c_[p[:,0],q])
h.labels=['monthly_ET','shifted_history','shifted_MLP']
import os
os.makedirs('shifted',exist_ok=True)
os.chdir('shifted')
h.report(out)
