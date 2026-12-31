"""Exploratory redistribution over observed camera cells only. No refit."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path('path36')
p=pd.read_csv(root/'predictions.csv')
out=Path('blend36')
out.mkdir(exist_ok=True)
audit=[]; scores=[];pred=[]
for site,g in p.groupby('site'):
    t=g.pivot(index=['cell','h','obs'],columns='model',values='pred').reset_index()
    h=t.h.to_numpy()
    obs=t.obs.to_numpy()
    base=t.M0_v12.to_numpy()
    band=h//50
    i,j=np.triu_indices(len(t),1)
    truth=obs[i]-obs[j]
    for model in ['M0_v12','M2_sat','M3_maxent']:
        raw=t[model].to_numpy()
        z=base.copy()
        for k in np.unique(band):
            q=band==k
            d=raw[q]-raw[q].mean()
            mu=base[q].mean()
            scale=min(1,mu/max(-d.min(),1e-12),(1-mu)/max(d.max(),1e-12))
            z[q]=mu+d*scale
            assert abs(z[q].mean()-mu)<1e-10
            audit.append([site,model,k*50,q.sum(),mu,z[q].mean(),scale])
        assert abs(z.mean()-base.mean())<1e-10 and z.min()>-1e-10 and z.max()<1+1e-10
        for cell,v in zip(t.cell,z):pred.append([site,model,cell,v])
        for scope in ['all','strict']:
            mask=(band[i]==band[j])&(abs(truth)>1e-10)
            if scope=='strict':mask&=abs(h[i]-h[j])<=10
            ids=np.arange(len(t)) if scope=='all' else np.union1d(i[mask],j[mask])
            diff=z[i]-z[j]
            rank=np.where(abs(diff)<1e-10,.5,(truth*diff>0).astype(float))
            scores.append([site,scope,model,len(ids),mask.sum(),100*abs(z[ids]-obs[ids]).mean(),100*rank[mask].mean(),100*abs(truth[mask]-diff[mask]).mean()])
pd.DataFrame(audit,columns='site model band cells base_mean new_mean scale'.split()).to_csv(out/'audit.csv',index=False)
pd.DataFrame(pred,columns='site model cell pred'.split()).to_csv(out/'predictions.csv',index=False)
s=pd.DataFrame(scores,columns='site scope model cells pairs mae_pp rank_pct gap_pp'.split())
s.to_csv(out/'scores.csv',index=False)
m=s.groupby(['scope','model'])[['mae_pp','rank_pct','gap_pp']].mean()
m.to_csv(out/'summary.csv')
print('RESULT',m.loc['all'].to_dict('index'))
