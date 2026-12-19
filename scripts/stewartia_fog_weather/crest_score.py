import numpy as np,pandas as pd
from scipy.stats import spearmanr
a=pd.read_csv('crest_sites.csv',dtype={'id':str})
d=a[a.valid].copy()
models=['raw','uniform','taper','reverse','reverse200','smooth','station_z','z_reverse']
stats=[];delta=[]
rng=np.random.default_rng(222)
for group,b in [('all',d),*d.groupby('type'),('ridge_summit',d[d.type.isin(['ridge','summit'])]),('summit_DE',d[(d.type=='summit')&d.id.str.startswith('DE')]),('summit_other',d[(d.type=='summit')&~d.id.str.startswith('DE')]),('full_bins',d[d.bins==48]),('summit_full_bins',d[(d.type=='summit')&(d.bins==48)]),('loose_summit',a[(a.type=='summit')&(a.known>=600)&(a.bins>=36)&(a['diff']<=300)])]:
 for obs in ['observed','dense','same']:
    c=b[b.shared>=30] if obs=='same' else b
    n=len(c)
    if n<3:continue
    y=c[obs].to_numpy()*100
    ix=rng.integers(0,n,(5000,n))
    for m in models:
        p=c[m].to_numpy()*100;e=p-y
        stats.append([group,obs,m,n,y.mean(),p.mean(),abs(e).mean(),(e**2).mean()**.5,e.std(),spearmanr(p,y)[0]])
        if obs!='observed':continue
        for ref in ['raw','uniform']:
            v=c[ref].to_numpy()*100-y
            boot=abs(e[ix]).mean(1)-abs(v[ix]).mean(1)
            spread=e[ix].std(1)-v[ix].std(1)
            delta.append([group,m,ref,n,(abs(e)<abs(v)-1e-7).sum(),abs(e).mean()-abs(v).mean(),*np.quantile(boot,[.025,.975]),e.std()-v.std(),*np.quantile(spread,[.025,.975])])
pd.DataFrame(stats,columns='group target model n observed predicted MAE RMSE centeredRMSE rho'.split()).to_csv('crest_scores.csv',index=False,float_format='%.5f')
pd.DataFrame(delta,columns='group model ref n better mae_diff lo hi centered_diff low high'.split()).to_csv('crest_delta.csv',index=False,float_format='%.5f')
