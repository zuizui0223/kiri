import csv,numpy as np
from scipy.stats import spearmanr,rankdata
A=np.load('hours.npy')
s,y,b,t,f=A[:,:5].T
F=[np.load(f'spatial_pred{i}.npz') for i in range(5)]
idx=np.concatenate([v['idx'] for v in F])
with open('spatial_season.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('period model sites hours positives MAE_pp within_RMSE_pp rho partial_rho within_rho'.split())
 for season in ['JJA','JA']:
    months=A[:,9]>=(6 if season=='JJA' else 7)
    m=months&(y>=2023)
    sites=np.unique(s[m])
    for yr in [2023,2024]:
        a1,n=np.unique(s[m&(y==yr)],return_counts=True)
        sites=np.intersect1d(sites,a1[n>=500])
    m&=np.isin(s,sites)
    _,first,g=np.unique(s[idx][m[idx]],return_index=True,return_inverse=True)
    j=idx[m[idx]]
    Z=A[j[first],10];_,k=np.unique(b[j[first]],return_inverse=True)
    multi=np.bincount(k)[k]>=2
    def ctr(d):return (d-(np.bincount(k,weights=d)/np.bincount(k))[k])[multi]
    def adj(d):
        X=np.c_[np.ones(len(d)),rankdata(Z)]
        return rankdata(d)-X@np.linalg.lstsq(X,rankdata(d),rcond=None)[0]
    avg=lambda v:np.bincount(g,weights=v)/np.bincount(g)
    obs=avg(f[j])
    models={key:avg(np.concatenate([v[key] for v in F])[m[idx]]) for key in F[0].files if key!='idx'}
    for key,yrs in [('train_obs',[2012,2015,2016,2017,2018,2019]),('previous_obs',[2020,2021,2022])]:
        p=(np.isin(y,yrs)&months)
        models[key]=np.array([f[p&(s==i)].mean() for i in sites])
    for key,v in models.items():
        w.writerow([season,key,len(sites),len(j),int(f[j].sum()),*np.round([100*abs(obs-v).mean(),100*np.sqrt(np.mean(ctr(obs-v)**2)),spearmanr(obs,v).statistic,np.corrcoef(adj(obs),adj(v))[0,1],spearmanr(ctr(obs),ctr(v)).statistic],6)])
