import csv,numpy as np
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import average_precision_score
A=np.load('hours.npy')
out=[]
for task in ['presence','onset']:
 files=[np.load(f'hours_{task}{i}.npz') for i in range(5)]
 idx=np.concatenate([v['idx'] for v in files])
 s,y,b,t,f,r,prior,z=A[idx][:,[0,1,2,3,4,5,6,10]].T
 for label,ys in [('primary',[2023,2024]),('previous',[2020,2021,2022]),('earlier',[2013,2014])]:
    include=set.intersection(*[set(np.where(np.bincount(s[y==yr].astype(int))>=500)[0]) for yr in ys])
    ok=np.isin(y,ys)&np.isin(s,list(include))
    sites,i,j=np.unique(s[ok],return_index=True,return_inverse=True)
    Z=z[ok][i]
    groups,g=np.unique(b[ok][i],return_inverse=True)
    def avg(v):return np.bincount(j,weights=v)/np.bincount(j)
    obs=avg(f[ok])
    n=np.bincount(g);m=n[g]>=2
    def ctr(v):return (v-np.bincount(g,weights=v)[g]/n[g])[m]
    def resid(v):
        X=np.c_[np.ones(len(v)),rankdata(Z)]
        return rankdata(v)-X@np.linalg.lstsq(X,rankdata(v),rcond=None)[0]
    for key in ['terrain_weather','cloud','lcl','both','contact']:
        p=np.concatenate([v[key] for v in files])[ok]
        pred=avg(p)
        err=100*(pred-obs)
        jk=[abs(err[g!=i]).mean() for i in range(len(groups))]
        if key=='terrain_weather':baseline=np.array(jk)
        delta=np.array(jk)-baseline
        out.append([task,label,key,len(obs),len(j),int(f[ok].sum()),m.sum(),*np.round([average_precision_score(f[ok],p),abs(err).mean(),np.sqrt((ctr(err)**2).mean()),spearmanr(pred,obs).statistic,np.corrcoef(resid(pred),resid(obs))[0,1],spearmanr(ctr(pred),ctr(obs)).statistic,delta.min(),delta.max()],8)])
with open('hours_spatial.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('task period model sites hours positives multi_sites AP MAE_pp within_RMSE_pp rho partial_rho_elev within_rho min_jack_MAE_delta max_jack_MAE_delta'.split())
 w.writerows(out)
