import csv,numpy as np
from multi_year import region,R
from scipy.stats import spearmanr
rows=list(csv.DictReader(open('international_sites.csv')))
lookup={v[-1]:region(s) for s,v in R.items()}
sites=sorted(set(r['site'] for r in rows))
assert len(sites)==9
m=list(rows[0])[5:]
with open('transfer_check.csv','w') as f:
 w=csv.writer(f);w.writerow('model reference mae_pp gain_pp lower upper sites_improved rho_mean rho_min_leave_one_out'.split())
 a=np.stack([np.array([[float(r[k]) for k in ['observed']+m] for r in rows if r['site']==s]) for s in sites])
 e=100*np.mean(abs(a[:,:,1:]-a[:,:,:1]),axis=1)
 G=np.unique([lookup[s] for s in sites],axis=0,return_inverse=True)[1].ravel()
 z=np.array([np.r_[sum(G==b),e[G==b].sum(0)] for b in np.unique(G)])
 bs=z[np.random.default_rng(123).integers(len(z),size=(4999,len(z)))].sum(1)
 bs=bs[:,1:]/bs[:,0:1]
 v=a.mean(1)
 for j,name in enumerate(m):
    for ref in (['prior_ET','local_MLP'] if name in ['pooled_MLP','frozen_MLP','adjusted_MLP'] else ['prior_ET']):
        k=m.index(ref)
        rho=spearmanr(v[:,0],v[:,j+1]).statistic
        loo=min(spearmanr(np.delete(v[:,0],i),np.delete(v[:,j+1],i)).statistic for i in range(len(v)))
        w.writerow([name,ref,*np.round([e[:,j].mean(),(e[:,k]-e[:,j]).mean(),*np.percentile(bs[:,k]-bs[:,j],[2.5,97.5]),sum(e[:,k]>e[:,j]),rho,loo],5)])
