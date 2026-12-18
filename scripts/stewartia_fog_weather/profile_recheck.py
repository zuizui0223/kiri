from fusion_extra import years
from profile_score import *
with open('profile_extra.csv','w') as f:
 w=csv.writer(f);w.writerow('year sample model n mae_pp rho'.split())
 for year in years:
    n,k,_=np.array([np.load(f'{s}_{year}.npy') for s in S]).transpose(2,0,1)
    den=n.sum(1)
    for panel,mask in [('all',den>0),('high',(den>0)&np.array([R[s][2]>=300 for s in S]))]:
        obs=k[mask].sum(1)/den[mask]
        p=np.einsum('sb,smb->sm',n[mask],pred[mask])/den[mask,None]
        for i,name in enumerate(names):
            w.writerow([year,panel,name,mask.sum(),round(100*abs(obs-p[:,i]).mean(),6),round(spearmanr(obs,p[:,i]).statistic,6)])
