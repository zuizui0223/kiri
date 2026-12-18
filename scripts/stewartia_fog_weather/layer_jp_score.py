from fusion_cv import prep,S,R,np,csv
from scipy.stats import spearmanr
from pyproj import Transformer
X,Y,A,B=prep()
pred=np.load('layer_forecasts.npy')
assert pred.shape==(57,8,24) and np.all((pred>=0)&(pred<=1))
n,k,_=B.transpose(3,0,1,2)
nn=n.sum(2);nn[nn==0]=np.nan
obs=k.sum(2)/nn
p=np.einsum('ysb,smb->ysm',n,pred)/nn[:,:,None]
err=100*np.nanmean(abs(obs[:,:,None]-p),0)
o=np.nanmean(obs,0);q=np.nanmean(p,0)
names=[a+'_'+m for a in ['sat','band','shift','relative'] for m in ['ET','NN']]
pr=Transformer.from_crs(4326,6933,always_xy=True)
groups=np.array([np.floor(np.array(pr.transform(*R[s][:2]))/150000) for s in S])
with open('layer_jp_station.csv','w') as f:
 w=csv.writer(f);w.writerow(['station','obs_pct',*names,*['mae_'+a for a in names]])
 for s,a,b,c in zip(S,o,q,err):w.writerow([s,*np.round(np.r_[100*a,100*b,c],6)])
with open('layer_jp_metrics.csv','w') as f:
 w=csv.writer(f);w.writerow('sample model n blocks mae_pp rho avg_bias_pp'.split())
 with open('layer_jp_gain.csv','w') as g:
    v=csv.writer(g);v.writerow('sample candidate baseline improvement_pp lo hi improved'.split())
    for label,h in [('all',np.ones(57,bool)),('mountain',np.array([R[s][2]>=300 for s in S])),('no_Nikko',np.array(S)!='47690099999')]:
        bins=np.unique(groups[h],axis=0,return_inverse=True)[1].ravel()
        J=bins.max()+1
        for i,name in enumerate(names):
            w.writerow([label,name,h.sum(),J,*np.round([err[h,i].mean(),spearmanr(o[h],q[h,i]).statistic,100*(q[h,i]-o[h]).mean()],6)])
        for i,j in [(2,0),(3,1),(4,0),(5,1),(6,0),(7,1),(4,2),(5,3),(4,6),(5,7),(5,4)]:
            d=err[h,j]-err[h,i]
            z=np.array([[sum(bins==b),sum(d[bins==b])] for b in range(J)])
            r=z[np.random.default_rng(411).integers(J,size=(4999,J))].sum(1)
            v.writerow([label,names[i],names[j],*np.round([d.mean(),*np.percentile(r[:,1]/r[:,0],[2.5,97.5])],6),sum(d>0)])
with open('layer_jp_years.csv','w') as f:
 w=csv.writer(f);w.writerow('year model n mae_pp rho'.split())
 for y,u,v in zip([2018,2020,2021,2022],obs,p):
    h=np.isfinite(u)
    for i,name in enumerate(names):
        w.writerow([y,name,h.sum(),round(100*abs(u[h]-v[h,i]).mean(),6),round(spearmanr(u[h],v[h,i]).statistic,6)])
