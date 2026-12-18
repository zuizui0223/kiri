import numpy as np,csv
from scipy.stats import spearmanr,rankdata
a=np.load('hours.npy')
s,y,b,t,f=a[:,:5].T
S,I,j=np.unique(s,return_index=True,return_inverse=True)
z=a[I,10];block=b[I]
def rate(ys):
 m=np.isin(y,ys);n=np.bincount(j[m],minlength=len(S))
 return np.bincount(j[m],weights=f[m],minlength=len(S))/np.maximum(n,1),n
def partial(v,z):
 X=np.c_[np.ones(len(v)),rankdata(z)]
 return rankdata(v)-X@np.linalg.lstsq(X,rankdata(v),rcond=None)[0]
with open('spatial_repeat.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('comparison sites rho adjusted_rho within_sites within_rho MAE_pp near_informative near_correct'.split())
 for label,ys,yt in [('train_primary',[2012,2015,2016,2017,2018,2019],[2023,2024]),('previous_primary',[2020,2021,2022],[2023,2024]),('year_pair',[2023],[2024]),('train_previous',[2012,2015,2016,2017,2018,2019],[2020,2021,2022])]:
    u,n=rate(ys);v,l=rate(yt)
    ok=(n>=500*len(ys))&(l>=500*len(yt))
    u=u[ok];v=v[ok];Z=z[ok];_,g=np.unique(block[ok],return_inverse=True)
    multi=np.bincount(g)[g]>=2
    center=lambda d:(d-(np.bincount(g,weights=d)/np.bincount(g))[g])[multi]
    L,R=np.where(np.triu((g[:,None]==g)&(abs(Z[:,None]-Z)<=100),1))
    prod=(u[L]-u[R])*(v[L]-v[R])
    w.writerow([label,len(u),spearmanr(u,v).statistic,np.corrcoef(partial(u,Z),partial(v,Z))[0,1],multi.sum(),spearmanr(center(u),center(v)).statistic,100*abs(u-v).mean(),sum(prod!=0),sum(prod>0)])
