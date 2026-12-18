from fusion_cv import *
from scipy.stats import spearmanr
X,Y,A,B=prep()
V=np.load('profile.npy')
pred=np.load('vertical.npy')
n,k,_=B.transpose(3,0,1,2)
nn=n.sum(2);nn[nn==0]=np.nan
obs=k.sum(2)/nn
o=np.nanmean(obs,0)
q=np.einsum('ysb,smb->ysm',n,pred)/nn[:,:,None]
e=100*np.nanmean(abs(obs[:,:,None]-q),0)
g=np.array([R[s][2]>=300 for s in S])
with open('profile_influence.csv','w') as f:
 w=csv.writer(f);w.writerow('panel n sat_mae surface_mae improved sat_rho surface_rho direct_0 direct_100 direct_300 direct_600'.split())
 for label,h in [('all',np.ones(57,bool)),('high',g),('high_except_two',g&~np.isin(S,['47622099999','47818099999'])),('low',~g)]:
    cols=np.c_[np.nanmean(q[:,h][:,:,[1,3]],0),V[h,:,:4].mean(1)]
    w.writerow([label,h.sum(),*e[h].mean(0)[[1,3]],sum(e[h,1]>e[h,3]),*[spearmanr(o[h],c).statistic for c in cols.T]])
