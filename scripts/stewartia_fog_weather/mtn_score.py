from mtn_audit import *
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
D=np.load('mtn_x.npy')
assert D.shape==(len(N),9)
P=N.reshape(-1,2)
ok=np.isfinite(D).all(1).reshape(-1,2).all(1)
d=D.reshape(-1,2,9)[ok]
P=P[ok]
assert (s[P[:,0]]==s[P[:,1]]).all() and (f[P]==[1,0]).all()
B,ix=np.unique(b[P[:,0]],return_inverse=True)
K=len(B)
print('pairs,blocks',len(P),K,np.bincount(ix))
W=np.random.default_rng(128).multinomial(K,np.ones(K)/K,4000)[:,ix]
def summary(r):
 return [r.mean(),*np.percentile((W@r)/W.sum(1),[2.5,97.5])]
def margin(key):
 v=logit(pred[key][P].astype(float).clip(1e-8,1-1e-8))
 return v[:,0]-v[:,1]
delta=d[:,0]-d[:,1]
with open('mtn_features.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('feature case_mean control_mean difference lo hi'.split())
 for j,name in enumerate('cloudbase_gap_km lcl_gap_km low_cloud lift wind thermal_gap_K texture_K split_K change_K'.split()):
    w.writerow([name,*np.round([*d[:,:,j].mean(0),*summary(delta[:,j])],6)])
# Matched conditional logistic regression, a single L2 penalty fixed before scoring.
def predict(X):
 r=np.zeros(len(X))
 for k in range(K):
    train=ix!=k
    scale=np.sqrt((X[train]**2).mean(0)).clip(.001)
    A=(X/scale).clip(-5,5)
    v=A[train]
    model=LogisticRegression(C=.05,fit_intercept=False)
    model.fit(np.r_[v,-v],np.repeat([1,0],len(v)))
    r[~train]=model.decision_function(A[~train])
 return r
base=margin('fixed')[:,None]
z={'MoE':base,'ERA5':delta[:,:5],'AHI':delta[:,5:],'MoE_ERA5':np.c_[base,delta[:,:5]],'MoE_AHI':np.c_[base,delta[:,5:]],'MoE_ERA5_AHI':np.c_[base,delta],'ERA5_AHI':delta}
r={key:predict(v) for key,v in z.items()}
def hit(q):return (np.sign(q)+1)/2
def loss(q):return np.logaddexp(0,-q)
with open('mtn_matched.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('model ref pairs blocks accuracy lo hi delta dlo dhi logloss dloss llo lhi macro_accuracy'.split())
 for key,ref in [(k,'MoE') for k in z]+[('MoE_ERA5_AHI','MoE_ERA5'),('ERA5_AHI','ERA5')]:
    h=hit(r[key]);l=loss(r[key])
    w.writerow([key,ref,len(h),K,*np.round([*summary(h),*summary(h-hit(r[ref])),l.mean(),*summary(l-loss(r[ref])),np.mean([h[ix==k].mean() for k in range(K)])],6)])
print('raw fixed',hit(base[:,0]).mean(),'lag',np.unique(abs((t[P[:,0]]-t[P[:,1]]+12)%24-12),return_counts=True))
