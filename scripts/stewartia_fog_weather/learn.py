"""Fixed spatial folds and disjoint years. No plant data or Kiri MCI used in fitting."""
import pickle,numpy as np,csv
from stations import R
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesRegressor
from pyproj import Transformer
pr=Transformer.from_crs(4326,6933,always_xy=True)
def load(name):return pickle.load(open(name+'.pkl','rb'))
F=load('stations')
def fold(s):
 x,y=pr.transform(*R[s][:2])
 return (int(x//150000)+2*int(y//150000))%5
def neural(x,n,k,seed,hidden):
    rng=np.random.default_rng(seed)
    sizes=[x.shape[1],*hidden,1]
    sh=[(a+1,b) for a,b in zip(sizes,sizes[1:])]
    loc=np.cumsum([0]+[a*b for a,b in sh])
    def unpack(t):return [t[loc[j]:loc[j+1]].reshape(shape) for j,shape in enumerate(sh)]
    init=np.concatenate([rng.normal(0,.55/a**.5,(a*b,)) for a,b in sh])
    init[-1]=logit(k.sum()/n.sum())
    def loss(t):
        W=unpack(t);a=x;cache=[]
        for i,w in enumerate(W):
            cache.append(a)
            a=a@w[:-1]+w[-1]
            if i<len(W)-1:a=np.tanh(a)
        z=a.ravel()
        obj=(n*np.logaddexp(0,z)-k*z).sum()
        delta=(n*expit(z)-k)[:,None]
        G=[]
        for i in reversed(range(len(W))):
            G.insert(0,np.vstack([cache[i].T@delta,delta.sum(0)]).ravel())
            if i:delta=(delta@W[i][:-1].T)*(1-cache[i]**2)
        # Shrink model weights to handle station-level dependence.
        pen=12.0
        return obj+pen/2*(t[:-1]@t[:-1]),np.concatenate(G)+pen*np.r_[t[:-1],0]
    fit=minimize(loss,init,jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-8})
    assert np.isfinite(fit.fun)
    return unpack(fit.x)
def predict(net,x):
    for i,w in enumerate(net):
        x=x@w[:-1]+w[-1]
        if i<len(net)-1:x=np.tanh(x)
    return expit(x[:,0])
def fit(A):
    x=np.vstack([F[s] for s in A]);n,k,_=np.vstack(list(A.values())).T
    m=x.mean(0);sd=x.std(0).clip(.001);x=((x-m)/sd).clip(-4,4)
    trees=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(x,k/n,sample_weight=n)
    return m,sd,trees,neural(x,n,k,1,[]),[neural(x,n,k,i,[16,8,4]) for i in range(4)]
def infer(mod,a):
    m,sd,trees,lin,nets=mod
    x=((a-m)/sd).clip(-4,4)
    return np.column_stack([predict(lin,x),trees.predict(x),np.mean([predict(w,x) for w in nets],axis=0)]).clip(1e-5,1-1e-5)
def evaluate(year):
    A=load('y2012');B=load('y'+str(year));out={}
    for g in range(5):
        test=[s for s in B if fold(s)==g]
        train={s:x for s,x in A.items() if fold(s)!=g}
        assert set(test).isdisjoint(train)
        if not test:continue
        mod=fit(train)
        for s in test:out[s]=infer(mod,F[s])
    ids=sorted(out)
    P=np.stack([out[s] for s in ids])
    n,k,low=np.stack([B[s] for s in ids]).transpose(2,0,1)
    X=-(k[:,:,None]*np.log(P)+(n-k)[:,:,None]*np.log1p(-P)).sum(1)
    G=np.array([tuple(np.floor(np.array(pr.transform(*R[s][:2]))/150000)) for s in ids])
    blocks=np.unique(G,axis=0,return_inverse=True)[1].ravel()
    T=np.array([X[blocks==b].sum(0) for b in np.unique(blocks)])
    bs=T[np.random.default_rng(123).integers(len(T),size=(3999,len(T)))].sum(1)
    print(year,len(A),len(ids),len(T),n.sum(),k.sum(),flush=True)
    with open(f'scores{year}.csv','w') as f:
        w=csv.writer(f);w.writerow('model loss gain lower upper auc spearman mean_pred mean_obs'.split())
        for j,name in enumerate(['linear','trees','deep']):
            p=P[:,:,j]
            auc=roc_auc_score(np.r_[np.ones(n.size),np.zeros(n.size)],np.tile(p.ravel(),2),sample_weight=np.r_[k.ravel(),(n-k).ravel()])
            rate=np.average(p,axis=1,weights=n)
            row=[name,*np.round([X[:,j].sum()/n.sum(),100*(1-X[:,j].sum()/X[:,0].sum()),*np.percentile(100*(1-bs[:,j]/bs[:,0]),[2.5,97.5]),auc,spearmanr(rate,k.sum(1)/n.sum(1)).statistic,(n*p).sum()/n.sum(),k.sum()/n.sum()],7)]
            print(row,flush=True);w.writerow(row)
    np.savez(f'oof{year}.npz',ids=ids,P=P,n=n,k=k,low=low,blocks=blocks)
if __name__=='__main__':
 import sys
 evaluate(int(sys.argv[1]))
