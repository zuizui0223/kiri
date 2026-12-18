from fusion_counts import *
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from pyproj import Geod
def fitnet(x,n,k,seed,annual):
    rng=np.random.default_rng(seed)
    dims=[x.shape[1],16,8,4,1]
    shapes=[(a+1,b) for a,b in zip(dims,dims[1:])]
    loc=np.cumsum([0]+[a*b for a,b in shapes])
    def unpack(t):return [t[loc[i]:loc[i+1]].reshape(sh) for i,sh in enumerate(shapes)]
    init=np.concatenate([rng.normal(0,.7/np.sqrt(a),a*b) for a,b in shapes])
    init[-1]=logit(k.sum()/n.sum())
    ns=n.reshape(-1,24);ks=k.reshape(-1,24)
    N=ns.sum(1);K=ks.sum(1)
    def loss(t):
        W=unpack(t);a=x;cache=[]
        for i,w in enumerate(W):
            cache.append(a)
            a=a@w[:-1]+w[-1]
            if i<3:a=np.tanh(a)
        z=a.ravel();p=expit(z)
        # Normalize the monthly loss by each site's number of positive reports.
        div=np.repeat(K+10,24)
        obj=np.sum((n*np.logaddexp(0,z)-k*z)/div)
        grad=(n*p-k)/div
        if annual:
            pred=(ns*p.reshape(-1,24)).sum(1)
            d=np.log((pred+.5)/(K+.5))
            h=np.sqrt(1+d*d)
            obj+=2*np.sum(h-1)
            grad+=np.repeat(2*d/h/(pred+.5),24)*n*p*(1-p)
        delta=grad[:,None];G=[]
        for i in reversed(range(len(W))):
            G.insert(0,np.vstack([cache[i].T@delta,delta.sum(0)]).ravel())
            if i:delta=(delta@W[i][:-1].T)*(1-cache[i]**2)
        return obj+.5*(t[:-1]@t[:-1]),np.concatenate(G)+np.r_[t[:-1],0]
    if seed==0:
        v=rng.normal(size=len(init));v/=np.linalg.norm(v)
        fd=(loss(init+1e-5*v)[0]-loss(init-1e-5*v)[0])/2e-5
        assert abs(fd-loss(init)[1]@v)<1e-5
    r=minimize(loss,init,jac=True,method='L-BFGS-B',options={'maxiter':180})
    assert np.isfinite(r.fun)
    return unpack(r.x)

def predict(w,x):
    for a in w[:-1]:x=np.tanh(x@a[:-1]+a[-1])
    return expit((x@w[-1][:-1]+w[-1][-1]).ravel())
def prep():
    f=np.load('fusion.npz')
    assert list(f['ids'])==S
    data=np.array([[np.load(f'{s}_{y}.npy') for s in S] for y in YRS])
    print(data.sum((1,2)),(data[:,:,:,0].sum(2)>0).sum(1))
    assert (data[:3,:,:,0].sum(0)>0).all()
    return f['X'],f['Y'],data[:3].sum(0),data[3:]
def run():
    X,Y,A,B=prep()
    geod=Geod(ellps='WGS84')
    from joblib import Parallel,delayed
    def station(i,s):
        tr=np.array([geod.inv(*R[s][:2],*R[j][:2])[2]>150000 for j in S])
        assert not tr[i]
        n,k,_=np.vstack(A[tr]).T
        # Partial out terrain, calendar and phase with station exclusions.
        t=X[:,:,:8].reshape(-1,8)
        sat=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=32,random_state=389,n_jobs=1)
        sat.fit(t[np.repeat(tr,24)],np.vstack(Y[tr]))
        resid=Y-sat.predict(t).reshape(Y.shape)
        results=[]
        for a in [X[:,:,:8],X,np.concatenate([X,resid[:,:,:1]],2),np.concatenate([X,resid],2)]:
            x=np.vstack(a[tr]);v=a[i]
            et=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=10,random_state=101,n_jobs=1)
            results.append(et.fit(x,k/n,sample_weight=n).predict(v))
            m=x.mean(0);sd=x.std(0).clip(.001)
            x=((x-m)/sd).clip(-3,3);v=((v-m)/sd).clip(-3,3)
            results.append(np.mean([predict(fitnet(x,n,k,r,True),v) for r in range(4)],0))

        print(i,s,tr.sum(),flush=True)
        return results
    out=Parallel(n_jobs=5)(delayed(station)(i,s) for i,s in enumerate(S))
    assert np.isfinite(out).all()
    np.save('parallel.npy',out)
if __name__=='__main__':run()
