from multi_year import *
import sys
H=load('shelter')
S=sorted(H)
names=['prior_ET','matched_ET','shelter_ET','contact_ET','base_net','contact_net','annual_net']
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
def fitall():
    prior=load('monthly');out={}
    for g in range(5):
        tr=[s for s in S if fold(s)!=g];te=[s for s in S if fold(s)==g]
        assert not set(map(region,tr))&set(map(region,te))
        n,k,_=np.vstack([A[s] for s in tr]).T
        pred=[np.concatenate([prior[s][:,2] for s in te])]
        for j in [0,5,12]:
            data=lambda ids:np.vstack([np.c_[F[s],H[s][:,:j]] for s in ids])
            x=data(tr);u=data(te)
            model=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(x,k/n,sample_weight=n)
            pred.append(model.predict(u))
        for j,annual in [(0,True),(12,False),(12,True)]:
            x=data(tr);u=data(te);m=x.mean(0);sd=x.std(0).clip(.001)
            x=((x-m)/sd).clip(-4,4);u=((u-m)/sd).clip(-4,4)
            pred.append(np.mean([predict(fitnet(x,n,k,i,annual),u) for i in range(6)],0))
        for s,v in zip(te,np.column_stack(pred).reshape(len(te),24,-1)):out[s]=v.clip(1e-6,1-1e-6)
        print('fold',g,len(te),flush=True)
    return out
if __name__=='__main__':
 pickle.dump(fitall(),open('annual_net.pkl','wb'))
