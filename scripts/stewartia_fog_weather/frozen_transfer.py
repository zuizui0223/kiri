from international import *
from scipy.optimize import minimize
def hidden(net,v):
    for w in net[:-1]:v=np.tanh(v@w[:-1]+w[-1])
    return np.c_[v,np.ones(len(v))]
def adapt(src):
    x=np.vstack([X[s] for s in src])
    n,k=np.vstack([a[:,:2] for a in src.values()]).T
    m=x.mean(0);sd=x.std(0).clip(.001)
    x=((x-m)/sd).clip(-4,4)
    nets=[fitnet(x,n,k,i,True) for i in range(6)]
    out={}
    for s in target:
        tr=[j for j in S if km(s,j)>150]
        n,k,_=np.vstack([A[j] for j in tr]).T
        weight=1/np.repeat(k.reshape(-1,24).sum(1)+10,24)
        v=((np.vstack([X[j] for j in tr])-m)/sd).clip(-4,4)
        test=((X[s]-m)/sd).clip(-4,4)
        preds=[]
        for net in nets:
            a=hidden(net,v);b=hidden(net,test)
            prior=net[-1].ravel()
            def loss(w):
                z=a@w
                diff=w-prior
                diff[-1]=0
                return weight@(n*np.logaddexp(0,z)-k*z)+.5*(diff@diff),a.T@(weight*(n*expit(z)-k))+diff
            r=minimize(loss,prior,method='L-BFGS-B',jac=True)
            assert r.success
            preds.append(expit(b@r.x))
        out[s]=np.mean(preds,axis=0)
    return out
if __name__=='__main__':
    out=load('international')
    p=adapt(load('foreign'))
    models.append('frozen_MLP')
    score({s:np.c_[out[s],p[s]] for s in target})
