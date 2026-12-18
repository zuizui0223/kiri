from fusion_cv import *
from joblib import Parallel,delayed
def run():
    X,Y,A,B=prep()
    P=np.load('layer_japan.npy')
    geod=Geod(ellps='WGS84')
    def station(i,s):
        tr=np.array([geod.inv(*R[s][:2],*R[j][:2])[2]>150000 for j in S])
        assert not tr[i]
        n,k,_=np.vstack(A[tr]).T
        t=X[:,:,:8].reshape(-1,8)
        sat=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=32,random_state=389,n_jobs=1)
        sat.fit(t[np.repeat(tr,24)],np.vstack(Y[tr]))
        resid=Y-sat.predict(t).reshape(Y.shape)
        base=np.concatenate([X,resid[:,:,:1]],2)
        results=[]
        for a in [base,np.concatenate([base,P[:,:,:1]],2),np.concatenate([base,P[:,:,1:2]],2),np.concatenate([base,P[:,:,2:3]],2)]:
            x=np.vstack(a[tr]);v=a[i]
            et=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=10,random_state=101,n_jobs=1)
            results.append(et.fit(x,k/n,sample_weight=n).predict(v))
            m=x.mean(0);sd=x.std(0).clip(.001)
            x=((x-m)/sd).clip(-3,3);v=((v-m)/sd).clip(-3,3)
            results.append(np.mean([predict(fitnet(x,n,k,r,True),v) for r in range(4)],0))
        print(i,s,flush=True)
        return results
    out=np.array(Parallel(n_jobs=6)(delayed(station)(i,s) for i,s in enumerate(S)))
    assert np.isfinite(out).all()
    assert np.allclose(out[:,:2],np.load('parallel.npy')[:,4:6],atol=1e-7)
    np.save('layer_forecasts.npy',out)
if __name__=='__main__':run()
