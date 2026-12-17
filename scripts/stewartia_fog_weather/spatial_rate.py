from multi_year import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
W=load('terrain_wind')
S=sorted(W)
models=['height','monthly_ET','humidity','wind','reverse','annual_base','annual_wind','prior_ET']
def fit_models():
 out={}
 prior=load("monthly")
 for f in range(5):
    tr=[s for s in S if fold(s)!=f]
    te=[s for s in S if fold(s)==f]
    assert not set(map(region,tr))&set(map(region,te))
    def cov(s,j):
        if j==0:return F[s][:,[0,1,2,12]]
        if j==1:return F[s]
        cols={2:[0,1,2],3:[0,1,2,3,4,5],4:[0,1,2,6,7,8]}[j]
        return np.c_[F[s],W[s][:,cols]]
    n,k,_=np.vstack([A[s] for s in tr]).T
    P=[]
    for j in range(5):
        x=np.vstack([cov(s,j) for s in tr])
        a=np.vstack([cov(s,j) for s in te])
        model=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(x,k/n,sample_weight=n)
        P.append(model.predict(a).reshape(len(te),24))
    N,K,_=np.stack([A[s].sum(0) for s in tr]).T
    for j in [1,3]:
        x=np.stack([cov(s,j).mean(0) for s in tr])
        a=np.stack([cov(s,j).mean(0) for s in te])
        reg=make_pipeline(StandardScaler(),Ridge(alpha=12)).fit(x,np.log((K+.5)/(N+1)))
        P.append(np.repeat(np.exp(reg.predict(a))[:,None],24,axis=1))
    P.append(np.stack([prior[s][:,2] for s in te]))
    for i,s in enumerate(te):out[s]=np.stack(P,axis=2)[i].clip(1e-5,1-1e-5)
 return out
def rate(z):
 return z[:,1].sum()/z[:,0].sum()
def run(out):
 with open('spatial_rate.csv','w') as f,open('spatial_stations.csv','w') as ff,open('wind_test.csv','w') as fff:
    w,q,u=map(csv.writer,[f,ff,fff])
    w.writerow('year subset sites blocks reports fog model mae_pp rho bias_pp gain_pp lo hi wins'.split())
    q.writerow(['year','site','elevation','reports','fog','obs',*models])
    u.writerow('year subset reference candidate gain_pp lo hi wins'.split())
    for year in [2021,2022,2020]:
        B=load('y'+str(year))
        for label in ['all','high','low']:
            ids=[s for s in S if s in B and (label=='all' or (R[s][2]>=300)==(label=='high'))]
            G=np.unique([region(s) for s in ids],axis=0,return_inverse=True)[1].ravel()
            obs=np.array([rate(B[s]) for s in ids])
            pred=np.stack([np.average(out[s],axis=0,weights=B[s][:,0]) for s in ids])
            if label=='all':
                for i,s in enumerate(ids):q.writerow([year,R[s][-1],R[s][2],*B[s].sum(0)[:2],*np.round([obs[i],*pred[i]],8)])
            err=100*(pred-obs[:,None]);e=abs(err)
            z=np.array([np.r_[sum(G==b),e[G==b].sum(0)] for b in np.unique(G)])
            bs=z[np.random.default_rng(123).integers(len(z),size=(4999,len(z)))].sum(1)
            bs=bs[:,1:]/bs[:,0:1]
            def diff(a,b):
                return [e[:,a].mean()-e[:,b].mean(),*np.percentile(bs[:,a]-bs[:,b],[2.5,97.5]),(e[:,a]>e[:,b]).sum()]
            for j,name in enumerate(models):
                w.writerow([year,label,len(ids),len(z),*sum(B[s].sum(0) for s in ids)[:2],name,*np.round([e[:,j].mean(),spearmanr(obs,pred[:,j]).statistic,err[:,j].mean(),*diff(1,j)],6)])
            for a,b in [(2,3),(4,3),(5,6),(0,3),(7,3),(7,6)]:
                u.writerow([year,label,models[a],models[b],*np.round(diff(a,b),6)])
if __name__=='__main__':run(fit_models())
