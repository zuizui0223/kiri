from learn import *
from era_inputs import D
A={s:sum(a[s] for a in [D[2012],D[2016],load('y2019')] if s in a) for s in sorted(set(D[2012])|set(D[2016])|set(load('y2019')))}
B=D[2021]
ids=sorted(B)
def region(s):return tuple(np.floor(np.array(pr.transform(*R[s][:2]))/150000))
def tree(train,test,cols):
 x=np.vstack([F[s][:,cols] for s in train])
 n,k,_=np.vstack([train[s] for s in train]).T
 model=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(x,k/n,sample_weight=n)
 return model.predict(np.vstack([F[s][:,cols] for s in test])).reshape(len(test),24).clip(1e-5,1-1e-5)
def score(l,groups):
 T=np.array([l[groups==g].sum(0) for g in np.unique(groups)])
 bs=T[np.random.default_rng(123).integers(len(T),size=(3999,len(T)))].sum(1)
 return 100*(1-T.sum(0)/T.sum(0)[0]),np.percentile(100*(1-bs/bs[:,0:1]),[2.5,97.5],axis=0)
def monthly():
 out={}
 for g in range(5):
    train={s:a for s,a in A.items() if fold(s)!=g}
    test=[s for s in ids if fold(s)==g]
    assert not set(map(region,train))&set(map(region,test))
    old={s:v for s,v in D[2012].items() if fold(s)!=g}
    p=tree(train,test,[0,1,2,12]);q=tree(old,test,slice(None))
    mod=fit(train)
    for i,s in enumerate(test):
        out[s]=np.c_[p[i],q[i],infer(mod,F[s])[:,1:]]
 pickle.dump(out,open('monthly.pkl','wb'))
 P=np.stack([out[s] for s in ids])
 n,k,_=np.stack([B[s] for s in ids]).transpose(2,0,1)
 L=-(k[:,:,None]*np.log(P)+(n-k)[:,:,None]*np.log1p(-P)).sum(1)
 G=np.unique([region(s) for s in ids],axis=0,return_inverse=True)[1].ravel()
 with open('multi_year.csv','w') as f:
    w=csv.writer(f);w.writerow('subset stations blocks n fog model loss gain lo hi predicted observed rho'.split())
    for label,h in [('all',np.ones(len(ids),bool)),('high',np.array([R[s][2]>=300 for s in ids]))]:
        gain,ci=score(L[h],G[h])
        for j,name in enumerate(['height','2012_ET','pooled_ET','pooled_MLP']):
            pred=(n[h]*P[h,:,j]).sum(1);nn=n[h].sum(1);kk=k[h].sum(1)
            w.writerow([label,len(nn),len(set(G[h])),nn.sum(),kk.sum(),name,*np.round([L[h,j].sum()/nn.sum(),gain[j],*ci[:,j],pred.sum()/nn.sum(),kk.sum()/nn.sum(),spearmanr(pred/nn,kk/nn).statistic],7)])
if __name__=='__main__':monthly()
