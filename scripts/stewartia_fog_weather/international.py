from buffer_net import km
from annual_net import fitnet,load,np,A,R,S,ExtraTreesRegressor,tree,predict,pickle,csv
from foreign_obs import candidates
from scipy.special import logit,expit
from scipy.stats import spearmanr
X=load('mountain_inputs')
target=[s for s in S if R[s][2]>=300]
def rates(tr,te,cols=slice(None),net=True):
    x=np.vstack([X[s][:,cols] for s in tr])
    v=np.vstack([X[s][:,cols] for s in te])
    n,k=np.vstack([a[:,:2] for a in tr.values()]).T
    et=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(x,k/n,sample_weight=n)
    pred=et.predict(v).reshape(len(te),24).clip(1e-6,1-1e-6)
    if not net:return pred
    m=x.mean(0);sd=x.std(0).clip(.001)
    x=((x-m)/sd).clip(-4,4);v=((v-m)/sd).clip(-4,4)
    neural=np.mean([predict(fitnet(x,n,k,i,True),v) for i in range(6)],0).reshape(len(te),24)
    return pred,neural.clip(1e-6,1-1e-6)
def fit_transfer(src):
    assert not set(src)&set(S)
    assert all(candidates[s]['CTRY']!='JA' for s in src)
    print('source',len(src),'target',len(target),flush=True)
    h=rates(src,S,[0,1,2,3],False)
    et,net=rates(src,S)
    out={}
    for s in target:
        i=S.index(s)
        tr={j:A[j] for j in S if km(s,j)>150}
        assert s not in tr
        # Shift annual odds by median out-of-country residual in distant Japanese training sites.
        dif=[]
        for j,a in tr.items():
            n,k,_=a.sum(0)
            dif.append(logit((k+.5)/(n+1))-logit(np.average(net[S.index(j)],weights=a[:,0])))
        adjusted=expit(logit(net[i])+np.median(dif))
        ref=tree(tr,[s],slice(None))[0]
        local_e,local_n=rates(tr,[s])
        pool_e,pool_n=rates({**src,**tr},[s])
        out[s]=np.c_[ref,h[i],et[i],net[i],adjusted,local_e[0],local_n[0],pool_e[0],pool_n[0]]
        print(R[s][-1],len(tr),flush=True)
    return out
models=['prior_ET','foreign_height','foreign_ET','foreign_MLP','adjusted_MLP','local_ET','local_MLP','pooled_ET','pooled_MLP']
def score(out):
    with open('international_scores.csv','w') as f,open('international_sites.csv','w') as g:
        w=csv.writer(f);q=csv.writer(g)
        w.writerow('year model mae_pp rho bias_pp wins_vs_prior'.split())
        q.writerow(['year','site','n','fog','observed',*models])
        for y in [2018,2020,2021,2022]:
            B=load('y'+str(y));vals=[]
            for s,p in out.items():
                n,k,_=B[s].sum(0)
                v=np.r_[k/n,np.average(p,axis=0,weights=B[s][:,0])]
                vals.append(v)
                q.writerow([y,R[s][-1],n,k,*np.round(v,9)])
            a=np.array(vals)
            for j,name in enumerate(models,1):
                d=100*(a[:,j]-a[:,0])
                w.writerow([y,name,*np.round([abs(d).mean(),spearmanr(a[:,0],a[:,j]).statistic,d.mean(),sum(abs(d)<100*abs(a[:,1]-a[:,0]))],6)])
if __name__=='__main__':
    src=load('foreign')
    out=fit_transfer(src)
    pickle.dump(out,open('international.pkl','wb'))
    score(out)
