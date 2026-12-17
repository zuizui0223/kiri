from international import *
import itertools
src=load('foreign')
out=load('international')
years=[2018,2020,2021,2022]
days=np.tile([31,28,31,30,31,30,31,31,30,31,30,31],2)
def avg(v):return np.average(v,weights=days,axis=0)
def calibrate():
    preds=rates(src,S,net=False)
    adj={}
    for s in target:
        tr=[j for j in S if km(s,j)>150]
        est=np.stack([preds[S.index(j)] for j in tr])
        n,k,_=np.stack([A[j] for j in tr]).transpose(2,0,1)
        lo,hi=-30.,30.
        for _ in range(60):
            mid=(lo+hi)/2
            if np.sum(n*expit(logit(est)+mid))<k.sum():lo=mid
            else:hi=mid
        assert np.allclose(preds[S.index(s)],out[s][:,2])
        adj[s]=expit(logit(preds[S.index(s)])+mid)
    return adj
def compare(adj):
    with open('transfer_years.csv','w') as f,open('transfer_values.csv','w') as ff:
        w=csv.writer(f);q=csv.writer(ff)
        w.writerow('year model sites rho mean_pred mean_obs mae_pp'.split())
        labels=['prior_ET','foreign_ET','foreign_MLP','adjusted_MLP','adjusted_ET']
        q.writerow(['year','name','observed',*labels])
        for y in years+[2017]:
            B=load('y'+str(y))
            a=[]
            for s in target:
                if s not in B:continue
                n,k,_=B[s].sum(0)
                v=np.r_[k/n,avg(np.c_[out[s][:,[0,2,3,4]],adj[s]])]
                a.append(v)
                q.writerow([y,R[s][-1],*v])
            a=np.array(a)
            for i,m in enumerate(labels,1):
                w.writerow([y,m,len(a),spearmanr(a[:,0],a[:,i]).statistic,a[:,i].mean(),a[:,0].mean(),100*abs(a[:,0]-a[:,i]).mean()])
def robustness():
    B=[load('y'+str(y)) for y in years]
    obs=np.array([np.mean([b[s][:,1].sum()/b[s][:,0].sum() for b in B]) for s in target])
    with open('transfer_robustness.csv','w') as f:
        w=csv.writer(f);w.writerow('test train rho mae_pp pairs correct'.split())
        variants={'full':(src,slice(None)),'height':(src,[0,1,2,3]),'relief':(src,slice(8)),'meteo':(src,[0,1,2,3,8,9,10,11,12,15])}
        for c in sorted(set(candidates[s]['CTRY'] for s in src)):
            variants['omit_'+c]=({s:v for s,v in src.items() if candidates[s]['CTRY']!=c},slice(None))
        for name,(tr,cols) in variants.items():
            p=np.array([avg(v) for v in rates(tr,target,cols,False)])
            a=[(obs[i]-obs[j])*(p[i]-p[j])>0 for i,j in itertools.combinations(range(len(target)),2) if abs(R[target[i]][2]-R[target[j]][2])<=150]
            w.writerow([name,len(tr),spearmanr(obs,p).statistic,100*abs(obs-p).mean(),len(a),sum(a)])
if __name__=='__main__':
    robustness()
    compare(calibrate())
