import csv,numpy as np
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import average_precision_score
A=np.load('hours.npy')
F=[np.load(f'spatial_pred{i}.npz') for i in range(5)]
idx=np.concatenate([v['idx'] for v in F])
assert np.array_equal(np.sort(idx),np.flatnonzero(~np.isin(A[:,1],[2012,2015,2016,2017,2018,2019])))
pred={k:np.concatenate([v[k] for v in F]) for k in F[0].files if k!='idx'}
scores=[];diffs=[];pairs=[];checks=[]
def evaluate(name,ok):
 a=A[idx[ok]]
 s,y,b,t,f=a[:,:5].T
 ids,first,j=np.unique(s,return_index=True,return_inverse=True)
 z=a[first,10]
 blocks,g=np.unique(b[first],return_inverse=True)
 K=len(blocks)
 W=np.random.default_rng(217).multinomial(K,np.ones(K)/K,4000)
 def mean(x):return np.bincount(j,weights=x)/np.bincount(j)
 def center(v):return v-(np.bincount(g,weights=v)/np.bincount(g))[g]
 def boot(v,group):
    den=W@np.bincount(group,minlength=K)
    return (W@np.bincount(group,weights=v,minlength=K))/np.where(den>0,den,np.nan)
 def adj(v):
    X=np.c_[np.ones(len(v)),rankdata(z)]
    return rankdata(v)-X@np.linalg.lstsq(X,rankdata(v),rcond=None)[0]
 m=np.bincount(g)[g]>1
 o=mean(f);metrics={}
 values={key:mean(v[ok]) for key,v in pred.items()}
 for key,v in values.items():
    e=100*(v-o);w=center(e)[m]**2
    stats=[abs(e).mean(),np.sqrt(w.mean())]
    scores.append([name,key,len(s),int(f.sum()),len(ids),m.sum(),*stats,spearmanr(v,o).statistic,spearmanr(center(v)[m],center(o)[m]).statistic,np.corrcoef(adj(o),adj(v))[0,1],average_precision_score(f,pred[key][ok]),((pred[key][ok]-f)**2).mean(),o.mean()*100,v.mean()*100])
    metrics[key]=np.array(stats),np.array([boot(abs(e),g),np.sqrt(boot(w,g[m]))])
 for new,ref in [('joint','wind'),('joint','trees'),('joint','hour'),('residual','wind'),('rank','wind'),('joint','joint_no_wind'),('wind','hour')]:
    for i,metric in enumerate(['MAE','within_RMSE']):
        q=np.nanpercentile(metrics[new][1][i]-metrics[ref][1][i],[2.5,97.5])
        diffs.append([name,new,ref,metric,metrics[new][0][i]-metrics[ref][0][i],*q])
 # Recalculate pair differences on common valid rain-free hours.
 L,R=np.where(np.triu((g[:,None]==g)&(abs(z[:,None]-z)<=100),1))
 tt=y*10000+t
 indexes=[np.flatnonzero(j==k) for k in range(len(ids))]
 shared=[]
 for l,r in zip(L,R):
    x,h=indexes[l],indexes[r]
    _,u,v=np.intersect1d(tt[x],tt[h],return_indices=True)
    shared.append((x[u],h[v]))
 for subset in ['available','synchronous','high']:
    for key,v in values.items():
        observed=[];predicted=[];regions=[];counts=[]
        p=pred[key][ok]
        for l,r,(x,h) in zip(L,R,shared):
            if subset=='high' and min(z[l],z[r])<500:continue
            if subset=='synchronous':
                if len(x)<100:continue
                a1=f[x].mean()-f[h].mean();a2=p[x].mean()-p[h].mean()
            else:a1=o[l]-o[r];a2=v[l]-v[r]
            counts.append(len(x))
            if a1==0:continue
            observed.append(a1);predicted.append(a2);regions.append(g[l])
        hit=(1+np.sign(np.array(observed)*predicted))/2
        pairs.append([name,subset,key,len(counts),len(hit),len(set(regions)),hit.sum(),hit.mean() if len(hit) else np.nan])
 return ids,o,values
year=A[idx,1]
for name,mask in [('primary',year>=2023),('previous',(year>=2020)&(year<=2022)),('earlier',year<2015),('2023',year==2023),('2024',year==2024)]:
 evaluate(name,mask)
for k,head,rows in [('scores','period model hours fog_hours sites within_sites MAE_pp within_RMSE_pp rho within_rho adjusted_rho AP Brier observed_mean_pct predicted_mean_pct',scores),('diff','period model ref metric delta_pp lo hi',diffs),('pairs','period subset model eligible unequal blocks correct fraction',pairs)]:
 with open('spatial_'+k+'.csv','w') as file:
    w=csv.writer(file,lineterminator='\n');w.writerow(head.split())
    for row in rows:w.writerow([round(v,8) if isinstance(v,float) else v for v in row])
