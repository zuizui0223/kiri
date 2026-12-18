import csv,numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
a=np.load('seq_land/seq_y.npy')
def score(mode,ids,limit):
 files=[np.load(f'cold{i}.npz') for i in ids]
 idx=np.concatenate([v['idx'] for v in files])
 assert np.array_equal(np.sort(idx),np.flatnonzero(a[:,1]>=2020))
 h=(a[idx,3]+9)%24
 night=(h>=19)|(h<=5)
 w=np.load('seq_x.npy',mmap_mode='r')[a[idx,3].astype(int)-1,2]
 ok={'all':np.ones(len(h),bool),'dry48':a[idx,6]>=48,'calm_night':night&(w<2),'other':~(night&(w<2))}[limit]
 s,y,b,t,f,d,prior,vis,vpd=a[idx[ok]].T
 groups,g=np.unique(b,return_inverse=True)
 K=len(groups)
 W=np.random.default_rng(789).multinomial(K,np.ones(K)/K,size=2000)
 def mean(q,m):
    den=np.bincount(g[m],minlength=K)
    num=np.bincount(g[m],weights=q,minlength=K)
    return (W@num)/(W@den)
 def boot_ap(p):
    # At each distinct positive threshold, count cases and all records by block.
    th=np.unique(p[f==1])[::-1]
    ix=np.searchsorted(-th,-p,side='left')
    z=np.zeros((len(th)+1,K))
    np.add.at(z,(ix,g),1)
    hit=np.zeros_like(z)
    np.add.at(hit,(ix,g),f)
    n=W@z[:-1].T
    h=W@hit[:-1].T
    return (h*np.cumsum(h,1)/np.maximum(1,np.cumsum(n,1))).sum(1)/h.sum(1)
 m=d>0
 log={}
 for model in files[0].files:
    if model=='idx':continue
    P=np.vstack([v[model] for v in files])[ok].astype(float)
    p=P[:,0];duration=1+P[m,1:].sum(1)
    err=duration-d[m];sq=(f-p)**2;three=(P[m,2]-(d[m]>=3))**2
    ap=average_precision_score(f,p)
    metrics=[ap,sq.mean(),abs(err).mean(),np.sqrt((err**2).mean()),three.mean()]
    row=[mode,limit,model,len(f),int(f.sum()),int(m.sum()),int((d>=3).sum()),roc_auc_score(f,p),p.mean(),*metrics]
    results.append(row)
    log[model]=(np.array(metrics),np.array([boot_ap(p),mean(sq,f>=0),mean(abs(err),m),np.sqrt(mean(err**2,m)),mean(three,m)]))
 for ref in ['full','local','still','no_pool','base']:
    comp='routed'
    for k,label in enumerate(['AP','Brier','MAE','RMSE','Brier3']):
        delta=log[comp][0][k]-log[ref][0][k]
        q=np.percentile(log[comp][1][k]-log[ref][1][k],[2.5,97.5])
        contrasts.append([mode,limit,comp,ref,label,delta,*q])
results=[];contrasts=[]
for limit in ['all','dry48','calm_night','other']:
 score('future',[-1],limit)
 score('new_region',range(5),limit)
for name,head,rows in [('scores','test subset model hours onset duration sustained auc mean_p ap brier mae rmse brier3',results),('diff','test subset model ref metric delta lower upper',contrasts)]:
 with open('cold_'+name+'.csv','w') as file:
    w=csv.writer(file,lineterminator='\n');w.writerow(head.split())
    for row in rows:w.writerow([round(x,9) if isinstance(x,float) else x for x in row])
