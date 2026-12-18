import numpy as np,csv
from sklearn.metrics import average_precision_score as ap
a=np.load('seq_land/seq_y.npy')
with open('cold_audit.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('test unit n positive min_delta median_delta max_delta'.split())
 for test,ids in [('future',[-1]),('new_region',range(5))]:
    files=[np.load(f'cold{i}.npz') for i in ids]
    idx=np.concatenate([v['idx'] for v in files])
    m=a[idx,6]>=48
    s,y,b,t,f,*_=a[idx[m]].T
    def prob(key):return np.concatenate([v[key][:,0] for v in files])[m]
    p=prob('routed');q=prob('full')
    order=np.argsort(-p)
    print(test,[(j,int((f[order[:j]]).sum())) for j in [1,5,10,50,100,500]],len(set(b[f>0])))
    for name,g in [('block',b),('year',y),('positive',np.where(f>0,np.arange(len(f)),-1))]:
        ds=[]
        for i in np.unique(g[g>=0]):
            z=g!=i
            ds.append(ap(f[z],p[z])-ap(f[z],q[z]))
        w.writerow([test,name,len(ds),sum(np.array(ds)>0),*np.round(np.percentile(ds,[0,50,100]),7)])
