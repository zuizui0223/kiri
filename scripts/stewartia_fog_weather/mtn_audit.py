from mtn_pairs import *
import csv
from sklearn.metrics import average_precision_score as AP
def p(key):return np.concatenate([v[key][:,0] for v in F])
pred={k:p(k) for k in ('single','fixed','moe','previous')}
pred['fixed_no_sat']=np.concatenate([np.load(f'fx{i}.npz')['fixed_no_sat'][:,0] for i in range(5)])
Z=np.array([R[S[int(q)]][2] for q in s])
x=np.load('moe_x.npy',mmap_mode='r').reshape(-1,35)
lift=x[t.astype(int)-1,25]
if __name__=='__main__':
 with open('mtn_audit.csv','w') as file:
    w=csv.writer(file,lineterminator='\n')
    w.writerow('group hours events regions single fixed moe previous fixed_no_sat delta low high omit_largest_delta min_jack max_jack'.split())
    for name,m in [('gate',M),('z500',Z>=500),('z500_up',(Z>=500)&(lift>0)),('z500_down',(Z>=500)&(lift<=0)),('gate_z500',M&(Z>=500))]:
        B,ix=np.unique(b[m],return_inverse=True)
        K=len(B)
        Y=f[m]
        weight=np.random.default_rng(32).multinomial(K,np.ones(K)/K,4000)
        def ap(P):
            thresholds=-np.unique(P[Y==1])[::-1]
            j=np.searchsorted(thresholds,-P)
            A=np.zeros((len(thresholds)+1,K));H=A.copy()
            np.add.at(A,(j,ix),1);np.add.at(H,(j,ix),Y)
            den=weight@A[:-1].T;h=weight@H[:-1].T
            return (h*h.cumsum(1)/np.maximum(1,den.cumsum(1))).sum(1)/np.maximum(1,h.sum(1))
        top=np.bincount(ix,weights=Y).argmax()
        def diff(j):
            ok=m&(b!=B[j])
            return AP(f[ok],pred['fixed'][ok])-AP(f[ok],pred['single'][ok])
        jk=[diff(j) for j in range(K)]
        ps=[AP(Y,v[m]) for v in pred.values()]
        dx=ap(pred['fixed'][m])-ap(pred['single'][m])
        valid=weight@np.bincount(ix,weights=Y,minlength=K)>0
        w.writerow([name,m.sum(),int(Y.sum()),K,*np.round([*ps,ps[1]-ps[0],*np.percentile(dx[valid],[2.5,97.5]),jk[top],min(jk),max(jk)],7)])
