import numpy as np,csv
from pathlib import Path
from sklearn.metrics import average_precision_score
a=np.load('seq_land/seq_y.npy')
x=np.load('moe_x.npy',mmap_mode='r').reshape(-1,35)
np.testing.assert_array_equal(x[:,:20],np.load('seq_x.npy',mmap_mode='r'))
assert np.all(x[:,34]>=0)
print('no retrieved cloud tops across all sites', [f.stem for f in Path('moe_sat').glob('*.npy') if np.load(f)[:,2].sum()==0])
with open('moe_audit.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('test subset comparison model ref hours events AP_model AP_ref delta'.split())
 for mode,ids in [('future',[-1]),('new_region',range(5))]:
    files=[np.load(f'moe{i}.npz') for i in ids]
    idx=np.concatenate([v['idx'] for v in files])
    s,y,b,t,f,d,prior,vis,vpd=a[idx].T
    probs={}
    for key in files[0].files:
        if key in ('idx','gate'):continue
        p=np.vstack([v[key] for v in files])
        assert np.isfinite(p).all() and (np.diff(p[:,1:],axis=1)<=0).all()
        probs[key]=p[:,0]
    for subset,m in [('all',y>0),('dry48',prior>=48)]:
        for model,ref in [('moe','single'),('moe','no_sat'),('moe','previous')]:
            top=np.flatnonzero(m)[probs[model][m].argmax()]
            for label,z in [('overall',m),('omit_highest',m&(np.arange(len(f))!=top)),('omit_top_region',m&(b!=b[top])),('2020',m&(y==2020)),('2021',m&(y==2021)),('2022',m&(y==2022))]:
                P,Q=[average_precision_score(f[z],probs[k][z]) for k in (model,ref)]
                w.writerow([mode,subset,label,model,ref,z.sum(),int(f[z].sum()),round(P,8),round(Q,8),round(P-Q,8)])
