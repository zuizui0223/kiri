from seq_build import *
from sklearn.metrics import average_precision_score
import csv
a=np.load('seq_y.npy')
X=np.load('seq_x.npy',mmap_mode='r')
assert len(a)==735216
# Verify source inputs at t and later cannot change the lagged model matrix.
for y in years:
 for k,s in enumerate(S):
    raw=np.load(f'seq{y}_{k//8*8}.npz')[s]
    assert raw.shape==(2328,9)
    n=1000
    before=series(raw,k)[n-12:n]
    raw[n:]=0
    np.testing.assert_array_equal(before,series(raw,k)[n-12:n])
    j=(years.index(y)*len(S)+k)*2328+n
    np.testing.assert_array_equal(before,X[j-12:j])
with open('seq_checks.csv','w') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow('mode subset model hours events n_duration AP MAE Brier3'.split())
 for mode,ids in [('future',[-1]),('new_region',range(5))]:
    pred=[np.load(f'pred{i}.npz') for i in ids]
    idx=np.concatenate([v['idx'] for v in pred])
    s,y,b,t,fg,d,prior,vis,vpd=a[idx].T
    h=(t+9)%24
    night=(h>=19)|(h<=5)
    calm=X[t.astype(int)-1,2]<2
    dominant=np.bincount(s.astype(int),weights=fg).argmax()
    for label,m in [('night',night),('other',~night),('calm_night',night&calm),('omit_top',s!=dominant),('2020',y==2020),('2021',y==2021),('2022',y==2022)]:
        z=m&(d>0)
        for name in ['base','full','no_cooling','no_pool','no_soil','no_rain','obs_base','obs_full']:
            p=np.vstack([v[name] for v in pred])
            assert np.isfinite(p).all() and (np.diff(p[:,1:],axis=1)<=0).all()
            w.writerow([mode,label,name,m.sum(),int(fg[m].sum()),z.sum(),round(average_precision_score(fg[m],p[m,0]),7),round(abs(1+p[z,1:].sum(1)-d[z]).mean(),6),round(((p[z,2]-(d[z]>=3))**2).mean(),7)])
