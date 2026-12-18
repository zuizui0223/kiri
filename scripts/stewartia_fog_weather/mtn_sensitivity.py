import mtn_score as ms
from mtn_score import *
original=ix.copy()
delta=d[:,0]-d[:,1]
with open('mtn_sensitivity.csv','w') as file:
 w=csv.writer(file,lineterminator='\n');w.writerow('sample model n accuracy logloss'.split())
 for label,mask in [('all',original>=0),('omit_largest',original!=np.bincount(original).argmax()),('exact_hour',(t[P[:,0]]-t[P[:,1]])%24==0),('above500',Z[P[:,0]]>=500)]:
    _,ix=np.unique(original[mask],return_inverse=True)
    K=len(set(ix))
    ms.K=K;ms.ix=ix
    for name,V in [('MoE',base),('low',delta[:,2:3]),('lcl',delta[:,1:2]),('low_lcl',delta[:,1:3]),('ERA5',delta[:,:5]),('MoE_ERA5',z['MoE_ERA5']),('all',z['MoE_ERA5_AHI'])]:
        q=predict(V[mask])
        w.writerow([label,name,len(q),round(hit(q).mean(),5),round(loss(q).mean(),5)])
