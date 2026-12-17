from terrain_project import *
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
from pyproj import Transformer
tr=Transformer.from_crs(4326,6933,always_xy=True)
P=pickle.load(open('eu_projection.pkl','rb'))
env=pickle.load(open('MCI.pkl','rb'))
ref=np.sort([P[k][0] for k in env])
def percent(k):return np.searchsorted(ref,P[k][0])*100/len(ref)
rows=[(a,k) for a,k in gbif() if k in P]
taxa=['pseudocamellia','monadelpha','serrata']
with open('pair_influence.csv','w') as audit:
 auditw=csv.writer(audit);auditw.writerow('frame focal comparator pairs blocks largest_block_share min_drop_one max_drop_one positive_blocks terrain_delta full_minus_terrain_delta'.split())
 import io
 f=g=io.StringIO()
 ref2=np.sort([P[k][1] for k in env])
 w=csv.writer(f);v=csv.writer(g)
 w.writerow('frame focal comparator matched blocks mean_distance_km mean_abs_elev_gap_m delta_percentile lo hi'.split())
 v.writerow('frame taxon rows meshes median_percentile'.split())
 for frame in ['all','specimen','known_10km','known_1km']:
    D=defaultdict(set);count=defaultdict(int)
    for a,k in rows:
        unc=float(a['coordinateUncertaintyInMeters'] or 'nan')
        if frame=='specimen' and a['basisOfRecord']!='PRESERVED_SPECIMEN':continue
        if frame.startswith('known') and not 0<unc<=(1000 if frame=='known_1km' else 10000):continue
        t=a['species'].split()[1]
        D[t].add(k);count[t]+=1
    for t in taxa:
        v.writerow([frame,t,count[t],len(D[t]),np.median([percent(k) for k in D[t]]) if D[t] else ''])
    for t,b in [(taxa[1],taxa[0]),(taxa[2],taxa[0]),(taxa[2],taxa[1])]:
        a=sorted(D[t]-D[b]);c=sorted(D[b]-D[t])
        if not a or not c:continue
        def design(keys):
            return np.array([[*center(k),P[k][2],percent(k)] for k in keys])
        A=design(a);C=design(c)
        def xyz(X):
            x,y=np.deg2rad(X[:,:2]).T
            return 6371*np.c_[np.cos(x)*np.cos(y),np.sin(x)*np.cos(y),np.sin(y)]
        dist=cdist(xyz(A),xyz(C))
        gap=abs(A[:,2,None]-C[:,2])
        cost=np.where((dist<=100)&(gap<=100),dist/100+gap/100,1e6)
        i,j=linear_sum_assignment(cost);h=cost[i,j]<1e6;i=i[h];j=j[h]
        if not len(i):continue
        d=A[i,3]-C[j,3]
        mid=(A[i,:2]+C[j,:2])/2
        grp=np.unique(np.floor(np.array(tr.transform(*mid.T)).T/100000),axis=0,return_inverse=True)[1].ravel()
        z=np.array([[sum(grp==k),d[grp==k].sum()] for k in np.unique(grp)])
        bs=z[np.random.default_rng(311).integers(len(z),size=(4999,len(z)))].sum(1)
        ci=np.percentile(bs[:,1]/bs[:,0],[2.5,97.5]) if len(z)>=5 else ['','']
        if len(z)>1:
            drop=(d.sum()-z[:,1])/(len(d)-z[:,0])
            td=100*np.mean([int(ref2.searchsorted(P[a[l]][1]))-int(ref2.searchsorted(P[c[h]][1])) for l,h in zip(i,j)])/len(ref2)
            auditw.writerow([frame,t,b,len(i),len(z),z[:,0].max()/len(d),drop.min(),drop.max(),sum(z[:,1]>0),td,d.mean()-td])
        w.writerow([frame,t,b,len(i),len(z),dist[i,j].mean(),gap[i,j].mean(),d.mean(),*ci])
