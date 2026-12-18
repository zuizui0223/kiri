from layer_jp_score import *
from pyproj import Geod
geod=Geod(ellps='WGS84')
with open('layer_jp_pairs.csv','w') as f:
 w=csv.writer(f);w.writerow('km gap_m model pairs stations correct concordance contrast_mae_pp'.split())
 for km in [100,200]:
    pairs=[(i,j) for i,s in enumerate(S) for j,t in enumerate(S[:i]) if abs(R[s][2]-R[t][2])<=100 and geod.inv(*R[s][:2],*R[t][:2])[2]<=km*1000 and o[i]!=o[j]]
    a,b=np.array(pairs).T
    d=o[a]-o[b]
    for l,name in enumerate(names):
        diff=q[a,l]-q[b,l]
        w.writerow([km,100,name,len(a),len(set(a)|set(b)),sum(diff*d>0),round(np.mean(diff*d>0),5),round(100*abs(diff-d).mean(),5)])
