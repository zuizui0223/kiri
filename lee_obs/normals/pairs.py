"""Exploratory disjoint pairs, matched blind to the target and MCI."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import binomtest
from fit import climate,CLIM,MCI,ROOT

q=pd.read_csv('sample_private.csv.gz').query("region=='Kyushu'")
climate(q)
q=q.dropna(subset=MCI+CLIM)
b=q.groupby('unit')[['x','y','z']+CLIM+MCI].mean()
b['effort']=np.log(q.groupby('unit').size())
d=pd.read_csv('kyushu/points.csv.gz').query("region=='Kyushu' and quality!='coarse' and target==1")
rows=[]
for altitude in (0,500):
    v=b[b.z>=altitude]
    space=pdist(np.c_[v.x*94,v.y*111])/50
    diffs=[pdist(v[[k]])/scale for k,scale in [('z',100),('temp',1),('rain',300),
                                                ('vmean',.1),('effort',np.log(2))]]
    distance=np.vstack([space]+diffs)
    i,j=np.triu_indices(len(v),1)
    valid=np.flatnonzero(distance.max(0)<=1)
    seen=set()
    pairs=[]
    for h in valid[np.argsort((distance[:,valid]**2).sum(0),kind='stable')]:
        if i[h] in seen or j[h] in seen:continue
        seen.update([i[h],j[h]])
        pairs.append((i[h],j[h]))
    a,c=np.array(pairs).T
    target=v.index.isin(d.unit).astype(int)
    for name in ['annual','contrast']:
        x=v[name].to_numpy()
        diff=x[a]-x[c]
        sign=diff*(target[a]-target[c])
        pos,neg=int((sign>0).sum()),int((sign<0).sum())
        rows.append([altitude,name,len(a),np.median(abs(diff)),pos,neg,binomtest(pos,pos+neg).pvalue])
pd.DataFrame(rows,columns='alt metric pairs median_absolute_gap positive negative descriptive_p'.split()).to_csv(ROOT/'pairs.csv',index=False)
