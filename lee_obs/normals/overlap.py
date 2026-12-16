"""Spatial reconstruction of MCI without using Hymenophyllaceae labels."""
from fit import climate,CLIM,MCI,ROOT
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

q=pd.read_csv('sample_private.csv.gz').query("region=='Kyushu'")
climate(q)
q=q.dropna(subset=MCI+CLIM)
b=q.groupby('unit')[['x','y','z','slope','relief']+CLIM+MCI].mean()
rows=[]
for alt in (0,500):
    v=b[b.z>=alt]
    g=(v.index.to_numpy()//10000//50)*1000+(v.index.to_numpy()%10000//50)
    z=np.c_[v.z,v.z**2]
    topo=np.c_[z,v.slope,v.relief,v.x,v.y]
    for name,x in [('height',z),('terrain_position',topo),('climate_terrain',np.c_[topo,v[CLIM]])]:
        y=v[MCI].to_numpy()
        pred=np.full_like(y,np.nan)
        for group in np.unique(g):
            test=g==group
            a=StandardScaler().fit(x[~test]).transform(x)
            pred[test]=Ridge(alpha=1.).fit(a[~test],y[~test]).predict(a[test])
        for k,obs,est in zip(MCI,y.T,pred.T):
            rows.append([alt,len(v),name,k,r2_score(obs,est),np.mean(abs(obs-est)),obs.std()])
pd.DataFrame(rows,columns='alt n inputs target r2 mae sd'.split()).to_csv(ROOT/'overlap.csv',index=False,float_format='%.8f')
