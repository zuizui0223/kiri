from summer_obs import *
from pyproj import Transformer
f=np.load('summer_obs.npz')
tr=Transformer.from_crs(4326,6933,always_xy=True)
with open('summer_onset.csv','w') as file:
 w=csv.writer(file);w.writerow('previous lag stations blocks events baseline_diff_kpa diff_kpa change lo hi'.split())
 for limit in [0,48]:
    result=defaultdict(list)
    for key in f.files:
        s,yr=key.split('_')
        a=f[key]
        if len(a)<7:continue
        t,mo,hh,p,prior,fg,vpd,vis=a.T
        ok=(p==0)&(prior>=limit)&np.isfinite(vpd)
        idx=np.arange(3,len(t)-3)
        h=(t[idx+3]-t[idx-3]==6)
        for lag in range(-3,4):
            h&=ok[idx+lag]
            if lag<0:h&=vis[idx+lag]>=1000
        idx=idx[h]
        for k in idx[fg[idx]==1]:
            controls=idx[(vis[idx]>=1000)&(mo[idx]==mo[k])&(hh[idx]==hh[k])]
            # Controls are selected without using their later fog status.
            if len(controls)<3:continue
            lag=np.arange(-3,4)
            d=vpd[controls[:,None]+lag].mean(0)-vpd[k+lag]
            result[s].append(d)
    v=np.array([np.mean(r,axis=0) for r in result.values()])
    g=np.unique(np.floor(np.array([tr.transform(*R[s][:2]) for s in result])/150000),axis=0,return_inverse=True)[1].ravel()
    for j in [3,4,6]:
        d=v[:,j]-v[:,0]
        z=np.array([[sum(g==i),d[g==i].sum()] for i in np.unique(g)])
        r=z[np.random.default_rng(157).integers(len(z),size=(4999,len(z)))].sum(1)
        w.writerow([limit,j-3,len(result),len(z),sum(map(len,result.values())),*np.round([v[:,0].mean(),v[:,j].mean(),d.mean(),*np.percentile(r[:,1]/r[:,0],[2.5,97.5])],5)])
