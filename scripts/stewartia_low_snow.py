import numpy as np,pickle
from collections import defaultdict,Counter
from sklearn.linear_model import LogisticRegression
from pyproj import Transformer
proj=Transformer.from_crs(4326,6933,always_xy=True)
env,obs=pickle.load(open('private_jp.pkl','rb'))
names=[5528315,5528333,5528305]
def aggregate(width):
    t=defaultdict(list)
    for k,v in env.items():t[k[:width]].append(v)
    E={}
    for k,l in t.items():
        if width==6 and len(l)<10:continue
        a=np.array(l)
        b=np.nansum(a,axis=0)/np.maximum(1,np.isfinite(a).sum(0))
        if np.isfinite(a[:,5]).mean()<.8:b[5]=np.nan
        if np.isfinite(a[:,6]).mean()<.8:b[6]=np.nan
        E[k]=b
    return E
import csv
E=aggregate(6)
def design(pair,src):
    def use(r):
        if src=='known':return bool(r.get('coordinateUncertaintyInMeters'))
        if src=='specimens':return r['basisOfRecord']=='PRESERVED_SPECIMEN'
        if src=='period':return 1991<=(r.get('year') or 0)<=2020
        if src=='noVeg23':return not r['datasetKey'].startswith('d1d4931c')
        return True
    rows=sorted({(k[:6],pair.index(names.index(r['speciesKey']))) for k,o in obs.items()
          for r in o if names.index(r['speciesKey']) in pair and use(r) and k[:6] in E and np.isfinite(E[k[:6]][6])})
    return np.array([E[k] for k,i in rows]),np.array([i for k,i in rows])
def evaluate(V,Y,limit,split,geo,band,interaction):
    take=(V[:,6]<=limit) if limit else np.ones(len(Y),bool)
    v,y=V[take],Y[take]
    if min(sum(y==0),sum(y==1))<8:return
    xy=np.array(proj.transform(v[:,0],v[:,1])).T
    g=np.unique(np.floor(xy/split) if split else np.floor(v[:,0:1]/2),axis=0,return_inverse=True)[1].ravel()
    B=np.unique(g)
    if any(len(set(y[g!=b]))<2 for b in B):return
    X=np.c_[v[:,2:5],np.log1p(v[:,6]),v[:,band]]
    if geo:X=np.c_[v[:,:2],X]
    L=np.zeros((len(v),3 if interaction else 2))
    co=[]
    for b in B:
        h=g==b
        sd=X[~h].std(0).clip(1e-9)
        Z=(X-X[~h].mean(0))/sd
        D=[Z[:,:-1],Z]
        if interaction:D.append(np.c_[Z,Z[:,-1]*Z[:,-2]])
        for j,A in enumerate(D):
            model=LogisticRegression(C=1,max_iter=500).fit(A[~h],y[~h])
            L[h,j]=np.logaddexp(0,(1-2*y[h])*model.decision_function(A[h]))
            if j==len(D)-1:co.append(model.coef_[0,-1])
    rng=np.random.default_rng(7712)
    for scope,mask in [('all',np.ones(len(y),bool))]+([('low',v[:,6]<=50),('high',v[:,6]>50)] if interaction else []):
        S=np.array([L[(g==b)&mask].sum(0) for b in np.unique(g[mask])])
        R=S[rng.integers(len(S),size=(2999,len(S)))].sum(1)
        for j in range(1,len(D)):
            for base in range(j):
                gain=100*(1-S[:,j].sum()/S[:,base].sum())
                lo,hi=np.percentile(100*(1-R[:,j]/R[:,base]),[2.5,97.5])
                yield [scope,sum(mask&(y==0)),sum(mask&(y==1)),len(S),base,j,*[round(t,5) for t in [gain,lo,hi,np.median(co) if j==len(D)-1 else np.nan]]]
with open('snow_results.csv','w') as f:
    w=csv.writer(f)
    w.writerow('pair source max_swe block_m geo mci scope n0 n1 blocks base added gain lower upper last_coef'.split())
    for pair in ['01','02','12']:
        for src in (['all','known','specimens','period','noVeg23'] if pair=='01' else ['all']):
            V,Y=design([int(i) for i in pair],src)
            print(pair,src,len(Y),sum(Y),flush=True)
            for lim in ([50,25,75,0] if src=='all' and pair=='01' else [50,0]):
                for split in ([50000,100000,0] if pair=='01' and src=='all' else [50000]):
                    for geo in ([False,True] if src=='all' and pair=='01' else [False]):
                        for band in ([8,7,9] if src=='all' and pair=='01' and lim in [50,0] else [8]):
                            for record in evaluate(V,Y,lim,split,geo,band,lim==0):
                                w.writerow([pair,src,lim,split,int(geo),{7:'annual',8:'summer',9:'night'}[band],*record])
with open('snow_contrasts.csv','w') as f:
    w=csv.writer(f)
    w.writerow('source max_swe n0 n1 summer0 summer1 raw adjusted geo_adjusted shared_blocks positive_blocks paired_mean'.split())
    for src in ['all','known','specimens','period','noVeg23']:
        V,Y=design([0,1],src)
        for threshold in [25,50,75]:
            v=V[V[:,6]<=threshold];y=Y[V[:,6]<=threshold]
            if min(sum(y==0),sum(y==1))<8:continue
            M=v[:,8]
            A=np.c_[np.ones(len(y)),y,v[:,2:5],np.log1p(v[:,6])]
            d=[np.linalg.lstsq(B,M,rcond=None)[0][1] for B in (A,np.c_[A,v[:,:2]])]
            a,b=[np.mean(M[y==i]) for i in [0,1]]
            xy=np.array(proj.transform(v[:,0],v[:,1])).T
            g=np.unique(np.floor(xy/50000),axis=0,return_inverse=True)[1].ravel()
            local=np.array([M[(y==1)&(g==k)].mean()-M[(y==0)&(g==k)].mean() for k in np.unique(g) if len(set(y[g==k]))==2])
            w.writerow([src,threshold,sum(y==0),sum(y==1),*np.round([a,b,b-a,*d],4),len(local),sum(local>0),round(local.mean(),4) if len(local) else np.nan])
# Descriptive linear decomposition of the crude mean difference.
with open('snow_components.csv','w') as f:
    w=csv.writer(f)
    w.writerow('source max_swe raw species elevation temperature precipitation log_swe'.split())
    for src in ['all','known','specimens','period','noVeg23']:
        V,Y=design([0,1],src)
        for threshold in [25,50,75]:
            v=V[V[:,6]<=threshold];y=Y[V[:,6]<=threshold]
            if min(sum(y==0),sum(y==1))<8:continue
            A=np.c_[np.ones(len(y)),y,v[:,2:5],np.log1p(v[:,6])]
            delta=v[y==1,8].mean()-v[y==0,8].mean()
            terms=np.linalg.lstsq(A,v[:,8],rcond=None)[0]*(A[y==1].mean(0)-A[y==0].mean(0))
            assert abs(delta-terms.sum())<1e-7
            w.writerow([src,threshold,round(delta,5),*np.round(terms[1:],5)])
with open('rain.csv','w') as f:
    w=csv.writer(f)
    w.writerow('source max_swe block_m geo rain0 rain1 gain lower upper'.split())
    for src in ['all','known','specimens','period','noVeg23']:
        V,Y=design([0,1],src)
        for threshold in [25,50,75,0]:
            for q in [50000,100000,0]:
                for geo in [False,True]:
                    # Replace rain in the reference by summer MCI and add rain last.
                    R=V.copy()
                    R[:,[4,8]]=R[:,[8,4]]
                    if not threshold:limit=1e8
                    else:limit=threshold
                    for rec in evaluate(R,Y,limit,q,geo,8,False):
                        w.writerow([src,threshold,q,int(geo),*[round(V[(Y==i)&(V[:,6]<=limit),4].mean(),2) for i in (0,1)],*rec[6:9]])
