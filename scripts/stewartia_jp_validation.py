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
def run(label,E,width,flt,snow=6,geo=False):
    rows={(k[:width],names.index(r['speciesKey'])) for k,o in obs.items() for r in o if flt(r) and k[:width] in E and np.isfinite(E[k[:width]][snow])}
    a=sorted(rows)
    V=np.array([E[k] for k,i in a])
    Y=np.array([i for k,i in a])
    print(label,'n',[(int(sum(Y==i)),np.round(V[Y==i,7:].mean(0),2).tolist() if sum(Y==i) else []) for i in range(3)])
    if min(sum(Y==0),sum(Y==1))<8:return
    v=V[Y<2];y=Y[Y<2]
    X=np.c_[v[:,2:5],np.log1p(v[:,snow])]
    if geo:X=np.c_[X,v[:,:2]]
    xy=np.array(proj.transform(v[:,0],v[:,1])).T
    for split in ['50km','longitude']:
        blocks=np.unique(np.floor(xy/50000) if split=='50km' else np.floor(v[:,0:1]/2),axis=0,return_inverse=True)[1].ravel()
        B=np.unique(blocks)
        loss=np.zeros((len(y),4))
        if any(len(set(y[blocks!=g]))<2 for g in B):continue
        for j in range(4):
            M=np.c_[X,v[:,6+j]] if j else X
            for g in B:
                h=blocks==g
                z=(M-M[~h].mean(0))/M[~h].std(0).clip(1e-9)
                model=LogisticRegression(C=1,max_iter=500).fit(z[~h],y[~h])
                loss[h,j]=np.logaddexp(0,(1-2*y[h])*model.decision_function(z[h]))
        sums=np.array([loss[blocks==g].sum(0) for g in B])
        bs=sums[np.random.default_rng(45).integers(len(B),size=(2999,len(B)))].sum(1)
        R=(1-bs[:,1:]/bs[:,0:1])*100
        print(label,split,len(B),'base',round(loss[:,0].mean(),4),'gain',np.round((1-loss[:,1:].sum(0)/loss[:,0].sum())*100,3),'range',np.round(np.percentile(R,[2.5,97.5],axis=0).T.ravel(),3))
    D=np.c_[np.ones(len(y)),y,X]
    print(label,'adjusted',np.round(np.linalg.lstsq(D,v[:,7:],rcond=None)[0][1],3))
allrows=lambda x:True
E=aggregate(6)
run('full',E,6,allrows)
run('geography',E,6,allrows,geo=True)
run('known',E,6,lambda x:bool(x.get('coordinateUncertaintyInMeters')))
run('specimen',E,6,lambda x:x['basisOfRecord']=='PRESERVED_SPECIMEN')
run('period',E,6,lambda x:1991<=(x.get('year') or 0)<=2020)
run('JMA',E,6,allrows,5)
run('SWEpaired',{k:b for k,b in E.items() if np.isfinite(b[5])},6,allrows)
run('fine',aggregate(8),8,lambda x:(x.get('coordinateUncertaintyInMeters') or 0)<=1000)
def compare(a,b,f=allrows,geo=False):
    pairs=sorted({(k[:6],int(r['speciesKey']==b)) for k,l in obs.items() for r in l if r['speciesKey'] in (a,b) and k[:6] in E and np.isfinite(E[k[:6]][6]) and f(r)})
    V=np.array([E[k] for k,i in pairs]);y=np.array([i for k,i in pairs])
    X=V[:,2:5]
    if geo:X=np.c_[X,V[:,:2]]
    snow=np.log1p(V[:,6])
    print('pair',a,b,geo,'n',len(y)-sum(y),sum(y),'both',len(y)-len(set(k for k,i in pairs)),'SWE median',*[np.median(V[y==i,6]).round(2) for i in range(2)])
    xy=np.array(proj.transform(V[:,0],V[:,1])).T
    for q in [50000,100000,0]:
        groups=np.unique(np.floor(xy/q) if q else np.floor(V[:,0:1]/2),axis=0,return_inverse=True)[1].ravel()
        B=np.unique(groups)
        loss=np.zeros((len(y),5))
        for j,M in enumerate([X,np.c_[X,snow]]+[np.c_[X,snow,V[:,k]] for k in [7,8,9]]):
            for g in B:
                h=groups==g
                z=(M-M[~h].mean(0))/M[~h].std(0).clip(1e-9)
                model=LogisticRegression(C=1,max_iter=500).fit(z[~h],y[~h])
                loss[h,j]=np.logaddexp(0,(1-2*y[h])*model.decision_function(z[h]))
        S=np.array([loss[groups==g].sum(0) for g in B])
        bs=S[np.random.default_rng(45).integers(len(B),size=(2999,len(B)))].sum(1)
        print(q,len(B),'snow',round(100*(1-S[:,1].sum()/S[:,0].sum()),3),'range',np.percentile(100*(1-bs[:,1]/bs[:,0]),[2.5,97.5]).round(3),'mci',np.round(100*(1-S[:,2:].sum(0)/S[:,1].sum()),3))
for a,b in [(0,1),(0,2),(1,2)]:compare(names[a],names[b])
compare(*names[:2],geo=True)
compare(*names[:2],f=lambda x:bool(x.get('coordinateUncertaintyInMeters')))
compare(*names[:2],f=lambda x:x['basisOfRecord']=='PRESERVED_SPECIMEN')
run('strict',aggregate(8),8,lambda x:0<(x.get('coordinateUncertaintyInMeters') or 0)<=1000 and 1991<=(x.get('year') or 0)<=2020)
print('known_geo')
compare(*names[:2],f=lambda x:bool(x.get('coordinateUncertaintyInMeters')),geo=True)
print('known_no_veg23')
compare(*names[:2],f=lambda x:bool(x.get('coordinateUncertaintyInMeters')) and not x['datasetKey'].startswith('d1d4931c'))
