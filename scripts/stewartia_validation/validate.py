import numpy as np,csv,pickle
from collections import defaultdict
from pyproj import Transformer
from sklearn.metrics import roc_auc_score,average_precision_score
from stewartia_tc import vy,vx,vpd
from water_data import normal
proj=Transformer.from_crs(4326,6933,always_xy=True)
records=pickle.load(open('survey.pkl','rb'))
env=pickle.load(open('MCI.pkl','rb'))
tc=[]
for name in ['soil','aet','def']:
 v,yy,xx=normal(name)
 assert np.allclose(vy,yy) and np.allclose(vx,xx)
 tc.append(v.mean(0) if name=='soil' else v.sum(0))
weather=np.stack([vpd,*tc])
cells=defaultdict(list)
for k,v in env.items():
 x,y=v[:2]
 cells[k[:6]].append(np.r_[v,weather[:,abs(vy-y).argmin(),abs(vx-x).argmin()]])
E={}
for k,l in cells.items():
 if len(l)<10:continue
 a=np.array(l);b=np.nansum(a,0)/np.maximum(np.isfinite(a).sum(0),1)
 b[np.isfinite(a).mean(0)<.8]=np.nan
 if np.isfinite(b[6]):E[k]=np.r_[b,len(l)]
data=[r for r in records if r[1][:6] in E]
V=np.array([E[r[1][:6]] for r in data])
src=np.array([r[0] for r in data])
Y=np.array([r[-3:] for r in data])
eff=np.log1p(np.array([r[4:6] for r in data]))
keys=np.array([r[1][:6] for r in data])
XY=np.array(proj.transform(V[:,0],V[:,1])).T
for source in ['23','67']:
 h=src==source
 print(source,h.sum(),len(set(keys[h])),Y[h].sum(0),Y[h].any(1).sum(),len(set(keys[h&Y.any(1)])),flush=True)
print('complete',np.isfinite(V).sum(0),flush=True)
from scipy.special import expit
def fit(x,y):
    X=np.c_[np.ones(len(y)),x]
    b=np.zeros(X.shape[1])
    P=np.eye(len(b));P[0,0]=0
    for _ in range(80):
        p=expit(X@b)
        step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+P,X.T@(y-p)-P@b)
        b+=step
        if abs(step).max()<1e-8:return b
    raise ValueError('no convergence')
def evaluate(X,y,g):
 groups=np.unique(g)
 if len(groups)<5 or min(y[g!=k].sum() for k in groups)<5:return
 predictions=np.zeros((len(y),2));coefs=[]
 for k in groups:
    h=g==k
    Z=(X-X[~h].mean(0))/X[~h].std(0).clip(1e-7)
    for j,A in enumerate([Z[:,:-1],Z]):
        beta=fit(A[~h],y[~h])
        predictions[h,j]=beta[0]+A[h]@beta[1:]
    coefs.append(beta[-1])
 L=np.logaddexp(0,(1-2*y[:,None])*predictions)
 S=np.array([L[g==k].sum(0) for k in groups])
 R=S[np.random.default_rng(2401).integers(len(S),size=(4999,len(S)))].sum(1)
 ci=np.percentile(100*(1-R[:,1]/R[:,0]),[2.5,97.5])
 perf=[fn(y,p) for fn in (roc_auc_score,average_precision_score) for p in predictions.T]
 return [len(y),y.sum(),len(groups),sum(y[g==k].sum()>0 for k in groups),*np.round([100*(1-S[:,1].sum()/S[:,0].sum()),*ci,*perf,np.median(coefs)],6)]
base=np.c_[src=='67',eff,V[:,2],(V[:,2]/1000)**2,V[:,3:5],np.log1p(V[:,6]),np.log(V[:,14])]
geo=np.c_[base,V[:,:2]]
controls={'climate':base,'geo':geo,'water':np.c_[geo,V[:,10:14]],'noRichness':np.delete(geo,[1,2],axis=1)}
with open('scores.csv','w') as f:
 w=csv.writer(f)
 w.writerow('taxon frame baseline mci km n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 for t,y in zip(['any','pseudocamellia','monadelpha','serrata'],[Y.max(1),*Y.T]):
    for frame in ['both','23','67','rich','SW_box']:
        h={'both':np.ones(len(src),bool),'23':src=='23','67':src=='67','rich':eff[:,1]>=np.log(3),'SW_box':(V[:,0]<132)&(V[:,1]<34)}[frame]
        if y[h].sum()<8:continue
        for label,b in controls.items():
            if frame!='both' and label!='geo':continue
            for idx,metric in [(7,'annual'),(8,'summer'),(9,'night')]:
                X=np.c_[b,V[:,idx]]
                valid=h&np.isfinite(X).all(1)
                for km in ([50,100] if frame=='both' or t=='any' else [50]):
                    g=np.unique(np.floor(XY[valid]/(1000*km)),axis=0,return_inverse=True)[1].ravel()
                    result=evaluate(X[valid],y[valid],g)
                    if result:w.writerow([t,frame,label,metric,km,*result])
            f.flush()
# Collapse repeated visits/nearby plots to one outcome per mesh, with survey effort covariates.
with open('cells.csv','w') as f:
 w=csv.writer(f)
 w.writerow('taxon frame baseline mci km n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 for frame in ['both','23','67']:
    cells=sorted(set(keys if frame=='both' else keys[src==frame]))
    indices=[np.where((keys==k)&((src==frame)|(frame=='both')))[0] for k in cells]
    yc=np.array([Y[i].max() for i in indices])
    e=np.array([E[k] for k in cells])
    R=np.array([[np.log1p(sum(src[i]=='23')),np.log1p(sum(src[i]=='67')),*eff[i].mean(0)] for i in indices])
    b=np.c_[R,e[:,:2],e[:,2],(e[:,2]/1000)**2,e[:,3:5],np.log1p(e[:,6]),np.log(e[:,14])]
    for km in [50,100]:
        g=np.unique(np.floor(np.array(proj.transform(e[:,0],e[:,1])).T/(km*1000)),axis=0,return_inverse=True)[1].ravel()
        for idx,metric in [(7,'annual'),(8,'summer'),(9,'night')]:
            result=evaluate(np.c_[b,e[:,idx]],yc,g)
            if result:w.writerow(['any',frame,'geo',metric,km,*result])
