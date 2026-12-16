"""Run from kyushu/external. No fitting on held-out regions."""
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
hab=pd.concat([pd.read_csv('../traits/habitat.csv'),pd.read_csv('../substrate/extra.csv')])
def inputs(train):
    d=pd.read_csv('../points.csv.gz' if train else 'raw/points.csv.gz')
    q=pd.read_csv('../season/env.csv.gz' if train else 'raw/env.csv.gz')
    if train:
        d=d.query("region=='Kyushu' and quality!='coarse'")
        q=q.query("region=='Kyushu'")
    a=q[~q.species.isin(hab.taxon)].copy()
    assert not a.target.any()
    for k in range(12):
        a['s'+str(k)]=a[['m'+str(i) for i in range(1,13)]].to_numpy()[np.arange(len(a)),(a.peakmonth-1+k)%12]
    cols='x y z major early tpi slope north east vmax pmaxv annual vavg pavg'.split()
    b=a.groupby('unit').agg(dict(region='first',species='nunique',key='size',**{k:'mean' for k in cols+['s'+str(i) for i in range(12)]}))
    month=pd.crosstab(a.unit,a.peakmonth,normalize='index').reindex(columns=range(1,13),fill_value=0)
    t=d[d.species=='Hymenophyllum barbatum']
    b['yobs']=b.index.isin(t.unit).astype(int)
    print('Raw target units',t.groupby('region').unit.nunique())
    return b.join(month)
tr,te=inputs(True),inputs(False)
assert len(tr)==821 and tr.yobs.sum()==65 and not len(tr.index.intersection(te.index))
b=pd.concat([tr,te])
train=b.region.eq('Kyushu').values
months=tr[list(range(1,13))].sum()>0
month=b[months.index[months]].values
b['unsupported']=b[months.index[~months]].sum(axis=1)>0
Z=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east,np.log1p(b.pmaxv),b.vmax,b.vavg,np.log1p(b.pavg),month,b.annual]
M=b[['s'+str(i) for i in range(12)]].values-b.annual.to_numpy()[:,None]
X=StandardScaler().fit(Z[train]).transform(Z)
H=StandardScaler().fit(M[train]).transform(M)
h,m=X[:,13],X[:,-1]
G=np.floor(b.x.to_numpy()*2)*1000+np.floor(b.y.to_numpy()*2)
y=b.yobs.to_numpy()
def predict(T):
    fit=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-7).fit(T[train],y[train])
    return fit.predict_proba(T)[:,1]
rows=[];summary=[]
for scenario in ['fixed','no_xy']:
    A=X if scenario=='fixed' else X[:,2:]
    base=np.c_[A,h*h,h*X[:,2],h*X[:,3],m*m,m*h]
    P=np.array([predict(np.c_[A[:,:14 if scenario=='fixed' else 12],h*h,h*X[:,2],h*X[:,3]]),predict(base)]+[predict(np.c_[base,w,w*w,w*h]) for w in H.T]).T
    assert np.isfinite(P).all()
    loss=np.logaddexp(0,(1-2*y[:,None])*(np.log(np.maximum(P,1e-300))-np.log(np.maximum(1-P,1e-300))))
    for area in ['Shikoku','Kii']:
        idx=b.region.eq(area).values
        t=y[idx]
        L=loss[idx].mean(0)
        auc=[roc_auc_score(t,u) if len(np.unique(t))==2 else np.nan for u in P[idx].T]
        S=pd.DataFrame(loss[idx,1:3]).groupby(G[idx]).sum().values
        boot=np.random.default_rng(451).choice(S,(4999,len(S)),axis=0).sum(1)
        gain=100*(1-L[2:]/L[1])
        summary.append([scenario,area,len(t),sum(t),len(S),len(set(G[idx&(y==1)])),b.unsupported[idx].sum(),*auc[:3],*L[:3],gain[0],*np.quantile(100*(1-boot[:,1]/boot[:,0]),[.025,.975]),1+sum(gain>gain[0]),100*(1-L[2]/L[0]),*P[idx,1:3].mean(0)])
        for k in range(12):rows.append([scenario,area,k,L[k+2],auc[k+2],gain[k]])
r=pd.DataFrame(summary,columns='scenario region n cases blocks pos_blocks unseen_month auc_old auc_base auc_peak loss_old loss_base loss_peak gain_pct lo hi rank gain_vs_old mean_base mean_peak'.split())
assert len(rows)==48 and np.allclose(r.gain_pct,100*(1-r.loss_peak/r.loss_base))
r.to_csv('summary.csv',index=False,float_format='%.8f')
pd.DataFrame(rows,columns='scenario region offset loss auc gain_pct'.split()).to_csv('months.csv',index=False,float_format='%.8f')
print(r.round(4).to_string(index=False))

def reproduce():
    # Rebuild the published Kyushu score using the identical training columns.
    pred=np.zeros((train.sum(),2))
    for g in np.unique(G[train]):
        keep=train&(G!=g)
        test=train&(G==g)
        U=StandardScaler().fit(Z[keep]).transform(Z)
        w=StandardScaler().fit(M[keep]).transform(M)[:,0]
        h,m=U[:,13],U[:,-1]
        A=np.c_[U,h*h,h*U[:,2],h*U[:,3],m*m,m*h]
        for i,T in enumerate([A,np.c_[A,w,w*w,w*h]]):
            fit=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-7).fit(T[keep],y[keep])
            pred[test[train],i]=fit.predict_proba(T[test])[:,1]
    val=-np.log(np.where(y[train,None],pred,1-pred)).mean(0)
    assert np.isclose(100*(1-val[1]/val[0]),3.36168762)
reproduce()
