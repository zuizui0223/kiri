"""Spatial transfer of residual community axes. Run inside kyushu/."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

q=pd.read_csv('season/env.csv.gz')
assert not q.target.any() and not q.family.eq('Hymenophyllaceae').any()
d=pd.read_csv('points.csv.gz').query("target==1 and quality!='coarse' and region!='other'")
assert not d.key.isin(q.key).any()
d=d[~d.species.isin(['Vandenboschia quelpaertensis','Vandenboschia stenosiphon'])]
hb=d.species.eq('Hymenophyllum barbatum')
climate=[];biology=[];support=[]

def evaluate(label,width=.5,k=20,minimum=1,early=False):
    a=q[q.early].copy() if early else q.copy()
    t=d[d.year<=2010] if early else d
    fields='x y z tpi slope north east early major annual mpeak vavg pavg vmax pmaxv'.split()
    b=a.groupby('unit').agg(dict(region='first',species='nunique',key='size',year='nunique',
        datasetKey='nunique',**{j:'mean' for j in fields}))
    b=b[b.species>=minimum]
    C=pd.crosstab(a.unit,a.species).loc[b.index].gt(0).to_numpy(float)
    C=np.sqrt(C/C.sum(1,keepdims=True))
    mon=pd.crosstab(a.unit,a.peakmonth,normalize='index').loc[b.index]
    X=np.c_[b.x,b.y,b.z,b.z**2,b.tpi,b.slope,b.north,b.east,b.early,b.major,
        np.log1p(b[['species','key','year','datasetKey']]),b.vavg,np.log1p(b.pavg),
        b.vmax,np.log1p(b.pmaxv),b.vmax**2,b.z*b.vmax,mon]
    main=b.region.eq('Kyushu').to_numpy()
    G=(np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
    G[~main]=-1
    M=b[['annual','mpeak']].to_numpy()
    names=['family','without_barbatum','barbatum']
    Y=np.column_stack([b.index.isin(u.unit) for u in [t,t[~hb.loc[t.index]],t[hb.loc[t.index]]]]).astype(int)
    m0=np.full_like(M,np.nan);delta=m0.copy()
    p=np.full((len(b),len(names),4),np.nan)
    for g in np.unique(G):
        test=G==g;tr=main & ~test
        assert not (tr&test).any()
        z=StandardScaler().fit(X[tr]).transform(X)
        # Residualize all columns with the same training-only nuisance model.
        D=np.c_[M,C[:,C[tr].sum(0)>0]]
        fit=Ridge(alpha=10).fit(z[tr],D[tr])
        pred=fit.predict(z)
        m0[test]=pred[test,:2]
        R=D-pred
        pc=PCA(n_components=k,svd_solver='full').fit(R[tr,2:])
        U=pc.transform(R[:,2:])
        cloud=Ridge(alpha=10).fit(U[tr],R[tr,:2]).predict(U)
        delta[test]=cloud[test]
        # Secondary supervised benchmark. Target labels enter only here.
        for j,y in enumerate(Y.T):
            for i,A in enumerate([z,np.c_[z,U],np.c_[z,U,StandardScaler().fit(M[tr]).transform(M)],np.c_[z,StandardScaler().fit(M[tr]).transform(M)]]):
                lr=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(A[tr],y[tr])
                p[test,j,i]=lr.predict_proba(A[test])[:,1]
    assert np.isfinite(p).all() and np.isfinite(delta+m0).all()
    for region,sel in [('Kyushu',main),('Yakushima',~main)]:
        if region=='Yakushima' and width!=.5:continue
        groups=G[sel] if region=='Kyushu' else np.arange(sel.sum())
        def compare(loss):
            sums=pd.DataFrame(loss).groupby(groups).sum().values
            gain=lambda v:100*(1-v[...,1]/v[...,0])
            lo=hi=np.nan
            if region=='Kyushu':
                boot=np.random.default_rng(207).choice(sums,(4999,len(sums)),axis=0).sum(1)
                lo,hi=np.quantile(gain(boot),[.025,.975])
            delete=gain(sums.sum(0)-sums)
            return [gain(sums.sum(0)),lo,hi,delete.min(),delete.max()]
        key=[label,region,int(sel.sum())]
        support.append(key+[len(set(groups)),sum(b.species[sel]==1),int((C[sel]>0).any(0).sum()),*Y[sel].sum(0)])
        for h,month in enumerate(['annual','peak']):
            r=(M-m0)[sel,h];s=delta[sel,h]
            loss=np.c_[r*r,(r-s)**2]
            climate.append(key+[month,*np.sqrt(loss.mean(0)),np.corrcoef(r,s)[0,1],*compare(loss)])
        for j,target in enumerate(names):
            y=Y[sel,j];pred=p[sel,j]
            loss=-np.log(np.clip(np.where(y[:,None],pred,1-pred),1e-15,1))
            auc=[roc_auc_score(y,v) if len(set(y))>1 else np.nan for v in pred.T]
            for i,l,model in [(0,1,'axes'),(0,3,'MCI'),(1,2,'MCI_after_axes'),(3,2,'axes_after_MCI')]:
                biology.append(key+[target,int(sum(y)),model,auc[i],auc[l],*compare(loss[:,[i,l]]),
                    *[np.corrcoef(v,y-pred[:,0])[0,1] for v in delta[sel].T]])

for args in [('default',),('fine',.25),('coarse',1),('pc5',.5,5),('pc50',.5,50),
             ('rich3',.5,20,3),('historical',.5,20,1,True)]:
    evaluate(*args)
key='scenario region n '
stats='gain_pct lo hi min_delete max_delete'
for file,rows,cols in [
    ('support',support,'units single_species taxa family without_barbatum barbatum'),
    ('cloud',climate,'month rmse0 rmse1 residual_r '+stats),
    ('biology',biology,'target cases model auc0 auc1 '+stats+' r_annual r_peak')]:
    out=pd.DataFrame(rows,columns=(key+cols).split())
    out.to_csv('inverse/'+file+'.csv',index=False)
    print(out[out.scenario=='default'].round(5).to_string(index=False))
