"""Run inside kyushu after traits/screen.py. No focal records in covariates."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

panel=pd.read_csv('traits/screen.csv').set_index('taxon')
taxa=panel.drop(['Vandenboschia quelpaertensis','Vandenboschia stenosiphon'])
fam=taxa.family.to_numpy()
q=pd.read_csv('season/env.csv.gz')
q=q[q.species.notna() & ~q.species.isin(panel.index)]
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
assert not q.key.isin(d[d.species.isin(panel.index)].key).any()
cols='x y z major early tpi slope north east vmax pmaxv annual mpeak'.split()
b=q.groupby('unit').agg(dict(region='first',species='nunique',key='size',**{k:'mean' for k in cols}))
Y=pd.crosstab(d.unit,d.species).reindex(index=b.index,columns=taxa.index,fill_value=0).gt(0).to_numpy(float)
A=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east,np.log1p(b.pmaxv),b.vmax,b.annual,b.mpeak]
main=b.region.eq('Kyushu').to_numpy()
assert (main.sum(),(~main).sum(),Y.shape[1])==(348,29,66)
same=fam[:,None]==fam
eye=np.eye(len(fam),dtype=bool)
weights={}
for name,mask in [('all_others',~eye),('same_family',same&~eye),('other_families',~same),('self',eye)]:
    assert name=='self' or not mask.diagonal().any()
    weights[name]=mask/mask.sum(axis=0)

def fit(X,y):
    # Separate penalized binomial fits, one column per donor.
    B=np.zeros((X.shape[1],y.shape[1]))
    penalty=np.eye(len(B))*10
    penalty[0,0]=0
    assert np.all(y.sum(0)>0)
    for _ in range(60):
        p=expit(X@B)
        grad=X.T@(p-y)+penalty@B
        if np.max(np.abs(grad))<1e-7:return B
        H=(X.T*(p*(1-p)).T[:,None,:])@X+penalty
        B-=np.linalg.solve(H,grad.T[:,:,None])[:,:,0].T
    raise RuntimeError('no convergence')

models=['base','annual','peak_main','peak']
rows=[];summary=[];diagnostics=[]
for width in [.5,.25,1.]:
    groups=(np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
    groups[~main]=-1
    donors=np.full((len(Y),len(models),len(fam)),np.nan)
    for g in np.unique(groups):
        test=groups==g
        tr=main & ~test
        x=StandardScaler().fit(A[tr]).transform(A)
        h=x[:,13];a=x[:,14];m=x[:,15]
        base=np.c_[x[:,:14],h*h,x[:,2]*h,x[:,3]*h]
        for j,R in enumerate([base,np.c_[base,a,a*a,a*h],np.c_[base,m,m*m],np.c_[base,m,m*m,m*h]]):
            X=np.c_[np.ones(len(R)),R]
            donors[test,j]=expit(X[test]@fit(X[tr],Y[tr]))
            if g==-1 and width==.5:
                for k in [0,32,65]:
                    ref=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-10).fit(R[tr],Y[tr,k])
                    assert np.allclose(donors[test,j,k],ref.predict_proba(R[test])[:,1],atol=1e-6)
    assert np.isfinite(donors).all()
    for name,W in weights.items():
        pred=donors@W
        for region,sel in [('Kyushu',main),('Yakushima',~main)]:
            if width!=.5 and region=='Yakushima':continue
            P=pred[sel];y=Y[sel]
            loss=-np.log(np.clip(np.where(y[:,None,:],P,1-P),1e-15,1))
            L=loss.mean(0)
            gain=100*(1-L/L[0])
            auc=np.array([[roc_auc_score(v,p) if v.min()!=v.max() else np.nan
                           for p in P[:,:,k].T] for k,v in enumerate(y.T)])
            for k,sp in enumerate(taxa.index):
                rows.append([width,region,name,sp,fam[k],len(y),int(y[:,k].sum()),*L[:,k],*gain[1:,k],*auc[k]])
            for label,idx in [('all',np.ones(len(fam),bool))]+[(f,fam==f) for f in np.unique(fam)]:
                ll=loss[:,:,idx].mean(2)
                # Resample blocks jointly for all species. Island deletion is descriptive.
                units=pd.DataFrame(ll).groupby(groups[sel]).sum().values if region=='Kyushu' else ll
                delete=units.sum(0)-units
                base_sum=ll[:,0].sum()
                for j in [1,3]:
                    stat=lambda z:100*(1-z[...,j]/z[...,0])
                    low=high=np.nan
                    if region=='Kyushu':
                        resamp=np.random.default_rng(73).choice(units,(4999,len(units)),axis=0).sum(1)
                        low,high=np.quantile(stat(resamp),[.025,.975])
                    yes=y[:,idx].astype(bool)
                    delta=(loss[:,0,idx]-loss[:,j,idx])/idx.sum()
                    contrib=100*delta[yes].sum()/base_sum
                    found=yes.any(0)
                    assert found.any()
                    diagnostics.append([width,region,name,label,models[j],len(units),int(yes.sum()),int((gain[j,idx]>0).sum()),
                        stat(ll.sum(0)),low,high,stat(delete).min(),stat(delete).max(),contrib,
                        100*delta[~yes].sum()/base_sum,stat(L[:,idx][:,found].mean(1))])
                rel=lambda x:100*(1-x[...,3]/x[...,0])
                lo=hi=np.nan
                if region=='Kyushu':
                    sums=pd.DataFrame(ll).groupby(groups[sel]).sum().values
                    boot=np.random.default_rng(73).choice(sums,(4999,len(sums)),axis=0).sum(1)
                    lo,hi=np.quantile(rel(boot),[.025,.975])
                avg=ll.mean(0)
                summary.append([width,region,name,label,idx.sum(),(y[:,idx].sum(0)>0).sum(),sum(gain[3,idx]>0),
                    *avg,*list(100*(1-avg[1:]/avg[0])),lo,hi,np.median(gain[3,idx]),*np.nanmean(auc[idx],axis=0)])
keys='width region donor'.split()
losscols=['loss_'+k for k in models]+['gain_'+k for k in models[1:]]
ac=['auc_'+k for k in models]
pd.DataFrame(rows,columns=keys+['taxon','family','n','cases']+losscols+ac).to_csv('transfer/taxa.csv',index=False)
s=pd.DataFrame(summary,columns=keys+'family taxa detected improved'.split()+losscols+['lo','hi','median_gain']+ac)
s.to_csv('transfer/summary.csv',index=False)
print(s.query("width==0.5 and (family=='all' or family=='Hymenophyllaceae')").drop(columns=losscols[:4]).round(4).to_string(index=False))

diag=pd.DataFrame(diagnostics,columns=keys+'family model units records improved gain lo hi delete_min delete_max presence_pp unrecorded_pp detected_gain'.split())
assert np.allclose(diag.presence_pp+diag.unrecorded_pp,diag.gain)
diag.to_csv('transfer/checks.csv',index=False)
