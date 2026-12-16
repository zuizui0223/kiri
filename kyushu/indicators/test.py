"""Run from kyushu after inverse. Training-only selection by component contribution."""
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
comparisons=[];metrics=[];ranks=[];picks=[]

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
    taxa=pd.crosstab(a.unit,a.species).columns.to_numpy()
    for j in [0,1]:
        y=Y[:,j]
        predictions={}
        for g in np.unique(G):
            test=G==g;tr=main & ~test
            z=StandardScaler().fit(X[tr]).transform(X)
            def logistic(A):
                return LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(A[tr],y[tr])
            def record(key,model,A):
                predictions.setdefault(key,np.full(len(y),np.nan))[test]=model.predict_proba(A[test])[:,1]
            def axes(c):
                r=c-Ridge(alpha=10).fit(z[tr],c[tr]).predict(z)
                pc=PCA(n_components=min(k,c.shape[1]),svd_solver='full').fit(r[tr])
                U=pc.transform(r)
                A=np.c_[z,U];lr=logistic(A)
                beta=lr.coef_[0,z.shape[1]:]@pc.components_
                assert np.allclose(U@lr.coef_[0,z.shape[1]:],(r-pc.mean_)@beta)
                return lr,A,beta,r
            cols=C[tr].sum(0)>0
            c=C[:,cols];sp=taxa[cols]
            lr,A,beta,r=axes(c)
            score=beta*r[tr].std(0)
            order=np.argsort(-abs(score))
            record('base',logistic(z),z);record('full',lr,A)
            if g==-1:
                for h,i in enumerate(order):
                    hit=c[tr,i]>0
                    ranks.append([label,names[j],sp[i],h+1,int(hit.sum()),int(y[tr][hit].sum()),beta[i],score[i],int((c[test,i]>0).sum())])
            else:
                for h,i in enumerate(order[:10]):
                    picks.append([label,names[j],sp[i],h+1,score[i]])
            for key,idx in [('top1',order[:1]),('top3',order[:3]),('top5',order[:5]),('top10',order[:10]),
                            ('positive5',order[score[order]>0][:5]),('negative5',order[score[order]<0][:5])]:
                B=np.c_[z,r[:,idx]]
                record(key,logistic(B),B)
            common=np.argsort(-(c[tr]>0).sum(0),kind='stable')[:10]
            B=np.c_[z,r[:,common]]
            record('frequent10',logistic(B),B)
            u=r[:,order[:10]]
            ii,jj=np.triu_indices(10,1)
            B=np.c_[z,u,u[:,ii]*u[:,jj]]
            record('pairs10',logistic(B),B)
            for n in [1,5,10]:
                keep=np.delete(c,order[:n],axis=1)
                # same sites and effort, renormalize remaining species.
                norm=np.linalg.norm(keep,axis=1,keepdims=True)
                keep=keep/np.where(norm>0,norm,1)
                fit,B,_,_=axes(keep)
                record('drop'+str(n),fit,B)
        for region,sel in [('Kyushu',main),('Yakushima',~main)]:
            if width!=.5 and region=='Yakushima':continue
            for a1,a2 in [('frequent10','top10'),('top10','pairs10')]:
                L=np.column_stack([-np.log(np.where(y[sel],predictions[model][sel],1-predictions[model][sel])) for model in ['base',a1,a2]])
                compare=lambda v:100*(v[...,1]-v[...,2])/v[...,0]
                lo=hi=np.nan
                if region=='Kyushu':
                    sums=pd.DataFrame(L).groupby(G[sel]).sum().values
                    boot=np.random.default_rng(207).choice(sums,(4999,len(sums)),axis=0).sum(1)
                    lo,hi=np.quantile(compare(boot),[.025,.975])
                comparisons.append([label,names[j],region,a1,a2,compare(L.sum(0)),lo,hi])
            for key,v in predictions.items():
                assert np.isfinite(v).all()
                loss=lambda p:-np.log(np.where(y[sel],p[sel],1-p[sel]))
                LL=np.c_[loss(predictions['base']),loss(v),loss(predictions['full'])]
                gain=lambda a:100*(1-a[...,1]/a[...,0])
                diff=lambda a:100*(a[...,1]-a[...,2])/a[...,0]
                lo=hi=dl=dh=np.nan
                if region=='Kyushu':
                    sums=pd.DataFrame(LL).groupby(G[sel]).sum().values
                    boot=np.random.default_rng(207).choice(sums,(4999,len(sums)),axis=0).sum(1)
                    lo,hi=np.quantile(gain(boot),[.025,.975])
                    dl,dh=np.quantile(diff(boot),[.025,.975])
                metrics.append([label,names[j],region,key,int(sel.sum()),int(y[sel].sum()),roc_auc_score(y[sel],v[sel]),gain(LL.sum(0)),lo,hi,diff(LL.sum(0)),dl,dh])
for args in [('default',),('fine',.25),('coarse',1),('rich3',.5,20,3),('historical',.5,20,1,True)]:
    evaluate(*args)
m=pd.DataFrame(metrics,columns='scenario target region model n cases auc gain lo hi gap gap_lo gap_hi'.split())
a=pd.DataFrame(ranks,columns='scenario target species rank grids joint beta signed_sd island_grids'.split())
p=pd.DataFrame(picks,columns='scenario target species position score'.split())
keys=['scenario','target','species']
for n in [1,3,5,10]:
    a=a.merge(p[p.position<=n].groupby(keys).size().rename('selected'+str(n)),on=keys,how='left')
a=a.fillna(0)
a.to_csv('indicators/rank.csv',index=False)
m.to_csv('indicators/results.csv',index=False)
ref=pd.read_csv('inverse/biology.csv').query("model=='axes'")
check=m.query("model=='full'").merge(ref,on=['scenario','target','region'])
assert len(check)==16 and np.allclose(check.gain,check.gain_pct)
print(a.query("scenario=='default' and target=='family'").head(12).round(4).to_string(index=False))

pd.DataFrame(comparisons,columns='scenario target region reference alternative delta_pp lo hi'.split()).to_csv('indicators/contrasts.csv',index=False)
