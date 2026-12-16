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

def panel(label,width=.5,k=20,minimum=1,early=False):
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
    return X,C,Y[:,0],G
X0,C0,Y0,G0=panel("default")
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'")
assert not q.target.any()
d=pd.read_csv('points.csv.gz').query("target==1 and region=='Kyushu' and quality!='coarse'")
d=d[~d.species.isin(['Vandenboschia quelpaertensis','Vandenboschia stenosiphon'])]
q=q[q.groupby('unit').year.transform('nunique')>=2].copy()
q['first']=q.year==q.groupby('unit').year.transform('min')
fields='x y z tpi slope north east early major annual mpeak vavg pavg vmax pmaxv'.split()
b=q.groupby('unit')[fields].mean()
assert len(b)==303
G=(np.floor(b.x*2)*1000+np.floor(b.y*2)).to_numpy()
def controls(a):
    v=a.groupby('unit')[fields].mean()
    months=pd.crosstab(a.unit,a.peakmonth,normalize='index').reindex(index=b.index,columns=sorted(q.peakmonth.unique()),fill_value=0)
    return np.c_[v.x,v.y,v.z,v.z**2,v.tpi,v.slope,v.north,v.east,v.early,v.major,
        v.vavg,np.log1p(v.pavg),v.vmax,np.log1p(v.pmaxv),v.vmax**2,v.z*v.vmax,months]
Z=controls(q)
parts={}
for name,a in [('first',q[q['first']]),('later',q[~q['first']])]:
    u=a.groupby('unit').agg(dict(species='nunique',key='size',year='nunique',datasetKey='nunique',major='mean'))
    effort=np.c_[np.log1p(u),a.groupby('unit').year.mean()]
    Z=np.c_[Z,effort]
    if name=='first':
        first_Z=np.c_[controls(a),effort]
    C=pd.crosstab(a.unit,a.species).loc[b.index].gt(0).to_numpy(float)
    t=d.merge(a[['unit','year']].drop_duplicates(),on=['unit','year'],validate='many_to_one')
    parts[name]=(np.sqrt(C/C.sum(1,keepdims=True)),b.index.isin(t.unit).astype(int))
C=parts['first'][0]
y=parts['later'][1]

rows=[];coef=[];counts={}
for label,X,C,y,G in [('all_years',X0,C0,Y0,G0),('first_to_later',first_Z,C,y,G)]:
    source=q[q['first']] if label=='first_to_later' else pd.read_csv('season/env.csv.gz')
    species=pd.crosstab(source.unit,source.species).columns.to_numpy()
    main=G!=-1
    pred=np.zeros((len(y),6))
    for g in np.unique(G):
        tr=main&(G!=g)
        x=StandardScaler().fit(X[tr]).transform(X)
        common=np.argsort(-(C[tr]>0).sum(0),kind='stable')[:10]
        c=C[:,common]
        B=(c>0).astype(float)
        F=np.c_[B.sum(1),c.sum(1)]
        for i,A in enumerate([x,F,c,B,np.c_[F,c],B.sum(1,keepdims=True)/np.sqrt(10)]):
            if i:
                r=A-Ridge(alpha=10).fit(x[tr],A[tr]).predict(x)
                A=np.c_[x,r]
            fit=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(A[tr],y[tr])
            if i==3 and g!=-1:
                for col,value in zip(common,fit.coef_[0,-10:]):
                    coef.append([label,species[col],value,int(value>0)])
            pred[G==g,i]=fit.predict_proba(A[G==g])[:,1]
    L=-np.log(np.where(y[:,None],pred,1-pred))
    for region,sel in [('Kyushu',main),('Yakushima',~main)]:
        if not sel.any():continue
        for i,j,name in [(0,1,'aggregate'),(0,2,'identity'),(0,3,'binary'),(0,4,'both'),(1,4,'identity_after_aggregate'),(0,5,'binary_count'),(5,3,'binary_after_count')]:
            diff=lambda v:100*(v[...,i]-v[...,j])/v[...,0]
            lo=hi=np.nan
            if region=='Kyushu':
                sums=pd.DataFrame(L[sel]).groupby(G[sel]).sum().values
                boot=np.random.default_rng(207).choice(sums,(4999,len(sums)),axis=0).sum(1)
                lo,hi=np.quantile(diff(boot),[.025,.975])
            rows.append([label,region,name,diff(L[sel].sum(0)),lo,hi,roc_auc_score(y[sel],pred[sel,j])])
o=pd.DataFrame(rows,columns='panel region model delta_pp lo hi auc'.split())
assert np.allclose(o.query("region=='Kyushu' and model=='identity'").delta_pp,[1.58682347,.527884],atol=1e-5)
o.to_csv('indicators/identity.csv',index=False)
print(o.round(4).to_string(index=False))

pd.DataFrame(coef,columns=['panel','species','beta','positive']).groupby(['panel','species']).agg(folds=('beta','size'),mean_beta=('beta','mean'),positive=('positive','sum')).to_csv('indicators/directions.csv')
