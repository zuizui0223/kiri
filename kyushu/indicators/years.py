"""Separate the years used for predictors and responses in repeat grids."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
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
pred=np.zeros((len(y),5))
for g in np.unique(G):
    tr=G!=g
    x=StandardScaler().fit(first_Z[tr]).transform(first_Z)
    c=C[:,C[tr].sum(0)>0]
    r=c-Ridge(alpha=10).fit(x[tr],c[tr]).predict(x)
    pc=PCA(n_components=20,svd_solver='full').fit(r[tr])
    U=pc.transform(r)
    def fit(A):
        return LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(A[tr],y[tr])
    beta=fit(np.c_[x,U]).coef_[0,-20:]@pc.components_
    idx=np.argsort(-abs(beta*r[tr].std(0)))[:10]
    common=np.argsort(-(c[tr]>0).sum(0),kind='stable')[:10]
    u=r[:,idx]
    i,j=np.triu_indices(10,1)
    for k,A in enumerate([x,np.c_[x,U],np.c_[x,u],np.c_[x,r[:,common]],np.c_[x,u,u[:,i]*u[:,j]]]):
        pred[~tr,k]=fit(A).predict_proba(A[~tr])[:,1]
L=-np.log(np.where(y[:,None],pred,1-pred))
sums=pd.DataFrame(L).groupby(G).sum().values
boot=np.random.default_rng(207).choice(sums,(4999,len(sums)),axis=0).sum(1)
rows=[]
for i,name in enumerate(['base','full','top10','frequent10','pairs10']):
    gain=lambda a:100*(1-a[...,i]/a[...,0])
    rows.append([name,len(y),int(sum(y)),roc_auc_score(y,pred[:,i]),gain(L.sum(0)),*np.quantile(gain(boot),[.025,.975])])
out=pd.DataFrame(rows,columns='model n cases auc gain lo hi'.split())
assert np.isclose(out.gain.iloc[1],.40317468552)
out.to_csv('indicators/years.csv',index=False)
print(out)
