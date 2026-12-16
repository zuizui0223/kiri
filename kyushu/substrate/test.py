"""Compare groups on exactly the same background, from kyushu/."""
import pandas as pd,numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
hab=pd.concat([pd.read_csv('traits/habitat.csv'),pd.read_csv('substrate/extra.csv')])
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'")
bark=set(hab.query("substrate=='bark_rock'").taxon)
floor=set(hab.taxon)-bark
filmy=set(d.query('target==1').species)&bark
assert (len(filmy),len(bark),len(floor))==(5,9,4)
a=q[~q.species.isin(hab.taxon)].copy()
assert not a.target.any()
for k in range(12):
    a['s'+str(k)]=a[['m'+str(i) for i in range(1,13)]].to_numpy()[np.arange(len(a)),(a.peakmonth-1+k)%12]
cols='x y z major early tpi slope north east vmax pmaxv annual vavg pavg'.split()
B=a.groupby('unit').agg(dict(species='nunique',key='size',**{k:'mean' for k in cols+['s'+str(i) for i in range(12)]}))
month=pd.crosstab(a.unit,a.peakmonth,normalize='index').loc[B.index].values
Z=np.c_[B.x,B.y,B.z,B.z**2,np.log1p(B.species),np.log1p(B.key),B.major,B.early,B.tpi,B.slope,B.north,B.east,np.log1p(B.pmaxv),B.vmax,B.vavg,np.log1p(B.pavg),month,B.annual]
annual=B.annual.to_numpy()
M=B[['s'+str(i) for i in range(12)]].values-annual[:,None]
groups=np.floor(B.x.to_numpy()*2)*1000+np.floor(B.y.to_numpy()*2)
def predict(X,y,tr):
    return LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-7).fit(X[tr],y[tr]).predict_proba(X[~tr])[:,1]
def gain(l):
    return 100*(1-l[...,1]/l[...,0])
rows=[];losses={}
def test(label,taxa,omit='none',rotate=False):
    y=B.index.isin(d[d.species.isin(taxa)].unit).astype(int)
    P=np.full((len(y),13 if rotate else 2),np.nan)
    for g in np.unique(groups):
        tr=groups!=g
        X=StandardScaler().fit(Z[tr]).transform(Z)
        H=StandardScaler().fit(M[tr]).transform(M)
        h,m=X[:,13],X[:,-1]
        A=np.c_[X,h*h,h*X[:,2],h*X[:,3],m*m,m*h]
        P[~tr,0]=predict(A,y,tr)
        for k in range(P.shape[1]-1):
            w=H[:,k]
            P[~tr,k+1]=predict(np.c_[A,w,w*w,w*h],y,tr)
    assert np.isfinite(P).all()
    L=-np.log(np.where(y[:,None],P,1-P))
    S=pd.DataFrame(L).groupby(groups).sum().values
    if omit=='none': losses[label]=S[:,:2]
    boot=np.random.default_rng(451).choice(S[:,:2],(4999,len(S)),axis=0).sum(1)
    means=L.mean(0)
    delta=100*(1-means[1:]/means[0])
    rows.append([label,omit,len(taxa),len(y),sum(y),len(S),len(set(groups[y==1])),roc_auc_score(y,P[:,0]),
        roc_auc_score(y,P[:,1]),*means[:2],delta[0],*np.quantile(gain(boot),[.025,.975]),
        1+sum(delta[1:]>delta[0]) if rotate else np.nan,delta[1:].mean() if rotate else np.nan])
for label,taxa in [('bark_rock',bark),('filmy',filmy),('other_bark_rock',bark-filmy),('floor',floor)]:
    test(label,taxa,rotate=True)
    for sp in sorted(taxa):test(label,taxa-{sp},sp)
r=pd.DataFrame(rows,columns='group omitted taxa n cases blocks positive_blocks auc_base auc_peak loss_base loss_peak gain_pct low high month_rank mean_other'.split())
assert len(r)==26 and np.allclose(r.gain_pct,100*(1-r.loss_peak/r.loss_base))
r.to_csv('substrate/results.csv',index=False,float_format='%.8f')
print(r[r.omitted=='none'].round(4).to_string(index=False))
print(r[r.omitted!='none'].groupby('group').gain_pct.agg(['min','max']))
out=[]
for name in ['bark_rock','filmy','other_bark_rock']:
    S=np.c_[losses[name],losses['floor']]
    boot=np.random.default_rng(451).choice(S,(4999,len(S)),axis=0).sum(1)
    out.append([name,gain(S.sum(0))-gain(S.sum(0)[2:]),*np.quantile(gain(boot)-gain(boot[:,2:]),[.025,.975])])
pd.DataFrame(out,columns=['group','minus_floor_pp','low','high']).to_csv('substrate/contrast.csv',index=False)
print(out)
# Follow-up after inspection of the omissions. Same background and covariates.
rows=[]
for width in [.25,.5,1.]:
    groups=np.floor(B.x.to_numpy()/width)*1000+np.floor(B.y.to_numpy()/width)
    for label,taxa in [('barbatum',{'Hymenophyllum barbatum'}),('filmy',filmy),
                       ('remaining',filmy-{'Hymenophyllum barbatum'})]:
        test(label,taxa,str(width),rotate=True)
f=pd.DataFrame(rows,columns=['width' if k=='omitted' else k for k in r.columns])
assert np.isclose(f.query("group=='filmy' and width=='0.5'").gain_pct.iloc[0],r.query("group=='filmy' and omitted=='none'").gain_pct.iloc[0])
f.to_csv('substrate/followup.csv',index=False,float_format='%.8f')
print(f[['group','width','cases','gain_pct','low','high','month_rank']].round(3))
