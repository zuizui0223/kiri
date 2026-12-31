"""RF44 exploratory inverse ecological calibration diagnostic.
Atlas-derived out-of-block trait composition residual; direct camera held-region
validation. No raster modification, no real trajectory RL, no fog truth from plants.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd,geopandas as gp
from pyproj import Transformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf44');O.mkdir(exist_ok=True)
rng=np.random.default_rng(44)
G=pd.read_csv('prep/grids.csv')
T=pd.read_csv('prep/traits.csv',index_col=0)
S=gp.read_file('source/japan_ferns_shape_full.gpkg');b=S.geometry.bounds
tf=Transformer.from_crs(4326,S.crs,always_xy=True)
C=pd.read_csv('source/japan_ferns_comm_full.csv').set_index('grids').loc[G.grids,T.index].to_numpy(float)
F=np.flatnonzero(T.filmy.to_numpy()==1);N=np.flatnonzero(T.filmy.to_numpy()==0)
# Rarity-matched placebo trait sets. No camera outcomes used to choose traits.
freq=C.sum(0);R=[]
for i in range(99):
    picked=[]
    for j in F:
        pool=np.array([k for k in N if k not in picked]); delta=np.abs(np.log1p(freq[pool])-np.log1p(freq[j]))
        picked.append(int(rng.choice(pool[np.argsort(delta)[:min(20,len(pool))]])))
    R.append(picked)
labels=['filmy']+[f'placebo_{i:02}' for i in range(len(R))]
# Response is log odds of the presence richness of selected taxa, not cover.
Y=np.stack([np.log((C[:,j].sum(1)+.5)/(C.sum(1)-C[:,j].sum(1)+.5)) for j in [F,*R]],axis=1)
cov=['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','annual','dry_annual','warm_minus_cold','warm_night_minus_day']
# Biological residual from models trained outside the target 100km block.
Z=np.zeros_like(Y)
for k in G.block.unique():
    a=G.block.ne(k).to_numpy();scale=StandardScaler().fit(G.loc[a,cov]);X=scale.transform(G[cov])
    m=Ridge(alpha=20).fit(X[a],Y[a]);err=Y[a]-m.predict(X[a]);sd=np.maximum(err.std(0),.1)
    Z[~a]=np.clip((Y[~a]-m.predict(X[~a]))/sd,-3,3)
Z=pd.DataFrame(Z,columns=labels);Z['k']=G.k
A=pd.read_csv('camera/predictions.csv.gz')
x,y=tf.transform(A.lon,A.lat)
A['k']=np.floor((x-b.minx.min())/20000).astype(int)*10000+np.floor((y-b.miny.min())/20000).astype(int)
A['matched']=A.k.isin(G.k)
A.groupby('region').agg(rows=('seen','size'),matched=('matched','sum'),sites=('site','nunique')).to_csv(O/'coverage.csv')
A=A[A.matched].copy()
keys=['region','site','cam','h','hr','k']
B=A.groupby(keys).agg(n=('seen','size'),y=('seen','mean'),v12=('v12','mean'),z_native=('z_native','mean'),cloud=('cloud_score','mean'),vpd=('vpd','mean'),rain=('sample_rain','mean'),temp=('temp','mean')).reset_index()
B=B[B.n>=10].merge(Z,on='k',validate='m:1')
assert len(B.region.unique())>=6
B['residual']=B.y-B.v12
physical=['v12','z_native','cloud','vpd','rain','temp']
arms=['v12','intercept','physical','physical_filmy',*['physical_'+x for x in labels[1:]]]
pred={k:np.full(len(B),np.nan) for k in arms};pred['v12']=B.v12.to_numpy()
coef=[]
for region in B.region.unique():
    tr=B.region.ne(region).to_numpy();te=~tr
    train=B[tr];test=B[te]
    w=1/train.region.map(train.region.value_counts()).to_numpy()
    base=train.v12.to_numpy();res=train.residual.to_numpy()
    pred['intercept'][te]=np.clip(test.v12+np.average(res,weights=w),0,1)
    s=StandardScaler().fit(train[physical],sample_weight=w);X=s.transform(B[physical])
    # fixed ridge penalty, each training region total weight one.
    m=Ridge(alpha=3).fit(X[tr],res,sample_weight=w)
    off=m.predict(X)
    pred['physical'][te]=np.clip(test.v12+off[te],0,1)
    # Add trait residual as one extra feature with identical model complexity;
    # no selection among placebos, no target-region camera labels in calibration.
    for k in labels:
        zz=B[k].to_numpy()[:,None]
        zz=StandardScaler().fit(zz[tr],sample_weight=w).transform(zz)
        M=Ridge(alpha=3).fit(np.c_[X[tr],zz[tr]],res,sample_weight=w)
        p=M.predict(np.c_[X[te],zz[te]])
        pred['physical_'+k][te]=np.clip(test.v12+p,0,1)
        if k=='filmy':coef.append(dict(region=region,filmy_coef=M.coef_[-1]))
for k,p in pred.items():assert np.isfinite(p).all(),k
for k in ['v12','intercept','physical','physical_filmy']:B[k+'_pred']=pred[k]
B[['region','site','cam','h','hr','k','n','y','v12','filmy','v12_pred','intercept_pred','physical_pred','physical_filmy_pred']].to_csv(O/'predictions.csv',index=False)
pd.DataFrame(coef).to_csv(O/'fold_coefficients.csv',index=False)
rows=[]
for reg,g in B.groupby('region'):
    i=g.index;y=g.y.to_numpy()
    for k,p in pred.items():rows.append(dict(region=reg,arm=k,groups=len(g),labels=int(g.n.sum()),mse=np.mean((p[i]-y)**2),mae=np.mean(abs(p[i]-y))))
R=pd.DataFrame(rows);R.to_csv(O/'region_scores.csv',index=False)
Q=R.groupby('arm').agg(mse=('mse','mean'),mae=('mae','mean'),regions=('region','nunique')).reset_index()
p=R.pivot(index='region',columns='arm',values='mse')
delta=p['physical_filmy']-p['physical']
ii=rng.integers(0,len(delta),(10000,len(delta)))
lo,hi=np.quantile(delta.to_numpy()[ii].mean(1),[.025,.975])
null=Q[Q.arm.str.startswith('physical_placebo')].mse.to_numpy()
score=float(Q.loc[Q.arm.eq('physical_filmy'),'mse'].iloc[0])
decision=dict(product_modified=False,regions=len(p),groups=len(B),labels=int(B.n.sum()),filmy_taxa=len(F),actual_delta_vs_physical=float(delta.mean()),region_bootstrap_ci=[float(lo),float(hi)],regions_improved=int((delta<0).sum()),placebo_better=int((null<=score).sum()),placebos=len(null),limits='Retrospective camera-group mean fraction obscured, camera label source used in frequency research; held-region camera coefficients, atlas 20km residual learned outside target blocks, not new camera sites nor 30-year frequency; coarse biological proxy cannot establish causal fog dependence, no actual IRL, no product modification.')
Q.to_csv(O/'aggregate.csv',index=False)
(O/'decision.json').write_text(json.dumps(decision,indent=2))
print(Q[Q.arm.isin(['v12','intercept','physical','physical_filmy'])].to_string(index=False))
print(json.dumps(decision,indent=2))
