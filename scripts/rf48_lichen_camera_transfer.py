"""RF48: held-region camera transfer using documented ecological lichen traits.
No pseudo-absence, no fog label derived from organisms. Exploratory only.
"""
from pathlib import Path
import json,re
import numpy as np,pandas as pd,geopandas as gp
from pyproj import Transformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf48');O.mkdir(exist_ok=True)
rng=np.random.default_rng(48)
G=pd.read_csv('prep/grids.csv')
X=pd.read_csv('occ/regional_species_counts.csv')
E=pd.read_csv('occ/regional_effort.csv').groupby('k').agg(records=('size','sum'),datasets=('datasetKey','nunique'))
T=pd.read_csv('traits/italic_species_traits.csv')
X=X.merge(T,on='species',validate='m:1')
# Synonymous species with the same accepted name count only once in a grid.
X=X[X.accepted_name.notna()].drop_duplicates(['k','accepted_name']).copy()
a=X.aridity_min;b=X.aridity_max
X['moisture']=(6-(a+b)/2).where(a.between(1,5)&b.between(1,5)&(a<=b))
# Accept only documented exact photobiont codes (including one-item JSON lists).
def photo(v):
    if pd.isna(v):return None
    if isinstance(v,str):
        s=v.strip()
        try:
            val=json.loads(s)
            if isinstance(val,list) and len(val)==1:s=str(val[0])
            elif isinstance(val,str):s=val
        except ValueError:pass
        return s if s in ('Ch','Tr','Cy.h','Cy.c') else None
    return None
X['photo']=X.photobiont.map(photo)
X['cyan']=X.photo.map({'Ch':0.,'Tr':0.,'Cy.h':1.,'Cy.c':1.})
X['trent']=X.photo.map({'Ch':0.,'Tr':1.,'Cy.h':0.,'Cy.c':0.})
G=G.merge(E,left_on='k',right_index=True,how='left')
G[['records','datasets']]=G[['records','datasets']].fillna(0)
G['record_log']=np.log1p(G.records)
G['datasets_log']=np.log1p(G.datasets)
base=['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','record_log','datasets_log']
fog=['annual','dry_annual','warm_minus_cold','warm_night_minus_day']
G=G.reset_index(drop=True)
regional=[];stats=[];features=[]
for trait in ['moisture','cyan','trent']:
    A=X.dropna(subset=[trait]).copy()
    tab=A.groupby('k')[trait].agg(['mean','size']).rename(columns={'mean':trait,'size':trait+'_n'})
    M=G.merge(tab,left_on='k',right_index=True,how='left')
    M[trait+'_n']=M[trait+'_n'].fillna(0)
    M['available']=M[trait+'_n']>=3
    ok=M.available.to_numpy()
    stats.append(dict(trait=trait,species=int(A.accepted_name.nunique()),available_grids=int(ok.sum()),blocks=int(M.loc[ok,'block'].nunique())))
    # Three species minimum, independent blocks for fitting a biological residual.
    if ok.sum()<20 or M.loc[ok,'block'].nunique()<10:continue
    M[trait+'_z']=0.;M[trait+'_available']=ok.astype(float)
    for block in M.loc[ok,'block'].unique():
        tr=ok&M.block.ne(block).to_numpy();te=ok&M.block.eq(block).to_numpy()
        y=M[trait].to_numpy()
        if tr.sum()<10:raise RuntimeError('insufficient outer training grids')
        preds={}
        for arm,cov in [('environment',base),('environment_v12',base+fog)]:
            s=StandardScaler().fit(M.loc[tr,cov]);xx=s.transform(M[cov])
            m=Ridge(alpha=20).fit(xx[tr],y[tr]);preds[arm]=m.predict(xx)
            regional.append(dict(trait=trait,block=block,arm=arm,grids=int(te.sum()),mse=float(np.mean((y[te]-preds[arm][te])**2)),mae=float(np.mean(abs(y[te]-preds[arm][te])))))
        err=y[tr]-preds['environment_v12'][tr];sd=max(float(np.std(err)),.05)
        # No correction for unsupported grid; reliability shrinkage based on taxa.
        M.loc[te,trait+'_z']=np.clip((y[te]-preds['environment_v12'][te])/sd,-3,3)*M.loc[te,trait+'_n']/(M.loc[te,trait+'_n']+5)
    f=[trait+'_z',trait+'_available']
    G=G.merge(M[['k']+f],on='k',validate='1:1')
    features.append(trait)
pd.DataFrame(stats).to_csv(O/'trait_coverage.csv',index=False)
R=pd.DataFrame(regional)
if len(R):
    R.to_csv(O/'regional_block_scores.csv',index=False)
    R.groupby(['trait','arm'])[['mse','mae']].mean().to_csv(O/'regional_macro.csv')
# Reuse RF44's exact grouped camera panel and fern proxy, plus raw meteorology.
B=pd.read_csv('rf44/predictions.csv')
A=pd.read_csv('camera/predictions.csv.gz')
S=gp.read_file('source/japan_ferns_shape_full.gpkg');b=S.geometry.bounds
tf=Transformer.from_crs(4326,S.crs,always_xy=True);x,y=tf.transform(A.lon,A.lat)
A['k']=np.floor((x-b.minx.min())/20000).astype(int)*10000+np.floor((y-b.miny.min())/20000).astype(int)
keys=['region','site','cam','h','hr','k']
C=A.groupby(keys).agg(z_native=('z_native','mean'),cloud=('cloud_score','mean'),vpd=('vpd','mean'),rain=('sample_rain','mean'),temp=('temp','mean')).reset_index()
cam_cov=['k','record_log','datasets_log']+sum([[f+'_z',f+'_available'] for f in features],[])
B=B.merge(C,on=keys,validate='1:1').merge(G[cam_cov],on='k',validate='m:1')
physical=['v12','z_native','cloud','vpd','rain','temp']
broad=['record_log','datasets_log']
arms={'v12':None,'physical':physical,'physical_fern':physical+['filmy']}
coverage=[]
for trait in features:
    av=trait+'_available';z=trait+'_z'
    coverage.append(dict(trait=trait,regions=int(B.loc[B[av]>0,'region'].nunique()),groups=int((B[av]>0).sum()),labels=int(B.loc[B[av]>0,'n'].sum())))
    if B.loc[B[av]>0,'region'].nunique()<4:continue
    for tag,cols in [('physical',physical),('physical_fern',physical+['filmy'])]:
        arms[tag+'_'+trait+'_effort']=cols+broad+[av]
        arms[tag+'_'+trait]=cols+broad+[av,z]
pd.DataFrame(coverage).to_csv(O/'camera_trait_coverage.csv',index=False)
pred={k:np.full(len(B),np.nan) for k in arms}
pred['v12']=B.v12.to_numpy()
for region in B.region.unique():
    tr=B.region.ne(region).to_numpy();te=~tr
    train=B[tr];test=B[te];w=1/train.region.map(train.region.value_counts()).to_numpy()
    residual=train.y-train.v12
    for arm,cols in arms.items():
        if cols is None:continue
        s=StandardScaler().fit(train[cols],sample_weight=w);xx=s.transform(B[cols])
        m=Ridge(alpha=3).fit(xx[tr],residual,sample_weight=w)
        pred[arm][te]=np.clip(test.v12+m.predict(xx[te]),0,1)
for k,p in pred.items():
    assert np.isfinite(p).all(),k
    B[k+'_prediction']=p
cols=keys+['n','y','v12','filmy']+sum([[f+'_z',f+'_available'] for f in features],[])+[k+'_prediction' for k in pred]
B[cols].to_csv(O/'predictions.csv',index=False)
rows=[]
for arm,p in pred.items():
    for reg,g in B.groupby('region'):
        for panel in ['all',*features]:
            if panel!='all':g2=g[g[panel+'_available']>0]
            else:g2=g
            if len(g2)==0:continue
            err=p[g2.index]-g2.y.to_numpy()
            rows.append(dict(arm=arm,panel=panel,region=reg,groups=len(g2),labels=int(g2.n.sum()),mse=float(np.mean(err**2)),mae=float(np.mean(abs(err)))))
Q=pd.DataFrame(rows);Q.to_csv(O/'camera_region_scores.csv',index=False)
Q.groupby(['panel','arm']).agg(mse=('mse','mean'),mae=('mae','mean'),regions=('region','nunique')).to_csv(O/'camera_macro.csv')
comparisons=[]
for t in features:
    for prefix in ['physical','physical_fern']:
        a=prefix+'_'+t;b=a+'_effort'
        if a not in arms:continue
        for panel in ['all',t]:
            q=Q[Q.panel.eq(panel)].pivot(index='region',columns='arm',values='mse')
            d=(q[a]-q[b]).dropna().to_numpy()
            ci=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975])
            comparisons.append(dict(trait=t,base=prefix,panel=panel,regions=len(d),delta_mse=float(d.mean()),ci025=float(ci[0]),ci975=float(ci[1]),improved=int((d<0).sum())))
pd.DataFrame(comparisons).to_csv(O/'incremental_comparisons.csv',index=False)
decision=dict(product_modified=False,trait_coverage=stats,camera_coverage=coverage,camera_regions=int(B.region.nunique()),camera_groups=len(B),camera_labels=int(B.n.sum()),comparisons=comparisons,limitations='Occurrence-only Italian ecological trait proxy, coarse 20 km support, sparse species. Direct camera labels are retrospective; held-region coefficients, not independent new cameras or 30-year fog. No causal or reinforcement-learning claim; no adoption. No exact record locations published.')
(O/'decision.json').write_text(json.dumps(decision,indent=2))
print(json.dumps(decision,indent=2),flush=True)
