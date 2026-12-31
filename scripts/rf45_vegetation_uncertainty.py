"""RF45: independent generalized vegetation survey, uncertainty integration.
Neither reveal locations nor treat generalized positions as 500-m truth.
"""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd,geopandas as gp
from pyproj import Geod,Transformer
from shapely.geometry import Polygon,box
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.special import expit
from scipy.stats import spearmanr
from rf43_national_vegetation_survey import query,SOURCES
from rf41a4_independent_fern_source import get
from rf40a_fog_opportunity import make_features
O=Path('rf45');O.mkdir(exist_ok=True)
rng=np.random.default_rng(45)
G=make_features()['combined']
T0=pd.read_csv('prep/traits.csv',index_col=0)
grid=pd.read_csv('prep/grids.csv')
assert np.array_equal(G.k,grid.k)
S=gp.read_file('source/japan_ferns_shape_full.gpkg')
tf=Transformer.from_crs(4326,S.crs,always_xy=True);geod=Geod(ellps='WGS84')
def sp(t):return '_'.join(t.split('_')[:2])
T0['species']=[sp(x) for x in T0.index]
T=T0.groupby('species').filmy.agg(['min','max'])
T=T[T['min']==T['max']];names=T.index.to_numpy();traits=T['min'].to_numpy()
C0=pd.read_csv('source/japan_ferns_comm_full.csv').set_index('grids').loc[grid.grids,T0.index]
C=C0.T.groupby(T0.species).max().T[names].to_numpy(float)
assert C.shape==(len(G),len(T))
F=np.flatnonzero(traits==1);H=np.flatnonzero(np.char.startswith(names.astype(str),'Hymenophyllum_'));N=np.flatnonzero(traits==0)
# Placebos matched by atlas occupancy, fixed before historical validation.
freq=C.sum(0);R=[]
for i in range(99):
    picked=[]
    for j in F:
        pool=np.array([k for k in N if k not in picked])
        near=pool[np.argsort(abs(np.log1p(freq[pool])-np.log1p(freq[j])))[:20]]
        picked.append(int(rng.choice(near)))
    R.append(picked)
sets=[F,H,*R];labels=['filmy','Hymenophyllum',*[f'placebo_{i:02}' for i in range(99)]]
def response(c):
    n=c.sum(1);k=np.stack([c[:,s].sum(1) for s in sets],axis=1)
    return np.log((k+.5)/(n[:,None]-k+.5)),k,n
Y,K,nn=response(C)
# Raw locations used only in memory; strictly regional output.
match=get('species/match',{'name':'Polypodiopsida','rank':'CLASS'})
assert match['rank']=='CLASS' and match['matchType']=='EXACT'
A,audit=query('vegetation_common',dict(taxonKey=match['usageKey'],country='JP',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='DETECTED',datasetKey=SOURCES['vegetation_common'],coordinateUncertaintyInMeters='0,15000'))
for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters']:A[c]=pd.to_numeric(A[c],errors='coerce')
alias=A.acceptedScientificName.fillna(A.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
A['species']=A.species.fillna(alias.where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))).str.strip().str.replace(' ','_',regex=False)
A=A[A.occurrenceStatus.isin(['DETECTED','PRESENT'])&A.datasetKey.eq(SOURCES['vegetation_common'])&A.decimalLatitude.between(24,46)&A.decimalLongitude.between(122,146)&A.coordinateUncertaintyInMeters.between(0,15000)&A.species.notna()].copy()
A['match']=A.species.isin(names)
A['hym']=A.species.str.startswith('Hymenophyllum_')
A['family']=A.species.str.split('_').str[0].isin(['Hymenophyllum','Crepidomanes','Vandenboschia','Didymoglossum','Abrodictyum','Trichomanes','Cephalomanes','Callistopteris'])
A.groupby(A.coordinateUncertaintyInMeters.astype(int)//1000).agg(records=('key','size'),matched=('match','sum'),family=('family','sum'),hym=('hym','sum')).rename_axis('radius_km_floor').to_csv(O/'uncertainty_audit.csv')
idx={t:i for i,t in enumerate(names)}
boxes=[box(x-10000,y-10000,x+10000,y+10000) for x,y in zip(grid.x,grid.y)]
xx=grid.x.to_numpy();yy=grid.y.to_numpy();blocks=grid.block.to_numpy()
az=np.arange(0,360,5)
weights=[];presence=[];meta=[];rawmeshes=0;geoeligible=0
for (lat,lon),d in A.groupby(['decimalLatitude','decimalLongitude']):
    rawmeshes+=1
    # Widest declared uncertainty at a generalized coordinate: no precision recovery.
    radius=max(1.,d.coordinateUncertaintyInMeters.max())
    lo,la,_=geod.fwd(np.full(len(az),lon),np.full(len(az),lat),az,np.full(len(az),radius))
    x,y=tf.transform(lo,la);poly=Polygon(zip(x,y))
    xmin,ymin,xmax,ymax=poly.bounds
    near=np.flatnonzero((xx+10000>xmin)&(xx-10000<xmax)&(yy+10000>ymin)&(yy-10000<ymax))
    v=np.zeros(len(G))
    for j in near:v[j]=poly.intersection(boxes[j]).area/poly.area
    coverage=v.sum()
    if coverage<.5:continue
    hit=np.flatnonzero(v>1e-12)
    if len(set(blocks[hit]))!=1:continue
    geoeligible+=1
    p=np.zeros(len(T))
    for t in d.loc[d.match,'species'].unique():p[idx[t]]=1
    if p.sum()<3:continue
    weights.append(v/coverage);presence.append(p)
    meta.append(dict(mesh=len(meta),block=blocks[hit][0],coverage=coverage,radius_km=radius/1000,records=len(d),species=int(p.sum()),hym=int(p[H].sum()),filmy=int(p[F].sum())))
M=pd.DataFrame(meta);M.to_csv(O/'mesh_support.csv',index=False)
summary=dict(product_modified=False,source_doi='10.15468/nuj587',api_records=audit['api_count'],retrieved=audit['retrieved'],valid_records=len(A),hym_records=int(A.hym.sum()),family_records=int(A.family.sum()),matched_records=int(A.match.sum()),generalized_coordinate_groups=rawmeshes,geometry_eligible=geoeligible,eligible_meshes=len(M),atlas_species=len(T),atlas_filmy_species=len(F),atlas_hym_species=len(H))
if M.empty or M.block.nunique()<3:
    (O/'decision.json').write_text(json.dumps(summary,indent=2));sys.exit(0)
W=np.stack(weights);P=np.stack(presence);V,Vk,Vn=response(P)
summary.update(blocks=int(M.block.nunique()),mesh_hym_taxa=int((P[:,H].sum(0)>0).sum()),mesh_filmy_taxa=int((P[:,F].sum(0)>0).sum()),meshes_with_hym=int((Vk[:,1]>0).sum()),meshes_with_filmy=int((Vk[:,0]>0).sum()))
base=['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','rain_frac','vpd_mean','sw_mean','temp_mean','rain_wetlight','rain_dry48']
fog=['annual','warm_minus_cold','dry_annual','warm_night_minus_day']
arms={'weather':base,'fog':base+fog,'ordered':base+fog+['actual_drygain','actual_drygain_tail'],'shuffle':base+fog+['shuffle_drygain','shuffle_drygain_tail']}
pred={};resid=np.zeros_like(V)
for mode in ['atlas_transfer','survey_holdout']:
    for arm,cols in arms.items():
        X=G[cols].to_numpy();U=W@X;pred[mode,arm]=np.full_like(V,np.nan)
        for b in M.block.unique():
            te=M.block.eq(b).to_numpy()
            if mode=='atlas_transfer':tr=blocks!=b;trX=X[tr];trY=Y[tr]
            else:tr=~te;trX=U[tr];trY=V[tr]
            sx=StandardScaler().fit(trX);m=Ridge(alpha=20).fit(sx.transform(trX),trY)
            pred[mode,arm][te]=m.predict(sx.transform(U[te]))
            if mode=='survey_holdout' and arm=='fog':
                sd=np.maximum((trY-m.predict(sx.transform(trX))).std(0),.1)
                resid[te]=np.clip((V[te]-pred[mode,arm][te])/sd,-3,3)
rows=[]
for (mode,arm),pr in pred.items():
    assert np.isfinite(pr).all()
    for j,label in enumerate(labels):
        p=expit(pr[:,j]);p=np.clip(p,1e-8,1-1e-8);y=Vk[:,j]/Vn
        # Absolute log loss and within-block centered log-odds MSE;
        # each block has equal weight, blocks with >=2 meshes for centered metric.
        B=pd.DataFrame({'b':M.block,'loss':-(y*np.log(p)+(1-y)*np.log1p(-p)),'y':V[:,j],'pred':pr[:,j]})
        e=[];rho=[]
        for _,d in B.groupby('b'):
            if len(d)>=2:
                e.append(np.mean(((d.y-d.y.mean())-(d.pred-d.pred.mean()))**2))
                if d.y.nunique()>1 and d.pred.nunique()>1:rho.append(spearmanr(d.y,d.pred).statistic)
        rows.append(dict(mode=mode,arm=arm,trait=label,logloss=B.groupby('b').loss.mean().mean(),centered_mse=np.mean(e) if e else np.nan,mean_rank=np.mean(rho) if rho else np.nan,rank_blocks=len(rho)))
pd.DataFrame(rows).to_csv(O/'biological_scores.csv',index=False)
# Grid-level residual is a conservative weighted coarse ecological signal,
# not an estimate of exact source localities.
support=W.sum(0);Z=np.divide(W.T@resid,support[:,None],out=np.zeros((len(G),len(labels))),where=support[:,None]>0)
A=pd.read_csv('camera/predictions.csv.gz')
x,y=tf.transform(A.lon,A.lat);b=S.geometry.bounds
A['k']=np.floor((x-b.minx.min())/20000).astype(int)*10000+np.floor((y-b.miny.min())/20000).astype(int)
A['covered']=A.k.isin(grid.k[support>=1.])
A.groupby('region').agg(rows=('seen','size'),covered=('covered','sum')).to_csv(O/'camera_coverage.csv')
A=A[A.covered]
B=A.groupby(['region','site','cam','h','hr','k']).agg(n=('seen','size'),y=('seen','mean'),v12=('v12','mean'),z_native=('z_native','mean'),cloud=('cloud_score','mean'),vpd=('vpd','mean'),rain=('sample_rain','mean'),temp=('temp','mean')).reset_index()
B=B[B.n>=10].reset_index(drop=True)
summary.update(camera_regions=int(B.region.nunique()),camera_groups=len(B),camera_labels=int(B.n.sum()))
if B.region.nunique()>=5:
    Q=pd.DataFrame(Z,columns=labels);Q['k']=grid.k
    B=B.merge(Q,on='k',validate='m:1')
    physical=['v12','z_native','cloud','vpd','rain','temp']
    camera={'v12':B.v12.to_numpy(),'physical':np.full(len(B),np.nan),**{k:np.full(len(B),np.nan) for k in labels}}
    for reg in B.region.unique():
        tr=B.region.ne(reg).to_numpy();te=~tr
        w=1/B.loc[tr,'region'].map(B.loc[tr,'region'].value_counts()).to_numpy()
        X=StandardScaler().fit(B.loc[tr,physical],sample_weight=w).transform(B[physical])
        res=B.y.to_numpy()-B.v12.to_numpy()
        m=Ridge(alpha=3).fit(X[tr],res[tr],sample_weight=w)
        camera['physical'][te]=np.clip(B.v12[te]+m.predict(X[te]),0,1)
        for k in labels:
            z=B[k].to_numpy()[:,None];z=StandardScaler().fit(z[tr],sample_weight=w).transform(z)
            m=Ridge(alpha=3).fit(np.c_[X[tr],z[tr]],res[tr],sample_weight=w)
            camera[k][te]=np.clip(B.v12[te]+m.predict(np.c_[X[te],z[te]]),0,1)
    out=[]
    for reg,g in B.groupby('region'):
        for k,p in camera.items():
            out.append(dict(region=reg,arm=k,mse=np.mean((p[g.index]-g.y)**2),mae=np.mean(abs(p[g.index]-g.y))))
    R=pd.DataFrame(out);R.to_csv(O/'camera_region_scores.csv',index=False)
    Q=R.groupby('arm')[['mse','mae']].mean();Q.to_csv(O/'camera_scores.csv')
    summary['camera_filmy_vs_physical_mse']=float(Q.loc['filmy','mse']-Q.loc['physical','mse'])
    summary['camera_placebo_as_good']=int((Q.loc[Q.index.str.startswith('placebo_'),'mse']<=Q.loc['filmy','mse']).sum())
summary['limits']='Published coordinates generalized; geodesic uncertainty disks, equal area weights in atlas support, >=50% support and single 100km block; aggregate species presence richness not absence or physiological fog dependence; source 1957–88 vs climatological predictors, weather from 2018/19. No local correction, no reconstructed locations. Camera only held-out regions of existing labels.'
(O/'decision.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
