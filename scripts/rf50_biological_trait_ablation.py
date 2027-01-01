"""RF50 fixed trait ablations, held-camera-region frequency transfer.
No raster update; known-precision 40km primary, other supports exploratory.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf50');O.mkdir(exist_ok=True);rng=np.random.default_rng(50)
B=pd.read_csv('rf48/predictions.csv')
A=pd.read_csv('camera/predictions.csv.gz')
G=pd.read_csv('prep/grids.csv')
keys=['region','site','cam','h','hr','k']
camera_keys=keys[:-1]
assert not B.duplicated(camera_keys).any()
C=A.groupby(camera_keys).agg(raw_n=('seen','size'),raw_y=('seen','mean'),z_native=('z_native','mean'),cloud=('cloud_score','mean'),vpd=('vpd','mean'),rain=('sample_rain','mean'),temp=('temp','mean')).reset_index()
physical=['v12','z_native','cloud','vpd','rain','temp']
env=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
B=B.merge(C,on=camera_keys,validate='1:1').merge(G[['k']+env],on='k',validate='m:1')
assert len(B)==333 and B.region.nunique()==9 and B.n.sum()==48803
assert B.n.eq(B.raw_n).all() and np.allclose(B.y,B.raw_y)
# Same atlas presence trait-residual construction as RF44, for other fern traits.
F=pd.read_csv('prep/traits.csv',index_col=0)
P=pd.read_csv('source/japan_ferns_comm_full.csv').set_index('grids').loc[G.grids,F.index].to_numpy(float)
cov=['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','annual','dry_annual','warm_minus_cold','warm_night_minus_day']
ferntraits=['filmy','coriaceous','evergreen','long_creeping','high_dissection']
fernraw=F[ferntraits].to_numpy()
assert np.isfinite(fernraw).all()
Y=np.log((P@fernraw+.5)/(P.sum(1)[:,None]-P@fernraw+.5))
Z=np.zeros_like(Y)
for block in G.block.unique():
    tr=G.block.ne(block).to_numpy();te=~tr
    scale=StandardScaler().fit(G.loc[tr,cov]);xx=scale.transform(G[cov]);m=Ridge(alpha=20).fit(xx[tr],Y[tr])
    err=Y[tr]-m.predict(xx[tr]);Z[te]=np.clip((Y[te]-m.predict(xx[te]))/np.maximum(err.std(0),.1),-3,3)
Z=pd.DataFrame(Z,columns=['fern_'+t for t in ferntraits]);Z['k']=G.k
B=B.merge(Z,on='k',validate='m:1')
assert np.allclose(B.fern_filmy,B.filmy,atol=1e-7)
Fcols=['fern_'+t for t in ferntraits]
# Actual RF47 API uses descriptions, not abbreviated codes.
T=pd.read_csv('rf49/italic_augmented_traits.csv')
T=T[T.accepted_name.notna()].copy()
def phot(s):
    s=str(s).strip().lower()
    if s in ('ch','tr'):return 0.
    if s in ('cy.h','cy.c'):return 1.
    if 'cyanobacteria' in s and 'green algae' in s:return np.nan
    if 'cyanobacteria' in s:return 1.
    if 'green algae' in s or s=='trentepohlia':return 0.
    return np.nan
def trent(s):
    s=str(s).strip().lower()
    if 'other than trentepohlia' in s:return 0. if 'cyanobacteria' not in s else np.nan
    if s=='tr' or s=='trentepohlia' or ('trentepohlia' in s and 'cyanobacteria' not in s):return 1.
    if s in ('ch','cy.h','cy.c') or 'cyanobacteria' in s:return 0.
    return np.nan
T['moisture']=(6-(T.aridity_min+T.aridity_max)/2).where(T.aridity_min.between(1,5)&T.aridity_max.between(1,5)&(T.aridity_min<=T.aridity_max))
T['cyan']=T.photobiont.map(phot);T['trent']=T.photobiont.map(trent)
T['epiphyte']=T.substrata.map(lambda s:float('epiphytic' in str(s).lower()) if pd.notna(s) and str(s).strip() else np.nan)
for t in ['fruticose','foliose']:
    T[t]=T.growth_form.map(lambda s,t=t:float(t in str(s).lower()) if pd.notna(s) and str(s).strip() else np.nan)
L=['moisture','cyan','epiphyte','fruticose','foliose']
# Trentepohlia retained as separate readout; no fit unless >=2 distinct panels with positives.
D=pd.read_csv('rf49/camera_neighborhood_species.csv')
E=pd.read_csv('rf49/camera_neighborhood_effort.csv')
D=D.merge(T[['species','accepted_name']+L+['trent']],on='species',how='inner',validate='m:1')
coverage=[];folds=[];scores=[];predrows=[];coefs=[];comp=[]
def dist(a,b):
    return np.hypot(a//10000-b//10000,a%10000-b%10000)*20
def run(panel,V,arms,radius,comparisons):
    V=V.reset_index(drop=True);regions=sorted(V.region.unique())
    if len(regions)<4:return False,'fewer than four supported regions'
    # Geographic exclusion of overlapping coarse neighborhoods, in addition to leave-region-out.
    sels={}
    for reg in regions:
        te=V.region.eq(reg).to_numpy();tr=~te
        if radius:
            q=V.k.to_numpy();tr&=np.min(np.stack([dist(q,i) for i in V.loc[te,'k'].unique()]),axis=0)>2*radius
        if V.loc[tr,'region'].nunique()<3:return False,'fewer than three nonoverlapping training regions in '+reg
        sels[reg]=(tr,te)
    preds={a:np.full(len(V),np.nan) for a in arms}
    for reg,(tr,te) in sels.items():
        train=V[tr];w=1/train.region.map(train.region.value_counts()).to_numpy();target=train.y-train.v12
        folds.append(dict(panel=panel,held_region=reg,train_regions=int(train.region.nunique()),train_groups=len(train),test_groups=int(te.sum())))
        for arm,cols in arms.items():
            if arm=='v12':preds[arm][te]=V.loc[te,'v12'];continue
            scale=StandardScaler().fit(train[cols],sample_weight=w);xx=scale.transform(V[cols])
            # reliability shrink only for lichen trait deviations; effort stays explicit
            for i,col in enumerate(cols):
                if col.startswith('lichen_'):xx[:,i]*=V['matched_species'].to_numpy()/(V['matched_species'].to_numpy()+5)
            model=Ridge(alpha=3).fit(xx[tr],target,sample_weight=w)
            preds[arm][te]=np.clip(V.loc[te,'v12']+model.predict(xx[te]),0,1)
            for c,v in zip(cols,model.coef_):
                if c.startswith(('fern_','lichen_')):coefs.append(dict(panel=panel,held_region=reg,arm=arm,feature=c,coef=float(v)))
    for arm,p in preds.items():
        assert np.isfinite(p).all()
        for reg,g in V.groupby('region'):
            e=p[g.index]-g.y.to_numpy()
            scores.append(dict(panel=panel,arm=arm,region=reg,groups=len(g),labels=int(g.n.sum()),mae=float(np.mean(abs(e))),mse=float(np.mean(e**2))))
        z=V[keys+['n','y','v12']].copy();z['panel']=panel;z['arm']=arm;z['pred']=p;predrows.append(z)
    R=pd.DataFrame([s for s in scores if s['panel']==panel])
    for arm,ref in comparisons:
        for metric in ['mae','mse']:
            q=R.pivot(index='region',columns='arm',values=metric);d=(q[arm]-q[ref]).dropna().to_numpy()
            ci=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975])
            comp.append(dict(panel=panel,arm=arm,reference=ref,metric=metric,regions=len(d),delta=float(d.mean()),ci025=float(ci[0]),ci975=float(ci[1]),regions_improved=int((d<0).sum())))
    return True,'evaluated'
# Exact same 9-region baseline, then fern traits individually; not new camera observations.
arms={'v12':None,'physical':physical,'physical_fern_all':physical+Fcols}
for f in Fcols:arms['physical_'+f]=physical+[f]
run('fern_all9',B,arms,0,[(a,'physical') for a in arms if a.startswith('physical_')]+[('physical_fern_all','v12'),('physical_fern_filmy','v12')])
status=[]
for tier,radius,minimum in [('known',40,3),('known',20,3),('known',60,3),('known',40,1),('known_plus_unknown',40,3),('known_plus_unknown',60,3)]:
    panel=f'{tier}_{radius}km_min{minimum}'
    W=D[D.tier.eq(tier)&D.radius_km.eq(radius)].copy()
    # complete case across the lichen traits; synonyms count once per neighborhood.
    W=W.dropna(subset=L).drop_duplicates(['region','k','accepted_name'])
    group=W.groupby(['region','k']);Q=group[L+['trent']].mean().add_prefix('lichen_').reset_index()
    Q=Q.merge(group.size().rename('matched_species').reset_index(),on=['region','k'])
    Q=Q[Q.matched_species>=minimum]
    H=E[E.tier.eq(tier)&E.radius_km.eq(radius)].merge(Q,on=['region','k'],validate='1:1')
    H['record_log']=np.log1p(H.records);H['dataset_log']=np.log1p(H.datasets)
    H['matched_log']=np.log1p(H.matched_species);H['matched_fraction']=H.matched_species/H.species.clip(lower=1)
    V=B.merge(H,on=['region','k'],validate='m:1')
    for _,r in H.iterrows():coverage.append(dict(panel=panel,region=r.region,k=int(r.k),matched_species=int(r.matched_species),records=int(r.records),datasets=int(r.datasets),unknown_records=int(r.unknown_records),**{c:r['lichen_'+c] for c in L+['trent']}))
    base=physical+env+['record_log','dataset_log','matched_log','matched_fraction']
    Lcols=['lichen_'+t for t in L]
    # All main effects on identical support; Trentepohlia separate only if enough positive regions.
    if V.loc[V.lichen_trent.fillna(0)>0,'region'].nunique()>=2 and V.lichen_trent.notna().all():Lcols+=['lichen_trent']
    arms={'v12':None,'physical':physical,'effort_environment':base,'fern_filmy':base+['fern_filmy'],'fern_all':base+Fcols,'lichen_all':base+Lcols,'joint':base+['fern_filmy']+Lcols,'joint_allfern':base+Fcols+Lcols}
    for l in Lcols:
        arms[l]=base+[l];arms['fern_plus_'+l]=base+['fern_filmy',l];arms['joint_drop_'+l]=[c for c in arms['joint'] if c!=l]
    tests=[('fern_filmy','effort_environment'),('fern_all','effort_environment'),('lichen_all','effort_environment'),('joint','fern_filmy'),('joint','lichen_all'),('joint','v12'),('joint_allfern','fern_all'),('joint_allfern','v12')]
    for l in Lcols:tests += [(l,'effort_environment'),('fern_plus_'+l,'fern_filmy'),('joint','joint_drop_'+l)]
    ok,why=run(panel,V,arms,radius,tests)
    status.append(dict(panel=panel,primary=panel=='known_40km_min3',regions=int(V.region.nunique()),groups=len(V),labels=int(V.n.sum()),evaluated=ok,reason=why))
pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
pd.DataFrame(status).to_csv(O/'panel_status.csv',index=False)
pd.DataFrame(folds).to_csv(O/'folds.csv',index=False)
pd.DataFrame(coefs).to_csv(O/'coefficients.csv',index=False)
pd.DataFrame(comp).to_csv(O/'paired_comparisons.csv',index=False)
pd.concat(predrows,ignore_index=True).to_csv(O/'predictions.csv.gz',index=False,compression='gzip')
R=pd.DataFrame(scores);R.to_csv(O/'region_scores.csv',index=False)
M=R.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),regions=('region','nunique')).reset_index()
M.to_csv(O/'macro_scores.csv',index=False)
primary=M[M.panel.eq('known_40km_min3')]
result=dict(product_modified=False,panels=status,fern_scores=M[M.panel.eq('fern_all9')].to_dict('records'),primary_scores=primary.to_dict('records'),primary_comparisons=[c for c in comp if c['panel']=='known_40km_min3' and c['metric']=='mae'],limitations='Fixed retrospective camera panel, held-region coefficients and nonoverlapping neighborhood training; not new cameras, not long-term observed climatology. Trait proxy from Italy; coarse neighborhood composition, no local 500m inference. Unknown coordinate precision separate, no causal interpretation or product adoption; comparisons exploratory and small region N.')
(O/'decision.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
