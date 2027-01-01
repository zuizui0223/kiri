"""RF56 frozen RF54 recipe applied without external target labels; independent-of-RF54 observations.
All original release cells remain unchanged. External scoring is retrospective and period/endpoint mismatched.
"""
from pathlib import Path
import json, calendar
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path("rf56");O.mkdir(exist_ok=True)
env=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
bio=['fern_filmy','lichen_moisture','lichen_cyan']
nuisance=env+['record_log','dataset_log','matched_log']
CAP=.08;STRENGTHS=np.array([0.,.25,.5,1.])
MODES=['joint','consensus','direction','bio_range','env_range','direction_bio','direction_env']
predictions=[];scores=[];folds=[];status=[];diagnostics=[]
def weights(df):return 1/df.region.map(df.region.value_counts()).to_numpy()
def dist(q,k):return np.hypot(q//10000-k//10000,q%10000-k%10000)*20
def split(V,allowed,region,radius,year=None):
    rm=V.region.eq(region).to_numpy()
    te=allowed&rm
    tr=allowed&~rm
    if year is not None:
        yr=V.year.eq(year).to_numpy();te&=yr;tr&=~yr
    if radius:
        q=V.k.to_numpy()
        tr&=np.min(np.stack([dist(q,k) for k in V.loc[te,'k'].unique()]),axis=0)>2*radius
    return tr,te
def one(V,tr,te,features):
    train=V[tr];w=weights(train);y=(train.y-train.v12).to_numpy()
    Q=V[features].to_numpy(float)
    X=StandardScaler().fit(train[nuisance],sample_weight=w).transform(V[nuisance])
    m=Ridge(alpha=3).fit(X[tr],Q[tr],sample_weight=w)
    Q=Q-m.predict(X)
    Q=StandardScaler().fit(Q[tr],sample_weight=w).transform(Q)
    for i,col in enumerate(features):
        if col.startswith('lichen_'):
            n=V.matched_species.to_numpy();Q[:,i]*=n/(n+5)
    mod=Ridge(alpha=2,fit_intercept=False).fit(Q[tr],y,sample_weight=w)
    return np.clip(mod.predict(Q[te]),-CAP,CAP)
def overshoot(V,tr,te,cols):
    # normalized distance outside marginal range of training environments/traits;
    # zero within all ranges, monotonically decreases beyond them.
    x=StandardScaler().fit(V.loc[tr,cols],sample_weight=weights(V[tr])).transform(V[cols])
    low=x[tr].min(0);high=x[tr].max(0)
    excess=np.maximum(np.maximum(low-x[te],x[te]-high),0.)
    return excess.max(1)
def corrections(V,tr,te):
    raw=one(V,tr,te,bio)
    f=one(V,tr,te,bio[:1]);l=one(V,tr,te,bio[1:])
    consensus=np.where(f*l>0,(f+l)/2,0.)
    T=V[tr].copy();T['err']=T.y-T.v12
    regional=T.groupby('region').err.mean().to_numpy()
    lo=max(-CAP,min(0.,float(regional.min())));hi=min(CAP,max(0.,float(regional.max())))
    # zero is always permitted; correction outside observed regional bias direction/range is not.
    dr=np.clip(raw,lo,hi)
    db=overshoot(V,tr,te,bio);de=overshoot(V,tr,te,env)
    fb=np.exp(-.5*db**2);fe=np.exp(-.5*de**2)
    P=dict(joint=raw,consensus=consensus,direction=dr,bio_range=raw*fb,env_range=raw*fe,direction_bio=dr*fb,direction_env=dr*fe)
    return P,dict(train_min_residual=lo,train_max_residual=hi,bio_overshoot=db,env_overshoot=de,bio_factor=fb,env_factor=fe,raw_delta=raw,direction_delta=dr,fern_delta=f,lichen_delta=l)
def inner_strength(V,outer_train,radius):
    regs=sorted(V.loc[outer_train,'region'].unique())
    loss={a:[] for a in MODES}
    if len(regs)<3:return {a:0. for a in MODES},'insufficient inner regions'
    for reg in regs:
        tr,te=split(V,outer_train,reg,radius)
        if V.loc[tr,'region'].nunique()<2:return {a:0. for a in MODES},'insufficient inner regions after buffer'
        P,_=corrections(V,tr,te);v=V.loc[te,'v12'].to_numpy();y=V.loc[te,'y'].to_numpy()
        for a in MODES:loss[a].append([np.mean(abs(np.clip(v+s*P[a],0,1)-y)) for s in STRENGTHS])
    result={}
    for a in MODES:
        x=np.mean(loss[a],axis=0);result[a]=float(STRENGTHS[np.flatnonzero(x<=x.min()+1e-12)[0]])
    return result,'inner held-region MAE'
def phot(s):
    s=str(s).strip().lower()
    if s in ('ch','tr'):return 0.
    if s in ('cy.h','cy.c'):return 1.
    if 'cyanobacteria' in s and 'green algae' in s:return np.nan
    if 'cyanobacteria' in s:return 1.
    if 'green algae' in s or s=='trentepohlia':return 0.
    return np.nan
def traits(T):
    T=T[T.accepted_name.notna()].copy()
    T['moisture']=(6-(T.aridity_min+T.aridity_max)/2).where(T.aridity_min.between(1,5)&T.aridity_max.between(1,5)&(T.aridity_min<=T.aridity_max))
    T['cyan']=T.photobiont.map(phot)
    T['epiphyte']=T.substrata.map(lambda s:float('epiphytic' in str(s).lower()) if pd.notna(s) and str(s).strip() else np.nan)
    for t in ['fruticose','foliose']:
        T[t]=T.growth_form.map(lambda s,t=t:float(t in str(s).lower()) if pd.notna(s) and str(s).strip() else np.nan)
    return T.dropna(subset=['moisture','cyan','epiphyte','fruticose','foliose'])
B=pd.read_csv('rf48/predictions.csv')
G=pd.read_csv('prep/grids.csv')
B=B.merge(G[['k']+env],on='k',validate='m:1')
B['fern_filmy']=B.filmy
W=pd.read_csv('rf50/coverage.csv')
W=W[W.panel.eq('known_40km_min3')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).dropna(subset=['lichen_moisture','lichen_cyan']).copy()
for x,y in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[x]=np.log1p(W[y])
B=B.merge(W[['region','k','matched_species','lichen_moisture','lichen_cyan','record_log','dataset_log','matched_log']],on=['region','k'],validate='m:1')
assert len(B)==213 and B.n.sum()==30635 and B.region.nunique()==5
C=pd.read_csv('rf55/catalog.csv')
A=traits(pd.read_csv('rf55/trait_table.csv'))
assert not A.species.duplicated().any()
K=pd.read_csv('rf55/lichen_counts.csv').merge(A[['species','accepted_name','moisture','cyan']],on='species',validate='m:1').drop_duplicates(['k','accepted_name'])
K=K.groupby('k').agg(matched_species=('accepted_name','size'),lichen_moisture=('moisture','mean'),lichen_cyan=('cyan','mean')).reset_index()
C=C.merge(K,on='k',how='left',validate='m:1').merge(pd.read_csv('rf55/lichen_effort.csv'),on='k',how='left',validate='m:1')
for x,y in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:C[x]=np.log1p(C[y])
ARMS=['v12','direction_nested','joint_nested','consensus_nested']
for a in ARMS:C[a+'_delta']=0.
C['supported']=False;C['train_regions']=0;C['reason']=''
for i,row in C.iterrows():
    if not row.observed_groups:reason='no qualifying observations'
    elif not row.eligible_geometry:reason='geometry/atlas/method unsupported'
    elif pd.isna(row.matched_species) or row.matched_species<3:reason='fewer than 3 exact complete-case lichen species'
    elif not np.isfinite(row[bio+nuisance].to_numpy(float)).all():reason='missing features'
    else:
        target=row.to_dict();target.update(region=row.site,y=np.nan,v12=np.nan)
        V=pd.concat([B,pd.DataFrame([target])],ignore_index=True)
        tr,te=split(V,np.ones(len(V),bool),row.site,40)
        assert te.sum()==1 and not V.loc[tr,'site'].eq(row.site).any() and V.loc[te,'y'].isna().all()
        nr=V.loc[tr,'region'].nunique();C.loc[i,'train_regions']=nr
        if nr<3:reason='fewer than 3 geographically independent training regions'
        else:
            D,diag=corrections(V,tr,te);strength,reason=inner_strength(V,tr,40)
            C.loc[i,'supported']=True
            for arm in ARMS[1:]:
                a=arm.removesuffix('_nested')
                C.loc[i,arm+'_delta']=float(D[a][0]*strength[a]);C.loc[i,arm+'_strength']=strength[a]
            for k,v in diag.items():C.loc[i,k]=float(np.asarray(v).ravel()[0])
    C.loc[i,'reason']=reason
C.to_csv(O/'frozen_offsets.csv',index=False)
# Read external labels only after all offsets are determined and recorded.
Y=pd.read_csv('rf55/observations.csv').merge(C,on=['site','source'],validate='m:1')
Y=Y[Y.raster_valid&Y.height_ok].copy()
rows=[]
for r in Y.itertuples():
    if pd.isna(r.month):months=list(range(3*int(r.quarter)-2,3*int(r.quarter)+1))
    else:months=[int(r.month)]
    w=np.array([calendar.monthrange(int(r.year),m)[1] for m in months]);base=np.array([getattr(r,'m'+str(m)) for m in months])
    for a in ARMS:
        pred=float(np.average(np.clip(base+getattr(r,a+'_delta'),0,1),weights=w))
        rows.append(dict(site=r.site,name=r.name,source=r.source,endpoint=r.endpoint,year=r.year,month=r.month,quarter=r.quarter,n=r.n,observed=r.observed,arm=a,pred=pred,supported=r.supported,delta=getattr(r,a+'_delta')))
R=pd.DataFrame(rows);R['abs_error']=abs(R.pred-R.observed);R['sq_error']=(R.pred-R.observed)**2;R['bias']=R.pred-R.observed
R.to_csv(O/'predictions.csv',index=False)
S=R.groupby(['source','endpoint','site','name','supported','arm']).agg(mae=('abs_error','mean'),mse=('sq_error','mean'),bias=('bias','mean'),groups=('observed','size'),observed=('observed','mean'),pred=('pred','mean'),delta=('delta','first')).reset_index()
S.to_csv(O/'site_scores.csv',index=False)
Q=[]
for panel,X in [('all_raster_height_supported',S),('biological_support',S[S.supported])]:
    z=X.groupby(['source','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','nunique'),groups=('groups','sum')).reset_index()
    z['panel']=panel;Q.append(z)
M=pd.concat(Q,ignore_index=True);M.to_csv(O/'source_scores.csv',index=False)
J=dict(product_modified=False,frozen_method='RF54 direction_nested (no target labels in offsets)',training_sites=sorted(B.region.unique()),training_groups=len(B),training_labels=int(B.n.sum()),observed_sites=int(C.observed_groups.gt(0).sum()),scored_sites=int(S.site.nunique()),biological_support_sites=int(C.supported.sum()),adjusted_sites=int((C.direction_nested_delta.abs()>1e-12).sum()),scores=M[M.arm.isin(['v12','direction_nested'])].to_dict('records'),limits='NOAA visibility <1 km is not fog-only; 2025 partial year Jan-Aug compared to 1991–2020 monthly all-hour normals; historical point values digitized (not previously unused by the entire Kiri project); station pixel DEM error up to 150m; no external observations used for fitting offsets; insufficient independent validation for product promotion even if errors improve.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
