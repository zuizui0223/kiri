"""RF59 exploratory bryophyte coverage extension. The RF57 output is immutable.
Only new-to-RF57 coverage is changed in the primary extension arm. Model built
from original camera groups with spatial buffered held-region folds. No target
labels used for external corrections. BET indicators are ecological proxies,
not measurements of fog, and are calibrated in Europe.
"""
from pathlib import Path
import calendar,json,re,unicodedata
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
O=Path('rf59');O.mkdir(exist_ok=True)
def norm(x):return re.sub('[^a-z0-9]','',str(x).lower())
def binom(x):
    m=re.match(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b',str(x).strip())
    return m.group(1) if m else None
def choose(cols,options):
    for n in options:
        if n in cols:return cols[n]
    raise ValueError(('unrecognized BET column',options,list(cols)))
def binary(s):
    z=s.astype(str).str.lower().str.strip()
    return z.map({'1':1.,'1.0':1.,'0':0.,'0.0':0.,'yes':1.,'no':0.,'true':1.,'false':0.,'x':1.})
def load_traits():
    f=Path('rf58/betdata.txt')
    # BET text has a header; support tab and semicolon variants, preserve
    # exact field names, require verified indicator/substrate columns.
    for enc in ['utf-8-sig','cp1252']:
        try:
            T=pd.read_csv(f,sep=' ',encoding=enc,dtype=str);break
        except UnicodeDecodeError:continue
    cols={norm(c):c for c in T.columns}
    print('BET columns', list(T.columns),flush=True)
    name=choose(cols,['friendlyname','species','speciesname','taxon','taxonname','scientificname','name','taxonnamewithauthor','speciesnamewithauthor'])
    moisture=choose(cols,['indf','indmoisture','moisture','moistureindicatorvalue','ellenbergmoisture','ellenbergf','indicatorvaluemoisture','indf','moistureindicator'])
    bark=choose(cols,['epiphyte','substratebark','subbark','bark','epiphytic','epiphyticbark','substrateepiphytic','substrateepiphyte'])
    U=pd.DataFrame(dict(species=T[name].map(binom),moisture=pd.to_numeric(T[moisture].str.replace(',','.',regex=False),errors='coerce'),epiphyte=binary(T[bark])))
    U=U[U.species.notna()&U.moisture.between(1,12)&U.epiphyte.notna()]
    # If multiple source taxa collapse onto same binomial, require identical values.
    check=U.groupby('species')[['moisture','epiphyte']].nunique()
    U=U[U.species.isin(check.index[check.max(axis=1).le(1)])].drop_duplicates('species')
    assert len(U)>=300,(len(U),name,moisture,bark)
    J=dict(source_rows=len(T),complete_consistent_binomials=len(U),source_columns=dict(name=name,moisture=moisture,bark=bark),source_doi='10.16904/envidat.348')
    (O/'trait_schema.json').write_text(json.dumps(J,indent=2));print(J,flush=True)
    return U
def make_features():
    T=load_traits();D=pd.read_csv('rf58/bryophyte_counts.csv')
    # Accepted GBIF binomial first; a single unambiguous exact reported name
    # allowed only when accepted binomial has no source match.
    S=D[['species','reported_species']].drop_duplicates()
    U=T.set_index('species');S['direct']=S.species.isin(U.index);S['alias']=S.reported_species.where(S.reported_species.isin(U.index))
    aa=S.groupby('species').alias.agg(lambda x: sorted(set(x.dropna())))
    N=pd.DataFrame(dict(species=aa.index,matched=[x if x in U.index else (v[0] if len(v)==1 else None) for x,v in aa.items()]))
    Q=D.merge(N,on='species',validate='m:1');Q=Q[Q.matched.notna()].merge(T.rename(columns={'species':'matched'}),on='matched',validate='m:1')
    # Unique BET source species once per cell, not abundance weighting.
    Q=Q.drop_duplicates(['k','matched'])
    F=Q.groupby('k').agg(matched_species=('matched','size'),moisture=('moisture','mean'),epiphyte=('epiphyte','mean')).reset_index()
    W=pd.read_csv('rf58/bryophyte_effort.csv').merge(F,on='k',how='left',validate='1:1').merge(pd.read_csv('rf58/neighborhood_centers.csv'),on='k',validate='1:1')
    W['matched_species']=W.matched_species.fillna(0).astype(int)
    W['match_fraction']=W.matched_species/W.species.clip(lower=1)
    W['bryo_support']=W.matched_species.ge(5)&W.match_fraction.ge(.10)&W.moisture.notna()&W.epiphyte.notna()
    for a,b in [('record_log','records'),('dataset_log','datasets'),('match_log','matched_species')]:W[a]=np.log1p(W[b])
    W=W.rename(columns={'x':'gx','y':'gy'})
    W.to_csv(O/'bryophyte_features.csv',index=False)
    # Only aggregate source metrics, no new occurrence coordinates.
    (O/'coverage.json').write_text(json.dumps(dict(grids=len(W),supported_grids=int(W.bryo_support.sum()),matched_species=int(Q.matched.nunique()),direct_species=int(N.species.isin(U.index).sum()),matched_aliases=int((N.matched.notna()&~N.species.isin(U.index)).sum())),indent=2))
    return W
W=make_features()
B=pd.read_csv('rf48/predictions.csv').merge(W,on='k',validate='m:1')
assert len(B)==333 and B.region.nunique()==9
B['height']=B.h
NU=['gx','gy','height','record_log','dataset_log','match_log']
ARMS={'moisture':['moisture'],'epiphyte':['epiphyte'],'liverwort':['liverwort_fraction'],'joint':['moisture','epiphyte','liverwort_fraction']}
ST=np.array([0.,.25,.5,1.])
def weight(d):return 1/d.region.map(d.region.value_counts()).to_numpy()
def buffer(D,centers):
    q=D[['gx','gy']].to_numpy();z=np.asarray(centers,float)
    return (np.hypot(q[:,None,0]-z[None,:,0],q[:,None,1]-z[None,:,1]).min(axis=1)>80000)
def train(D,T,features):
    w=weight(D);X=StandardScaler().fit(D[NU],sample_weight=w)
    a=X.transform(D[NU]);b=X.transform(T[NU])
    # Nuisance geography, height and sampling effort removed from composition
    # using train-only fits. Climate is not directly controlled in this pilot.
    r=Ridge(alpha=3).fit(a,D[features],sample_weight=w)
    x=D[features].to_numpy()-r.predict(a).reshape(len(D),len(features));z=T[features].to_numpy()-r.predict(b).reshape(len(T),len(features))
    ss=StandardScaler().fit(x,sample_weight=w);x=ss.transform(x);z=ss.transform(z)
    def rel(q):return np.sqrt(q.matched_species.to_numpy()/(q.matched_species.to_numpy()+5))
    x=x*rel(D)[:,None];z=z*rel(T)[:,None]
    y=D.y-D.v12
    mod=Ridge(alpha=2,fit_intercept=False).fit(x,y,sample_weight=w)
    avg=D.assign(e=y).groupby('region').e.mean()
    lo=max(-.08,min(0.,float(avg.min())));hi=min(.08,max(0.,float(avg.max())))
    return np.clip(mod.predict(z),lo,hi)
def relative(p,d):
    p=np.asarray(p,float);lim=.5*np.minimum(p,1-p)
    return p+np.clip(np.asarray(d,float),-lim,lim)
def inner(D,feat):
    scores=[]
    for region in sorted(D.region.unique()):
        T=D[D.region.eq(region)];Q=D[~D.region.eq(region)&buffer(D,T[['gx','gy']].drop_duplicates())]
        if Q.region.nunique()<2:continue
        raw=train(Q,T,feat)
        scores.append([abs(relative(T.v12,raw*s)-T.y).mean() for s in ST])
    if len(scores)<3:return 0.
    z=np.mean(scores,axis=0);return float(ST[np.flatnonzero(z<=z.min()+1e-12)[0]])
def predict(D,T,feat):
    T=T.reset_index(drop=True);delta=np.zeros(len(T))
    if D.region.nunique()<3 or not T.bryo_support.any():return delta,0.,D.region.nunique()
    use=T.bryo_support.to_numpy();s=inner(D,feat)
    if s:delta[use]=s*train(D,T[use],feat)
    return delta,s,D.region.nunique()
# Existing RF57 on exactly matched groups; unsupported groups retain v1.2.
P=pd.read_csv('rf57/camera_predictions.csv.gz')
print('RF57 columns',list(P.columns),flush=True)
P=P[P.panel.eq('known_40km_min3')].copy()
# RF57 artifact repeats each arm; use relative_cap arm only.
P=P[P.arm.eq('relative_cap')]
KEY=['region','site','cam','h','hr','k']
assert not P.duplicated(KEY).any()
P=P[KEY+['relative']].rename(columns={'relative':'rf57'})
B=B.merge(P,on=KEY,how='left',validate='1:1')
B['rf57_support']=B.rf57.notna();B['rf57']=B.rf57.fillna(B.v12)
for a in ARMS:B[a+'_delta']=0.
audit=[]
for reg in sorted(B.region.unique()):
    mask=B.region.eq(reg);T=B[mask];D=B[~mask&B.bryo_support&buffer(B,T[['gx','gy']].drop_duplicates())]
    for a,feat in ARMS.items():
        d,s,n=predict(D,T,feat);B.loc[mask,a+'_delta']=d
        audit.append(dict(panel='camera',target=reg,arm=a,strength=s,train_regions=n,train_groups=len(D),target_supported=int(T.bryo_support.sum())))
for a in ARMS:B['bryo_'+a]=relative(B.v12,B[a+'_delta'])
B['coverage_extension']=np.where(B.rf57_support,B.rf57,B.bryo_joint)
B['hybrid50']=np.where(B.rf57_support&B.bryo_support,(B.rf57+B.bryo_joint)/2,B.coverage_extension)
B.to_csv(O/'camera_predictions.csv.gz',index=False,compression='gzip')
arms=['v12','rf57','bryo_moisture','bryo_epiphyte','bryo_liverwort','bryo_joint','coverage_extension','hybrid50']
R=[]
for panel,T in [('all',B),('bryo_supported',B[B.bryo_support]),('new_coverage',B[B.bryo_support&~B.rf57_support]),('old_coverage',B[B.rf57_support&B.bryo_support])]:
    for a in arms:
        for reg,Q in T.groupby('region'):
            e=Q[a]-Q.y;R.append(dict(panel=panel,region=reg,arm=a,mae=abs(e).mean(),mse=(e**2).mean(),bias=e.mean(),groups=len(Q),labels=int(Q.n.sum())))
R=pd.DataFrame(R);R.to_csv(O/'camera_region_scores.csv',index=False)
M=R.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index();M.to_csv(O/'camera_macro_scores.csv',index=False)
# External corrections computed before reading labels.
C=pd.read_csv('rf56/frozen_offsets.csv')
C=C[C.raster_valid&C.height_ok&C.method.eq(1)&C.observed_groups.gt(0)].copy()
keep=['site','name','source','k','elev','supported']+[f'm{i}' for i in range(1,13)]
C=C[keep].rename(columns={'supported':'rf57_support'}).merge(W,on='k',how='left',validate='m:1')
C['height']=C.elev;C['bryo_support']=C.bryo_support.fillna(False)
F=pd.read_csv('rf57/external_frozen_months.csv')
rows=[]
for r in C.itertuples(index=False):
    T=C[C.site.eq(r.site)];D=B[B.bryo_support&buffer(B,T[['gx','gy']])]
    ds={}
    for a,feat in ARMS.items():
        d,s,n=predict(D,T,feat);ds[a]=float(d[0]);audit.append(dict(panel='external',target=r.site,arm=a,strength=s,train_regions=n,train_groups=len(D),target_supported=int(r.bryo_support)))
    q=F[F.site.eq(r.site)].sort_values('month');assert len(q)==12
    for v in q.itertuples():
        z=dict(site=r.site,name=r.name,source=r.source,month=v.month,v12=v.v12,rf57=v.relative_cap,rf57_support=r.rf57_support,bryo_support=r.bryo_support)
        for a,d in ds.items():z['bryo_'+a]=float(relative(v.v12,d))
        z['coverage_extension']=z['rf57'] if r.rf57_support else z['bryo_joint']
        z['hybrid50']=(z['rf57']+z['bryo_joint'])/2 if r.rf57_support and r.bryo_support else z['coverage_extension']
        rows.append(z)
E=pd.DataFrame(rows);E.to_csv(O/'external_frozen_months.csv',index=False)
pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
Y=pd.read_csv('rf55/observations.csv')
rows=[]
for r in Y[Y.site.isin(E.site)].itertuples():
    ms=list(range(3*int(r.quarter)-2,3*int(r.quarter)+1)) if pd.isna(r.month) else [int(r.month)]
    q=E[E.site.eq(r.site)&E.month.isin(ms)].sort_values('month')
    assert list(q.month)==ms
    w=[calendar.monthrange(int(r.year),m)[1] for m in ms]
    for a in arms:
        p=float(np.average(q[a],weights=w));rows.append(dict(site=r.site,name=q.name.iloc[0],source=r.source,endpoint=r.endpoint,year=r.year,month=r.month,quarter=r.quarter,bryo_support=q.bryo_support.iloc[0],rf57_support=q.rf57_support.iloc[0],arm=a,pred=p,observed=r.observed,ae=abs(p-r.observed),se=(p-r.observed)**2,bias=p-r.observed))
Z=pd.DataFrame(rows);Z.to_csv(O/'external_predictions.csv',index=False)
S=Z.groupby(['source','endpoint','site','name','bryo_support','rf57_support','arm']).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('ae','size')).reset_index()
S.to_csv(O/'external_site_scores.csv',index=False)
V=S.groupby(['source','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','nunique')).reset_index();V.to_csv(O/'external_macro_scores.csv',index=False)
J=dict(product_modified=False,camera_regions=int(B.region.nunique()),camera_supported_regions=int(B[B.bryo_support].region.nunique()),camera_supported_groups=int(B.bryo_support.sum()),external_sites=int(C.site.nunique()),external_supported_sites=int(C.bryo_support.sum()),external_new_coverage_sites=int((C.bryo_support&~C.rf57_support).sum()),camera=M.to_dict('records'),external=V.to_dict('records'),limits='Retrospective reused camera and target endpoint cohorts. BET is Europe-calibrated. GBIF occurrence-based community proxies, not true absence or direct fog observations. Nuisance geographic position, target height and sampling effort only. NOAA visibility not fog-specific; historical and 2025 target data compared with public 1991–2020 normals; external labels never used for fit. Existing RF57 preserved in coverage_extension; hybrid50 exploratory. No raster release.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
