"""RF69 natural sparse-lichen camera transfer and Kyushu coverage-only.
Use exact original RF63 camera training and frozen arms; no refit on sparse
target labels. RF63 joint rule remains untouched for original supported cells.
Aso, Daisen-Hiruzen, Kirishima, Yakushima are not RF63 training regions, but
reused Kiri camera sites (some published v1.2 correction provenance). No map write.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf69');O.mkdir(exist_ok=True)
f=Path('scripts/rf63_bias_biology_transfer.py')
source=f.read_text();ns={'__name__':'rf63_frozen'}
exec(compile(source.split("G=pd.read_csv(",1)[0],str(f),'exec'),ns)
ENV=ns['ENV'];NU=ns['NU'];BIO=ns['BIO']
G=pd.read_csv('prep/grids.csv')
A=pd.read_csv('rf48/predictions.csv').merge(G[['k']+ENV],on='k',validate='m:1')
A['fern_filmy']=A.filmy
W=pd.read_csv('rf50/coverage.csv')
W=W[W.panel.eq('known_40km_min1')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).copy()
for x,y in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[x]=np.log1p(W[y])
A=A.merge(W[['region','k','matched_species','lichen_moisture','lichen_cyan','record_log','dataset_log','matched_log']],on=['region','k'],validate='m:1')
B=A[A.matched_species.ge(3)].copy();T=A[A.matched_species.lt(3)].copy()
assert len(B)==213 and B.n.sum()==30635 and B.region.nunique()==5
assert T.region.nunique()==4 and not set(T.region)&set(B.region)
# Same function as RF63 raw, but calculate one arm only so missing rejected
# lichen traits are never imputed. Original camera training labels fixed.
def single(D,T,arm,alpha):
    w=ns['weight'](D);y=D.y-D.v12
    avg=D.assign(err=y).groupby('region').err.mean()
    lo=max(-.08,min(0.,float(avg.min())));hi=min(.08,max(0.,float(avg.max())))
    cols,inc=ns['SPECS'][arm]
    a,b=ns['features'](D,T,cols,w,inc)
    return np.clip(Ridge(alpha=alpha,fit_intercept=False).fit(a,y,sample_weight=w).predict(b),lo,hi)
arms=['bias_only','fern_bias','joint_bias']
def estimate(D,T,available):
    if D.region.nunique()<3:return {a:np.zeros(len(T)) for a in available},[],False
    opt,n=ns['tune'](D)
    P={};audit=[]
    for a in available:
        al,s,loss=opt[a];P[a]=single(D,T,a,al)*s
        audit.append(dict(arm=a,alpha=al,strength=s,inner_mae=loss,inner_regions=n,train_regions=D.region.nunique(),train_groups=len(D)))
    return P,audit,True
# Natural sparse observation sets. Actual observed labels are treated as holdout,
# every geographic region is excluded and buffered from the original RF63 cohort.
rows=[];audit=[]
for reg,Q in T.groupby('region',sort=True):
    D=B[~B.region.eq(reg)&ns['buffer'](B,Q)]
    P,R,ok=estimate(D,Q,arms)
    z=Q[ns['KEY']+['y','v12','n','matched_species']].copy();z['transfer_supported']=ok
    for a in arms:z[a]=ns['rel'](Q.v12,P[a])
    # Prespecified diagnostic only: shrink by matched lichen scarcity for full joint.
    z['joint_shrink']=ns['rel'](Q.v12,P['joint_bias']*Q.matched_species.to_numpy()/3)
    rows.append(z);audit.extend(dict(target=reg,panel='natural_sparse',**r) for r in R)
P=pd.concat(rows,ignore_index=True);P.to_csv(O/'natural_sparse_predictions.csv',index=False)
S=[]
for a in ['v12']+arms+['joint_shrink']:
    q=P.assign(arm=a,ae=abs(P[a]-P.y),mse=(P[a]-P.y)**2,bias=P[a]-P.y)
    S.append(q.groupby(['region','arm','transfer_supported']).agg(mae=('ae','mean'),mse=('mse','mean'),bias=('bias','mean'),groups=('y','size'),labels=('n','sum')).reset_index())
S=pd.concat(S,ignore_index=True);S.to_csv(O/'camera_region_scores.csv',index=False)
M=S.groupby('arm').agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
M.to_csv(O/'camera_macro_scores.csv',index=False)
# Actual sparse target sites, no measured fog. Exact occurrence retrieval means
# zero matched species is evidence of no complete trait matches, not lichen absence.
C=pd.read_csv('rf67/frozen_sites.csv')
C=C[C.kind.eq('GSI_summit_coverage_only')].copy()
Q=[]
for r in C.itertuples(index=False):
    x=r._asdict()
    x.update(region=r.site,matched_species=0 if pd.isna(r.matched_species_fixed) else int(r.matched_species_fixed))
    x['matched_log']=np.log1p(x['matched_species'])
    V=pd.DataFrame([x]);D=B[ns['buffer'](B,V)]
    available=bool(r.eligible_geometry and r.method==1 and pd.notna(r.record_log) and pd.notna(r.dataset_log) and x['matched_species']<3)
    if available:
        P,R,ok=estimate(D,V,['bias_only','fern_bias']);audit.extend(dict(target=r.site,panel='coverage_only',**q) for q in R)
    else:P={'bias_only':np.zeros(1),'fern_bias':np.zeros(1)};ok=False
    for m in range(1,13):
        p=float(getattr(r,f'm{m}'))
        Q.append(dict(site=r.site,k=r.k,month=m,supported=ok,train_regions=D.region.nunique(),matched_species=x['matched_species'],records=r.records,datasets=r.datasets,method=r.method,v12=p,rf63_original=p,fern_fallback=float(ns['rel'](p,P['fern_bias'][0])),bias_fallback=float(ns['rel'](p,P['bias_only'][0])),fern_delta=float(P['fern_bias'][0]),bias_delta=float(P['bias_only'][0])))
Q=pd.DataFrame(Q);assert (Q.loc[Q.method.ne(1),'fern_delta']==0).all()
Q.to_csv(O/'kyushu_coverage_only.csv',index=False);pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
J=dict(product_modified=False,rf63_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),training_groups=len(B),training_labels=int(B.n.sum()),natural_sparse_groups=len(T),natural_sparse_labels=int(T.n.sum()),natural_sparse_regions=sorted(T.region.unique()),camera_scores=json.loads(M.to_json(orient='records')),kyushu_summits=Q.site.nunique(),kyushu_supported=int(Q.groupby('site').supported.first().sum()),kyushu_changed=int(Q.groupby('site').fern_delta.first().abs().gt(1e-8).sum()),limits='RF63 train/inner tune fixed five supported camera regions, four low-lichen regions excluded from training; reused Kiri observations, no guarantee independent of v1.2 construction. Camera point method protection not reconstructed, diagnostic only; actual Kyushu point outputs method=1 protected. No mountain fog labels for Kyushu, no validation of actual correction there. Zero complete trait matches is not species absence. No promotion.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
