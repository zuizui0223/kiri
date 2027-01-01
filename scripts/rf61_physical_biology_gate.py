"""RF61 exploratory physical-context conditional strength for RF57.
Train original biological direction offset and inner cross-fitted gate;
fixed 80 km region buffer and relative cap. No external labels in fitting.
Static gate transfers to station normals; sampled ERA5 dynamic gate is
camera-only because station period-matched dynamic predictors are absent.
"""
from pathlib import Path
import calendar,itertools,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf61');O.mkdir(exist_ok=True)
ENV=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
BIO=['fern_filmy','lichen_moisture','lichen_cyan']
NU=ENV+['record_log','dataset_log','matched_log']
KEY=['region','site','cam','h','hr','k']
ST=[0.,.25,.5,1.]
COEF=[0.,-.25,.25,-.5,.5]
PENALTY=.003
GATES={'scalar_relative':[],'terrain_gate':['relative_height'],
       'climate_gate':['winter_wetness','tas_djf'],
       'static_gate':['relative_height','winter_wetness','tas_djf'],
       'contact_gate':['contact'],'vpd_gate':['vpd'],
       'dynamic_gate':['contact','vpd']}
STATIC=['scalar_relative','terrain_gate','climate_gate','static_gate']
def relative(p,d):
    p=np.asarray(p,float);lim=.5*np.minimum(p,1-p)
    return p+np.clip(d,-lim,lim)
def weight(D):
    return 1/D.region.map(D.region.value_counts()).to_numpy()
def dist(q,k):
    return np.hypot(q//10000-k//10000,q%10000-k%10000)*20
def buffered(D,T):
    return np.min(np.stack([dist(D.k.to_numpy(),k) for k in T.k.unique()]),axis=0)>80
def direction(D,T):
    # RF54 identical residualization, support shrinkage, ridge and signed envelope.
    w=weight(D);s=StandardScaler().fit(D[NU],sample_weight=w)
    x=s.transform(D[NU]);z=s.transform(T[NU])
    model=Ridge(alpha=3).fit(x,D[BIO],sample_weight=w)
    a=D[BIO].to_numpy()-model.predict(x);b=T[BIO].to_numpy()-model.predict(z)
    t=StandardScaler().fit(a,sample_weight=w);a=t.transform(a);b=t.transform(b)
    a[:,1:]*=(D.matched_species.to_numpy()/(D.matched_species.to_numpy()+5))[:,None]
    b[:,1:]*=(T.matched_species.to_numpy()/(T.matched_species.to_numpy()+5))[:,None]
    y=D.y-D.v12
    fit=Ridge(alpha=2,fit_intercept=False).fit(a,y,sample_weight=w)
    avg=D.assign(err=y).groupby('region').err.mean()
    lo=max(-.08,min(0.,float(avg.min())));hi=min(.08,max(0.,float(avg.max())))
    return np.clip(fit.predict(b),lo,hi)
def context(D,T,cols):
    if not cols:return np.zeros((len(T),0))
    s=StandardScaler().fit(D[cols],sample_weight=weight(D))
    return np.clip(s.transform(T[cols]),-1,1)
def params(cols):
    # Simple fixed grid, with strong penalty on modifying scalar strength.
    rows=[(s,*b) for s in ST for b in itertools.product(COEF,repeat=len(cols))]
    rows=sorted(rows,key=lambda v:(sum(abs(a) for a in v[1:]),v[0],v[1:]))
    return np.asarray(rows,float)
def strength(z,b):
    return np.clip(b[0]+z@b[1:],0,1)
def fit_gate(inner,cols):
    pp=params(cols)
    if not inner:return np.zeros(1+len(cols)),np.nan
    # Each inner region contributes equally: no target label used.
    costs=np.zeros(len(pp))
    for D,T,d in inner:
        z=context(D,T,cols);p=T.v12.to_numpy();y=T.y.to_numpy()
        g=np.clip(pp[:,0][None,:]+z@pp[:,1:].T,0,1)
        cap=.5*np.minimum(p,1-p)[:,None]
        pred=p[:,None]+np.clip(d[:,None]*g,-cap,cap)
        costs+=np.mean(np.abs(pred-y[:,None]),axis=0)/len(inner)
    obj=costs+PENALTY*np.abs(pp[:,1:]).sum(1)
    i=np.flatnonzero(obj<=obj.min()+1e-12)[0]
    return pp[i],float(costs[i])
def make_inner(D):
    if D.region.nunique()<3:return []
    items=[]
    for reg,T in D.groupby('region',sort=True):
        I=D[~D.region.eq(reg)&buffered(D,T)]
        if I.region.nunique()<2:return []
        items.append((I,T,direction(I,T)))
    return items
def features(Q):
    Q=Q.copy()
    Q['relative_height']=(Q.h-Q.z)/Q.zsd.clip(lower=100)
    Q['winter_wetness']=np.log((Q.pr_djf+1)/(Q.pr_jja+1))
    return Q
# Recover exactly RF54 original campaign inputs, no label-based selection.
B=pd.read_csv('rf48/predictions.csv')
G=pd.read_csv('prep/grids.csv')
B=B.merge(G[['k','z']+ENV],on='k',validate='m:1')
B['fern_filmy']=B.filmy
C=pd.read_csv('rf50/coverage.csv')
W=C[C.panel.eq('known_40km_min3')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).dropna(subset=['lichen_moisture','lichen_cyan']).copy()
for a,b in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[a]=np.log1p(W[b])
B=B.merge(W[['region','k','matched_species','lichen_moisture','lichen_cyan','record_log','dataset_log','matched_log']],on=['region','k'],validate='m:1')
assert len(B)==213 and B.n.sum()==30635 and B.region.nunique()==5
A=pd.read_csv('camera/predictions.csv.gz')
Q=A.groupby(KEY[:-1]).agg(contact=('contact','mean'),vpd=('vpd','mean'),n_check=('seen','size')).reset_index()
X=B.merge(Q,on=KEY[:-1],validate='1:1');assert (X.n==X.n_check).all()
X=features(X)
Q=A.groupby(KEY[:-1]+['year']).agg(y=('seen','mean'),v12=('v12','mean'),n=('seen','size'),contact=('contact','mean'),vpd=('vpd','mean')).reset_index()
Y=B.drop(columns=['y','v12','n']).merge(Q,on=KEY[:-1],validate='1:m')
assert Y.n.sum()==B.n.sum()
Y=features(Y[Y.n.ge(10)])
# Frozen RF57 predictions include all evaluated same folds; compare only exact common groups.
F=pd.read_csv('rf57/camera_predictions.csv.gz')
F=F[F.arm.eq('relative_cap')].copy()
allpred=[];audit=[]
def predict_panel(V,panel,yearly):
    groups=['region','year'] if yearly else ['region']
    f=F[F.panel.eq(panel)][KEY+(['year'] if yearly else [])+['relative']]
    V=V.merge(f,on=KEY+(['year'] if yearly else []),validate='1:1')
    # Preserve exact RF54 group/year common support (all input camera rows otherwise retained
    # in V for training when outer RF54 did not score them).
    U=Y if yearly else X
    for keys,T in V.groupby(groups):
        reg,yr=keys if yearly else (keys[0],None)
        D=U[~U.region.eq(reg)&buffered(U,T)]
        if yearly:D=D[~D.year.eq(yr)]
        assert D.region.nunique()>=3
        d=direction(D,T);inner=make_inner(D)
        Z=T[KEY+(['year'] if yearly else [])+['y','v12','n','relative_height','winter_wetness','tas_djf','contact','vpd']].copy()
        Z['rf57']=T.relative.to_numpy();Z['panel']=panel;Z['direction_raw']=d
        for a,cols in GATES.items():
            b,loss=fit_gate(inner,cols);g=strength(context(D,T,cols),b)
            Z[a]=relative(T.v12,d*g);Z[a+'_strength']=g
            audit.append(dict(panel=panel,target=reg,year=yr,arm=a,train_regions=D.region.nunique(),train_groups=len(D),inner_regions=len(inner),inner_mae=loss,intercept=b[0],coefficients=json.dumps(dict(zip(cols,b[1:]))),mean_gate=float(g.mean())))
        allpred.append(Z)
predict_panel(X,'known_40km_min3',False)
predict_panel(Y,'known_40km_min3_year',True)
R=pd.concat(allpred,ignore_index=True);R.to_csv(O/'camera_predictions.csv.gz',index=False,compression='gzip')
rows=[]
for a in ['v12','rf57']+list(GATES):
    r=R.assign(arm=a,ae=abs(R[a]-R.y),se=(R[a]-R.y)**2,bias=R[a]-R.y)
    if 'year' not in r.columns:r['year']=np.nan
    rows.append(r.groupby(['panel','region','year','arm'],dropna=False).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('y','size'),labels=('n','sum')).reset_index())
S=pd.concat(rows,ignore_index=True).groupby(['panel','region','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
S.to_csv(O/'camera_region_scores.csv',index=False)
M=S.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
M.to_csv(O/'camera_macro_scores.csv',index=False)
# Freeze station predictions from original camera training and station covariates,
# using the same support eligibility/80-km exclusion as RF56. No station labels read.
E=pd.read_csv('rf56/frozen_offsets.csv')
E=E.merge(G[['k','z']],on='k',how='left',validate='m:1')
E['h']=E.elev;E=features(E)
P=pd.read_csv('rf57/external_frozen_months.csv')
rr=[]
for r in E.itertuples(index=False):
    T=E[E.site.eq(r.site)].copy();T['region']=r.site
    if r.supported:
        D=X[buffered(X,T)];assert D.region.nunique()>=3
        d=float(direction(D,T)[0]);inner=make_inner(D)
    else:d=0.;inner=[]
    vals={}
    for a in STATIC:
        cols=GATES[a]
        if r.supported:
            b,loss=fit_gate(inner,cols);g=float(strength(context(D,T,cols),b)[0]);nr=D.region.nunique()
        else:b=np.zeros(1+len(cols));loss=np.nan;g=0.;nr=0
        vals[a]=g*d
        audit.append(dict(panel='external',target=r.site,arm=a,train_regions=nr,train_groups=len(D) if r.supported else 0,inner_regions=len(inner),inner_mae=loss,intercept=b[0],coefficients=json.dumps(dict(zip(cols,b[1:]))),mean_gate=g))
    for q in P[P.site.eq(r.site)].itertuples(index=False):
        row=dict(site=q.site,name=r.name,source=r.source,month=q.month,supported=r.supported,v12=q.v12,rf57=q.relative_cap)
        for a,v in vals.items():row[a]=float(relative(q.v12,v))
        rr.append(row)
EP=pd.DataFrame(rr);EP.to_csv(O/'external_frozen_months.csv',index=False)
pd.DataFrame(audit).to_csv(O/'gate_audit.csv',index=False)
# Score the locked predictions on existing RF60 normal-period panel and RF55
# historical point endpoints. Reused external sites, not novel validation.
R60=pd.read_csv('rf60/observed_vs_frozen.csv')
rows=[]
for r in R60.itertuples():
    q=EP[EP.site.eq(r.site)&EP.month.eq(r.month)].iloc[0]
    for a in ['v12','rf57']+STATIC:
        p=q[a];rows.append(dict(panel=r.panel,source=q.source,endpoint=r.endpoint,site=r.site,name=q['name'],arm=a,pred=p,observed=r.observed,ae=abs(p-r.observed),se=(p-r.observed)**2,bias=p-r.observed))
H=pd.read_csv('rf55/observations.csv')
for r in H[H.source.eq('published_point')].itertuples():
    q=EP[EP.site.eq(r.site)].sort_values('month')
    ms=list(range(3*int(r.quarter)-2,3*int(r.quarter)+1)) if pd.isna(r.month) else [int(r.month)]
    q=q[q.month.isin(ms)];assert q.month.tolist()==ms
    w=[calendar.monthrange(int(r.year),m)[1] for m in ms]
    for a in ['v12','rf57']+STATIC:
        p=float(np.average(q[a],weights=w));rows.append(dict(panel='published_point',source=r.source,endpoint=r.endpoint,site=r.site,name=q['name'].iloc[0],arm=a,pred=p,observed=r.observed,ae=abs(p-r.observed),se=(p-r.observed)**2,bias=p-r.observed))
U=pd.DataFrame(rows);U.to_csv(O/'external_predictions.csv',index=False)
E=U.groupby(['panel','source','endpoint','site','name','arm']).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('ae','size')).reset_index();E.to_csv(O/'external_site_scores.csv',index=False)
V=E.groupby(['panel','source','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','nunique'),groups=('groups','sum')).reset_index();V.to_csv(O/'external_macro_scores.csv',index=False)
J=dict(product_modified=False,primary='static_gate vs rf57 on same outer folds and RF60 endpoints',camera=M.to_dict('records'),external=V.to_dict('records'),method='RF54 signed raw direction unchanged, RF57 cap unchanged; nested inner predictions calibrated using scalar or physical-context strengths in [0,1]; fixed coefficient grid, L1 penalty 0.003 for nonconstant strength, 80 km spatial exclusion, common groups, no external labels in gate fit',limitations='Only five originally trait-supported camera regions; grid climatology and relative height static proxies, camera contact/VPD sampled ERA5 conditions not equal to annual station normals; dynamic gates evaluated camera only. Retrospective reused data, no deployment.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
