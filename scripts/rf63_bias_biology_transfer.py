"""RF63: distinguish biological correction from a regularized regional bias.
RF62's bio-only recipe is frozen and transferred without station labels.
Compare intercept-only, fern, lichen, no-intercept and joint. Static transfer;
no time-conditioned features required. Reused cohorts, exploratory.
"""
from pathlib import Path
import calendar,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf63');O.mkdir(exist_ok=True)
KEY=['region','site','cam','h','hr','k']
ENV=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
NU=ENV+['record_log','dataset_log','matched_log']
BIO=['fern_filmy','lichen_moisture','lichen_cyan']
SPECS={'bias_only':([],True),'fern_bias':(BIO[:1],True),'lichen_bias':(BIO[1:],True),'joint_nobias':(BIO,False),'joint_bias':(BIO,True)}
ALPHA=[2.,8.];ST=[0.,.25,.5,1.]
def weight(D):return 1/D.region.map(D.region.value_counts()).to_numpy()
def dist(q,k):return np.hypot(q//10000-k//10000,q%10000-k%10000)*20
def buffer(D,T):return np.min(np.stack([dist(D.k.to_numpy(),k) for k in T.k.unique()]),axis=0)>80
def rel(p,d):
    p=np.asarray(p,float);lim=.5*np.minimum(p,1-p)
    return p+np.clip(d,-lim,lim)
def features(D,T,cols,w,intercept):
    if cols:
        X=StandardScaler().fit(D[NU],sample_weight=w)
        q=Ridge(alpha=3).fit(X.transform(D[NU]),D[cols],sample_weight=w)
        a=D[cols].to_numpy()-q.predict(X.transform(D[NU])).reshape(len(D),len(cols))
        b=T[cols].to_numpy()-q.predict(X.transform(T[NU])).reshape(len(T),len(cols))
        s=StandardScaler().fit(a,sample_weight=w);a=np.clip(s.transform(a),-3,3);b=np.clip(s.transform(b),-3,3)
        for i,c in enumerate(cols):
            if c.startswith('lichen_'):
                a[:,i]*=D.matched_species.to_numpy()/(D.matched_species.to_numpy()+5)
                b[:,i]*=T.matched_species.to_numpy()/(T.matched_species.to_numpy()+5)
    else:a=np.zeros((len(D),0));b=np.zeros((len(T),0))
    if intercept:a=np.column_stack([np.ones(len(D)),a]);b=np.column_stack([np.ones(len(T)),b])
    return a,b
def raw(D,T):
    w=weight(D);y=D.y-D.v12
    avg=D.assign(err=y).groupby('region').err.mean()
    lo=max(-.08,min(0.,float(avg.min())));hi=min(.08,max(0.,float(avg.max())))
    out={}
    for arm,(cols,inc) in SPECS.items():
        a,b=features(D,T,cols,w,inc)
        for al in ALPHA:
            m=Ridge(alpha=al,fit_intercept=False).fit(a,y,sample_weight=w)
            out[arm,al]=np.clip(m.predict(b),lo,hi)
    return out
def tune(D):
    losses={a:np.zeros((len(ALPHA),len(ST))) for a in SPECS};n=0
    for reg,T in D.groupby('region',sort=True):
        I=D[~D.region.eq(reg)&buffer(D,T)]
        if I.region.nunique()<2:return {a:(ALPHA[-1],0.,np.nan) for a in SPECS},0
        v=raw(I,T);n+=1
        for a in SPECS:
            for i,al in enumerate(ALPHA):
                for j,s in enumerate(ST):losses[a][i,j]+=abs(rel(T.v12,v[a,al]*s)-T.y).mean()
    if n<3:return {a:(ALPHA[-1],0.,np.nan) for a in SPECS},n
    out={}
    for a in SPECS:
        z=losses[a]/n;ij=np.argwhere(z<=z.min()+1e-12)
        i,j=sorted(ij,key=lambda u:(ST[u[1]],-ALPHA[u[0]]))[0]
        out[a]=(ALPHA[i],ST[j],float(z[i,j]))
    return out,n
G=pd.read_csv('prep/grids.csv')
B=pd.read_csv('rf48/predictions.csv').merge(G[['k']+ENV],on='k',validate='m:1');B['fern_filmy']=B.filmy
W=pd.read_csv('rf50/coverage.csv');W=W[W.panel.eq('known_40km_min3')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).dropna(subset=['lichen_moisture','lichen_cyan']).copy()
for a,b in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[a]=np.log1p(W[b])
B=B.merge(W[['region','k','matched_species','lichen_moisture','lichen_cyan','record_log','dataset_log','matched_log']],on=['region','k'],validate='m:1')
assert len(B)==213 and B.n.sum()==30635
A=pd.read_csv('camera/predictions.csv.gz').groupby(KEY[:-1]+['year']).agg(y=('seen','mean'),v12=('v12','mean'),n=('seen','size')).reset_index()
Y=B.drop(columns=['y','v12','n']).merge(A,on=KEY[:-1],validate='1:m');assert Y.n.sum()==B.n.sum();Y=Y[Y.n.ge(10)]
F=pd.read_csv('rf57/camera_predictions.csv.gz');F=F[F.arm.eq('relative_cap')]
rows=[];audit=[]
for V,yearly in [(B,False),(Y,True)]:
    p='known_40km_min3'+('_year' if yearly else '')
    K=KEY+(['year'] if yearly else [])
    T=V.merge(F[F.panel.eq(p)][K+['relative']],on=K,validate='1:1')
    for keys,Q in T.groupby(['region','year'] if yearly else ['region'],sort=True):
        reg,yr=keys if yearly else (keys[0],None)
        D=V[~V.region.eq(reg)&buffer(V,Q)]
        if yearly:D=D[~D.year.eq(yr)]
        assert D.region.nunique()>=3
        opt,n=tune(D);vals=raw(D,Q)
        z=Q[K+['y','v12','n','relative']].rename(columns={'relative':'rf57'}).copy();z['panel']=p
        for a,(al,s,loss) in opt.items():
            z[a]=rel(Q.v12,vals[a,al]*s)
            audit.append(dict(panel=p,target=reg,year=yr,arm=a,alpha=al,strength=s,inner_mae=loss,inner_regions=n,train_regions=D.region.nunique(),train_groups=len(D)))
        rows.append(z)
P=pd.concat(rows,ignore_index=True);P.to_csv(O/'camera_predictions.csv.gz',index=False,compression='gzip')
# Compare camera variant to RF62 locked scores if runtime artifact available.
# In all cases model selection used only inner camera labels.
R=[]
arms=['v12','rf57']+list(SPECS)
for a in arms:
    q=P.assign(arm=a,ae=abs(P[a]-P.y),se=(P[a]-P.y)**2,bias=P[a]-P.y)
    R.append(q.groupby(['panel','region','year','arm'],dropna=False).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('y','size'),labels=('n','sum')).reset_index())
S=pd.concat(R,ignore_index=True).groupby(['panel','region','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),groups=('groups','sum'),labels=('labels','sum')).reset_index();S.to_csv(O/'camera_region_scores.csv',index=False)
M=S.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index();M.to_csv(O/'camera_macro_scores.csv',index=False)
# Same supported target set as RF56. Actual external observed values not read.
C=pd.read_csv('rf56/frozen_offsets.csv')
P=pd.read_csv('rf57/external_frozen_months.csv')
rows=[]
for r in C.itertuples(index=False):
    T=C[C.site.eq(r.site)].copy();T['region']=r.site
    if r.supported:
        D=B[buffer(B,T)];assert D.region.nunique()>=3
        opt,n=tune(D);vals=raw(D,T)
    else:
        opt={a:(ALPHA[-1],0.,np.nan) for a in SPECS};n=0;vals={(a,al):np.array([0.]) for a in SPECS for al in ALPHA}
    delta={}
    for a,(al,s,loss) in opt.items():
        delta[a]=float(vals[a,al][0]*s)
        audit.append(dict(panel='external',target=r.site,arm=a,alpha=al,strength=s,inner_mae=loss,inner_regions=n,train_regions=D.region.nunique() if r.supported else 0,train_groups=len(D) if r.supported else 0,raw_delta=float(vals[a,al][0]),delta=delta[a]))
    for v in P[P.site.eq(r.site)].itertuples(index=False):
        z=dict(site=r.site,name=r.name,source=r.source,month=v.month,supported=r.supported,v12=v.v12,rf57=v.relative_cap)
        for a in SPECS:z[a]=float(rel(v.v12,delta[a]))
        rows.append(z)
EP=pd.DataFrame(rows);EP.to_csv(O/'external_frozen_months.csv',index=False)
pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
Y60=pd.read_csv('rf60/observed_vs_frozen.csv')
rows=[]
for r in Y60.itertuples():
    q=EP[EP.site.eq(r.site)&EP.month.eq(r.month)].iloc[0]
    for a in arms:
        p=q[a];rows.append(dict(panel=r.panel,endpoint=r.endpoint,site=r.site,name=q['name'],arm=a,pred=p,observed=r.observed,ae=abs(p-r.observed),se=(p-r.observed)**2,bias=p-r.observed))
H=pd.read_csv('rf55/observations.csv')
for r in H[H.source.eq('published_point')].itertuples():
    q=EP[EP.site.eq(r.site)].sort_values('month')
    ms=list(range(3*int(r.quarter)-2,3*int(r.quarter)+1)) if pd.isna(r.month) else [int(r.month)]
    q=q[q.month.isin(ms)];assert q.month.tolist()==ms
    w=[calendar.monthrange(int(r.year),m)[1] for m in ms]
    for a in arms:
        p=float(np.average(q[a],weights=w));rows.append(dict(panel='published_point',endpoint=r.endpoint,site=r.site,name=q['name'].iloc[0],arm=a,pred=p,observed=r.observed,ae=abs(p-r.observed),se=(p-r.observed)**2,bias=p-r.observed))
U=pd.DataFrame(rows);U.to_csv(O/'external_predictions.csv',index=False)
E=U.groupby(['panel','endpoint','site','name','arm']).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('ae','size')).reset_index();E.to_csv(O/'external_site_scores.csv',index=False)
V=E.groupby(['panel','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','nunique'),groups=('groups','sum')).reset_index();V.to_csv(O/'external_macro_scores.csv',index=False)
L=[]
for (p,e),q in E.groupby(['panel','endpoint']):
    if q.site.nunique()<2:continue
    for site in q.site.unique():
        z=q[~q.site.eq(site)].groupby('arm').mae.mean().reset_index();z['panel']=p;z['endpoint']=e;z['excluded_site']=site;L.append(z)
pd.concat(L,ignore_index=True).to_csv(O/'external_leave_site_sensitivity.csv',index=False)
J=dict(product_modified=False,primary='joint_bias reproduces RF62 bio-only camera recipe and frozen transfer vs RF57 and bias_only',camera=M.to_dict('records'),external=V.to_dict('records'),limits='Retrospective, selected RF62 bio-only as follow-up based on camera results. No external fit; reused test locations and periods; no prospective validation. Bias-only intercept is regularized, common cap/buffer/eligibility held fixed. No raster promotion.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
