"""RF62: direct physical x biological interaction, versus an additive offset.
All evaluations retrospective nested held-region / held-region+year, buffer 80km,
same relative cap as RF57; camera-only because time-matched external covariates
not available. No deployment, no use of frozen outer predictions as training features.
"""
from pathlib import Path
import itertools,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf62');O.mkdir(exist_ok=True)
KEY=['region','site','cam','h','hr','k']
ENV=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
PHYS_DYN=['contact_gap','vpd','moist_contact']
PHYS_STATIC=['relative_height','winter_wetness','tas_djf']
ALPHA=[2.,8.]
ST=[0.,.25,.5,1.]
ARMS=['physical','bio','additive','interaction_dynamic','interaction_static','interaction_both']
def weight(D):return 1/D.region.map(D.region.value_counts()).to_numpy()
def dist(q,k):return np.hypot(q//10000-k//10000,q%10000-k%10000)*20
def buffer(D,T):return np.min(np.stack([dist(D.k.to_numpy(),k) for k in T.k.unique()]),axis=0)>80
def rel(p,d):
    p=np.asarray(p,float);lim=.5*np.minimum(p,1-p)
    return p+np.clip(d,-lim,lim)
def standard(D,T,cols,w):
    s=StandardScaler().fit(D[cols],sample_weight=w)
    return np.clip(s.transform(D[cols]),-3,3),np.clip(s.transform(T[cols]),-3,3)
def build(D,T,bio,nuis):
    w=weight(D)
    dp,tp=standard(D,T,PHYS_DYN,w)
    ds,ts=standard(D,T,PHYS_STATIC,w)
    X=StandardScaler().fit(D[nuis],sample_weight=w)
    q=Ridge(alpha=3).fit(X.transform(D[nuis]),D[bio],sample_weight=w)
    a=D[bio].to_numpy()-q.predict(X.transform(D[nuis])).reshape(len(D),len(bio))
    b=T[bio].to_numpy()-q.predict(X.transform(T[nuis])).reshape(len(T),len(bio))
    s=StandardScaler().fit(a,sample_weight=w);a=np.clip(s.transform(a),-3,3);b=np.clip(s.transform(b),-3,3)
    if len(bio)>1:
        a[:,1:]*=(D.matched_species.to_numpy()/(D.matched_species.to_numpy()+5))[:,None]
        b[:,1:]*=(T.matched_species.to_numpy()/(T.matched_species.to_numpy()+5))[:,None]
    def interactions(a,p):return (a[:,:,None]*p[:,None,:]).reshape(len(a),-1)
    def pack(a,p,s):
        phys=np.column_stack([p,s]);add=np.column_stack([a,phys]);dyn=interactions(a,p);st=interactions(a,s)
        # Standardized main effects and interactions, fixed additional shrinkage
        # of interaction features by sqrt(2); no external feature/label fit.
        return {'physical':phys,'bio':a,'additive':add,
                'interaction_dynamic':np.column_stack([add,dyn/np.sqrt(2)]),
                'interaction_static':np.column_stack([add,st/np.sqrt(2)]),
                'interaction_both':np.column_stack([add,dyn/np.sqrt(2),st/np.sqrt(2)])}
    return pack(a,dp,ds),pack(b,tp,ts)
def raw(D,T,bio,nuis):
    w=weight(D);X,Z=build(D,T,bio,nuis);y=D.y-D.v12
    regional=D.assign(err=y).groupby('region').err.mean().to_numpy()
    lo=max(-.08,min(0.,float(regional.min())));hi=min(.08,max(0.,float(regional.max())))
    vals={}
    for a in ARMS:
        # Global intercept is regularized as a constant feature, as are other
        # coefficients. All correction signs are bounded by train residual envelope.
        x=np.column_stack([np.ones(len(D)),X[a]])
        z=np.column_stack([np.ones(len(T)),Z[a]])
        for al in ALPHA:
            m=Ridge(alpha=al,fit_intercept=False).fit(x,y,sample_weight=w)
            vals[a,al]=np.clip(m.predict(z),lo,hi)
    return vals
def tune(D,bio,nuis):
    losses={a:np.zeros((len(ALPHA),len(ST))) for a in ARMS}
    n=0
    for reg,T in D.groupby('region',sort=True):
        I=D[~D.region.eq(reg)&buffer(D,T)]
        if I.region.nunique()<2:return {a:(ALPHA[-1],0.,np.nan) for a in ARMS},0
        vals=raw(I,T,bio,nuis);n+=1
        for a in ARMS:
            for i,al in enumerate(ALPHA):
                for j,s in enumerate(ST):losses[a][i,j]+=float(abs(rel(T.v12,vals[a,al]*s)-T.y).mean())
    if n<3:return {a:(ALPHA[-1],0.,np.nan) for a in ARMS},n
    out={}
    for a in ARMS:
        z=losses[a]/n
        ij=np.argwhere(z<=z.min()+1e-12)
        i,j=sorted(ij,key=lambda u:(ST[u[1]],-ALPHA[u[0]]))[0]
        out[a]=(ALPHA[i],ST[j],float(z[i,j]))
    return out,n
G=pd.read_csv('prep/grids.csv')
B=pd.read_csv('rf48/predictions.csv').merge(G[['k','z','survey_log']+ENV],on='k',validate='m:1')
B['fern_filmy']=B.filmy
assert len(B)==333 and B.n.sum()==48803
A=pd.read_csv('camera/predictions.csv.gz')
A['moist_contact']=A.contact*np.exp(-A.vpd/.3)
Q=A.groupby(KEY[:-1]).agg(contact=('contact','mean'),vpd=('vpd','mean'),moist_contact=('moist_contact','mean'),n_check=('seen','size')).reset_index()
X=B.merge(Q,on=KEY[:-1],validate='1:1');assert (X.n==X.n_check).all()
Q=A.groupby(KEY[:-1]+['year']).agg(y=('seen','mean'),v12=('v12','mean'),n=('seen','size'),contact=('contact','mean'),vpd=('vpd','mean'),moist_contact=('moist_contact','mean')).reset_index()
Y=B.drop(columns=['y','v12','n']).merge(Q,on=KEY[:-1],validate='1:m');assert Y.n.sum()==B.n.sum();Y=Y[Y.n.ge(10)]
def feat(V):
    V=V.copy();V['contact_gap']=V.contact-V.v12
    V['relative_height']=(V.h-V.z)/V.zsd.clip(lower=100)
    V['winter_wetness']=np.log((V.pr_djf+1)/(V.pr_jja+1))
    return V
X=feat(X);Y=feat(Y)
C=pd.read_csv('rf50/coverage.csv')
W=C[C.panel.eq('known_40km_min3')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).dropna(subset=['lichen_moisture','lichen_cyan']).copy()
for a,b in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[a]=np.log1p(W[b])
W=W[['region','k','lichen_moisture','lichen_cyan','matched_species','record_log','dataset_log','matched_log']]
F=pd.read_csv('rf57/camera_predictions.csv.gz')
F=F[F.arm.eq('relative_cap')]
pred=[];audit=[]
def evaluate(V,kind,yearly):
    bio=['fern_filmy'] if kind=='fern9' else ['fern_filmy','lichen_moisture','lichen_cyan']
    nuis=ENV+(['survey_log'] if kind=='fern9' else ['record_log','dataset_log','matched_log'])
    if kind=='joint5':V=V.merge(W,on=['region','k'],validate='m:1')
    assert V.region.nunique()==(9 if kind=='fern9' else 5)
    panel=kind+('_year' if yearly else '')
    p='known_40km_min3'+('_year' if yearly else '')
    K=KEY+(['year'] if yearly else [])
    frozen=F[F.panel.eq(p)][K+['relative']]
    V=V.merge(frozen,on=K,how='left',validate='1:1')
    targets=V.groupby(['region','year'] if yearly else ['region'],sort=True)
    for keys,T in targets:
        reg,yr=keys if yearly else (keys[0],None)
        D=V[~V.region.eq(reg)&buffer(V,T)]
        if yearly:D=D[~D.year.eq(yr)]
        if D.region.nunique()<3:continue
        # Ensure same comparison cohort as RF57 for the joint panel.
        if kind=='joint5':
            T=T[T.relative.notna()]
            if not len(T):continue
        opt,n=tune(D,bio,nuis);vals=raw(D,T,bio,nuis)
        q=T[K+['n','y','v12','relative']+PHYS_DYN+PHYS_STATIC].copy()
        q['rf57']=q.relative.fillna(q.v12);q['panel']=panel
        for a,(al,s,loss) in opt.items():
            q[a]=rel(T.v12,vals[a,al]*s)
            audit.append(dict(panel=panel,region=reg,year=yr,arm=a,alpha=al,strength=s,inner_mae=loss,train_regions=D.region.nunique(),inner_regions=n,train_groups=len(D)))
        pred.append(q)
for V,yearly in [(X,False),(Y,True)]:
    for kind in ['joint5','fern9']:evaluate(V,kind,yearly)
P=pd.concat(pred,ignore_index=True);P.to_csv(O/'camera_predictions.csv.gz',index=False,compression='gzip')
pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
rows=[];pair=[]
for a in ['v12','rf57']+ARMS:
    Q=P.assign(arm=a,ae=abs(P[a]-P.y),se=(P[a]-P.y)**2,bias=P[a]-P.y)
    rows.append(Q.groupby(['panel','region','year','arm'],dropna=False).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('y','size'),labels=('n','sum')).reset_index())
    for (p,r,yr,h,hr),T in Q.groupby(['panel','region','year','h','hr'],dropna=False):
        for i,j in itertools.combinations(range(len(T)),2):
            x,y=T.iloc[i],T.iloc[j]
            if x.cam==y.cam or abs(x.y-y.y)<.01:continue
            truth=x.y-y.y;guess=x[a]-y[a]
            acc=1. if truth*guess>0 else (.5 if abs(guess)<1e-12 else 0.)
            pair.append(dict(panel=p,region=r,year=yr,h=h,hr=hr,arm=a,correct=acc,abs_error=abs(truth-guess)))
S=pd.concat(rows,ignore_index=True).groupby(['panel','region','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),groups=('groups','sum'),labels=('labels','sum')).reset_index();S.to_csv(O/'region_scores.csv',index=False)
M=S.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index();M.to_csv(O/'macro_scores.csv',index=False)
Q=pd.DataFrame(pair);Q.to_csv(O/'same_height_pairs.csv',index=False)
if len(Q):
    Z=Q.groupby(['panel','region','arm']).agg(accuracy=('correct','mean'),pair_mae=('abs_error','mean'),pairs=('correct','size')).reset_index()
    Z.to_csv(O/'rank_region_scores.csv',index=False)
    N=Z.groupby(['panel','arm']).agg(accuracy=('accuracy','mean'),pair_mae=('pair_mae','mean'),regions=('region','nunique'),pairs=('pairs','sum')).reset_index()
    N.to_csv(O/'rank_macro_scores.csv',index=False)
else:N=pd.DataFrame()
J=dict(product_modified=False,primary='interaction_dynamic vs additive and rf57 on joint5; fern9 generalization sensitivity',scores=M.to_dict('records'),rank=N.to_dict('records'),method='Direct residual ridge with train-only trait residualization, physics from sampled ERA5 cloud contact/VPD and static context, nested alpha/strength, signed envelope and RF57 relative cap; geographic buffer; interactions shrunk',limitations='Camera-only; no time-aligned external physical inputs. Original camera cohorts reused, not prospective. Same-height pair rank is retrospective, same-region equal-height/hour different-camera pairs with observed difference >=1pp. Not deployed.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
