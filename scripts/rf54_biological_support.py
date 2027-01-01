"""RF54: train-only support and correction-direction gates for v1.2 offsets.
Compare original additive, agreement gate, support attenuation, and signed regional
residual envelope. Additional retrospective region + calendar year holdout.
No product modifications; no use of held labels for gate choices.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf54');O.mkdir(exist_ok=True)
B=pd.read_csv('rf48/predictions.csv')
G=pd.read_csv('prep/grids.csv')
C=pd.read_csv('rf50/coverage.csv')
env=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
bio=['fern_filmy','lichen_moisture','lichen_cyan']
nuisance=env+['record_log','dataset_log','matched_log']
B=B.merge(G[['k']+env],on='k',validate='m:1')
B['fern_filmy']=B.filmy
KEY=['region','site','cam','h','hr','k']
assert len(B)==333 and B.n.sum()==48803 and B.region.nunique()==9
A=pd.read_csv('camera/predictions.csv.gz')
Q=A.groupby(KEY[:-1]+['year']).agg(y=('seen','mean'),v12=('v12','mean'),n=('seen','size')).reset_index()
annual=B.drop(columns=['y','v12','n']).merge(Q,on=KEY[:-1],validate='1:m')
assert annual.n.sum()==B.n.sum()
annual=annual[annual.n>=10].copy()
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
def evaluate(panel,V,radius,year_holdout):
    V=V.reset_index(drop=True);allowed=np.ones(len(V),bool)
    P={'v12':np.full(len(V),np.nan)}
    for a in MODES:
        P[a+'_fixed']=np.full(len(V),np.nan);P[a+'_nested']=np.full(len(V),np.nan)
    if not len(V):return
    if year_holdout:targets=list(V[['region','year']].drop_duplicates().itertuples(index=False,name=None))
    else:targets=[(r,None) for r in sorted(V.region.unique())]
    done=0
    for reg,yr in targets:
        tr,te=split(V,allowed,reg,radius,yr)
        nreg=V.loc[tr,'region'].nunique()
        if nreg<3:
            status.append(dict(panel=panel,held_region=reg,held_year=yr,groups=int(te.sum()),train_regions=int(nreg),evaluated=False,reason='fewer than three training regions'));continue
        D,diag=corrections(V,tr,te);strength,reason=inner_strength(V,tr,radius)
        p=V.loc[te,'v12'].to_numpy();P['v12'][te]=p
        for a in MODES:
            P[a+'_fixed'][te]=np.clip(p+D[a],0,1);P[a+'_nested'][te]=np.clip(p+strength[a]*D[a],0,1)
            folds.append(dict(panel=panel,held_region=reg,held_year=yr,arm=a,strength=strength[a],reason=reason,train_regions=int(nreg)))
        z=V.loc[te,KEY+['n','y','v12','matched_species']+(['year'] if year_holdout else [])].copy()
        z['panel']=panel
        for k,v in diag.items():z[k]=v
        diagnostics.append(z);done+=1
        status.append(dict(panel=panel,held_region=reg,held_year=yr,groups=int(te.sum()),train_regions=int(nreg),evaluated=True,reason='held region plus '+('year and buffer' if year_holdout else 'buffer')))
    ok=np.isfinite(P['v12'])
    if not ok.any():return
    for a,p in P.items():
        assert np.array_equal(np.isfinite(p),ok)
        z=V.loc[ok,KEY+['n','y','v12']+(['year'] if year_holdout else [])].copy()
        z['panel']=panel;z['arm']=a;z['pred']=p[ok];predictions.append(z)
        for key,gg in z.groupby(['region','year'] if year_holdout else ['region']):
            reg,yr=key if year_holdout else (key[0],None)
            err=gg.pred-gg.y
            scores.append(dict(panel=panel,arm=a,region=reg,year=yr,groups=len(gg),labels=int(gg.n.sum()),mae=float(abs(err).mean()),mse=float((err**2).mean()),mean_bias=float(err.mean())))
for panel in ['known_40km_min3','known_60km_min3','known_40km_min1']:
    W=C[C.panel.eq(panel)].rename(columns={c:'lichen_'+c for c in ['moisture','cyan','epiphyte','fruticose','foliose','trent']}).copy()
    W=W.dropna(subset=['lichen_moisture','lichen_cyan'])
    W['record_log']=np.log1p(W.records);W['dataset_log']=np.log1p(W.datasets);W['matched_log']=np.log1p(W.matched_species)
    radius=int(panel.split('km')[0].split('_')[-1])
    X=B.merge(W.drop(columns='panel'),on=['region','k'],validate='m:1')
    evaluate(panel,X,radius,False)
    XX=annual.merge(W.drop(columns='panel'),on=['region','k'],validate='m:1')
    evaluate(panel+'_year',XX,radius,True)
pd.DataFrame(status).to_csv(O/'fold_status.csv',index=False)
pd.DataFrame(folds).to_csv(O/'fold_strengths.csv',index=False)
pd.concat(diagnostics,ignore_index=True).to_csv(O/'correction_diagnostics.csv.gz',index=False,compression='gzip')
pd.concat(predictions,ignore_index=True).to_csv(O/'predictions.csv.gz',index=False,compression='gzip')
R=pd.DataFrame(scores);R.to_csv(O/'region_year_scores.csv',index=False)
# Equal weight per observed year within region, equal weight across regions.
M=R.groupby(['panel','arm','region']).agg(mae=('mae','mean'),mse=('mse','mean'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
M.to_csv(O/'region_scores.csv',index=False)
S=M.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
S.to_csv(O/'macro_scores.csv',index=False)
pairs=[]
for panel,m in M.groupby('panel'):
    for metric in ['mae','mse']:
        q=m.pivot(index='region',columns='arm',values=metric)
        for a in q.columns:
            if a=='v12':continue
            for ref in ['v12']+(['joint_nested'] if a.endswith('_nested') and a!='joint_nested' else []):
                d=q[a]-q[ref]
                pairs.append(dict(panel=panel,metric=metric,arm=a,reference=ref,regions=len(d),delta=float(d.mean()),improved=int((d< -1e-10).sum()),worse=int((d>1e-10).sum())))
pd.DataFrame(pairs).to_csv(O/'paired_scores.csv',index=False)
primary=S[S.panel.isin(['known_40km_min3','known_40km_min3_year'])&S.arm.isin(['v12','joint_nested','consensus_nested','direction_nested','bio_range_nested','env_range_nested','direction_bio_nested','direction_env_nested'])]
J=dict(product_modified=False,primary='known_40km_min3',primary_gate='direction_nested',primary_scores=primary.to_dict('records'),primary_pairs=[p for p in pairs if p['panel'] in ('known_40km_min3','known_40km_min3_year') and p['metric']=='mae' and p['arm'] in ('joint_nested','consensus_nested','direction_nested','direction_bio_nested','direction_env_nested')],limitations='Post-RF53 exploratory gate family. Region-level signed correction bounds derived from training-region mean observed residual with zero included; raw feature range attenuation fitted on training only. Calendar-year validation also excludes target region and year, with fewer eligible folds; old camera labels not truly fresh independent sites or v1.2-independent. No raster changes.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
