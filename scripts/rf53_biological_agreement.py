"""RF53: test biological agreement gate versus additive and average correction.
All model/strength choices made inside training regions. No raster modification.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path('rf53');O.mkdir(exist_ok=True)
B=pd.read_csv('rf48/predictions.csv')
G=pd.read_csv('prep/grids.csv')
env=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
B=B.merge(G[['k']+env],on='k',validate='m:1')
assert len(B)==333 and B.n.sum()==48803 and B.region.nunique()==9
KEY=['region','site','cam','h','hr','k']
C=pd.read_csv('rf50/coverage.csv')
B['fern_filmy']=B.filmy
strengths=np.array([0.,.25,.5,1.])
CAP=.08
preds=[];folds=[];scores=[];statuses=[];agreement=[]
def distance(q,k):return np.hypot(q//10000-k//10000,q%10000-k%10000)*20
def split(V,allowed,region,radius):
    te=allowed&V.region.eq(region).to_numpy();tr=allowed&~te
    if radius:
        q=V.k.to_numpy();tr&=np.min(np.stack([distance(q,k) for k in V.loc[te,'k'].unique()]),axis=0)>radius*2
    return tr,te
def correction(V,tr,te,mode,bio,nuisance):
    if mode in ('consensus','ensemble'):
        f=correction(V,tr,te,'adjusted',[bio[0]],nuisance)
        l=correction(V,tr,te,'adjusted',bio[1:],nuisance)
        avg=(f+l)/2
        if mode=='ensemble':return avg
        return np.where(f*l>0,avg,0.)
    train=V[tr];w=1/train.region.map(train.region.value_counts()).to_numpy()
    y=(train.y-train.v12).to_numpy()
    if mode=='constant':return np.full(te.sum(),np.clip(np.average(y,weights=w),-CAP,CAP))
    if mode=='nuisance':
        X=StandardScaler().fit(train[nuisance],sample_weight=w).transform(V[nuisance])
        mod=Ridge(alpha=3).fit(X[tr],y,sample_weight=w)
        return np.clip(mod.predict(X[te]),-CAP,CAP)
    # Centered proxy; no intercept => no global mean recalibration from biological traits.
    Q=V[bio].to_numpy(float)
    if mode=='adjusted':
        X=StandardScaler().fit(train[nuisance],sample_weight=w).transform(V[nuisance])
        # remove climate/effort-associated component using training data only; not causal identification
        mod=Ridge(alpha=3).fit(X[tr],Q[tr],sample_weight=w)
        Q=Q-mod.predict(X)
    Q=StandardScaler().fit(Q[tr],sample_weight=w).transform(Q)
    for i,col in enumerate(bio):
        if col.startswith('lichen_'):
            n=V.matched_species.to_numpy();Q[:,i]*=n/(n+5)
    mod=Ridge(alpha=2,fit_intercept=False).fit(Q[tr],y,sample_weight=w)
    return np.clip(mod.predict(Q[te]),-CAP,CAP)
def gate(V,outer_train,radius,config,nuisance):
    regs=sorted(V.loc[outer_train,'region'].unique())
    if len(regs)<3:return 0.,'insufficient inner regions'
    loss=[]
    for reg in regs:
        tr,te=split(V,outer_train,reg,radius)
        if V.loc[tr,'region'].nunique()<2:return 0.,'insufficient nonoverlapping inner regions'
        d=correction(V,tr,te,*config,nuisance)
        v=V.loc[te,'v12'].to_numpy();y=V.loc[te,'y'].to_numpy()
        loss.append([np.mean(abs(np.clip(v+a*d,0,1)-y)) for a in strengths])
    loss=np.mean(loss,axis=0)
    # tie within numeric tolerance: weaker correction
    idx=np.flatnonzero(loss<=loss.min()+1e-12)[0]
    return float(strengths[idx]),'inner held-region MAE'
def score(panel,V,arm,p):
    for reg,g in V.groupby('region'):
        idx=g.index.to_numpy();e=p[idx]-g.y.to_numpy()
        scores.append(dict(panel=panel,arm=arm,region=reg,groups=len(g),labels=int(g.n.sum()),mae=float(np.mean(abs(e))),mse=float(np.mean(e**2)),mean_bias=float(np.mean(e)),abs_mean_bias=float(abs(np.mean(e))),label_weighted_mae=float(np.average(abs(e),weights=g.n))))
def run(panel,V,radius,nuisance,configs):
    V=V.reset_index(drop=True);allrows=np.ones(len(V),bool);regions=sorted(V.region.unique())
    if len(regions)<4:
        statuses.append(dict(panel=panel,regions=len(regions),groups=len(V),evaluated=False,reason='fewer than four supported regions'));return
    sels={}
    for reg in regions:
        tr,te=split(V,allrows,reg,radius)
        if V.loc[tr,'region'].nunique()<3:
            statuses.append(dict(panel=panel,regions=len(regions),groups=len(V),evaluated=False,reason='fewer than three nonoverlapping training regions'));return
        sels[reg]=(tr,te)
    statuses.append(dict(panel=panel,regions=len(regions),groups=len(V),evaluated=True,reason='held region plus buffer'))
    P={'v12':V.v12.to_numpy()}
    for name in configs:
        P[name+'_fixed']=np.full(len(V),np.nan);P[name+'_nested']=np.full(len(V),np.nan)
    for reg,(tr,te) in sels.items():
        v=V.loc[te,'v12'].to_numpy()
        if 'joint_consensus' in configs:
            dF=correction(V,tr,te,'adjusted',['fern_filmy'],nuisance)
            dL=correction(V,tr,te,'adjusted',['lichen_moisture','lichen_cyan'],nuisance)
            q=V.loc[te,KEY+['n','y','v12']].copy()
            q['panel']=panel;q['fern_delta']=dF;q['lichen_delta']=dL
            q['same_sign']=dF*dL>0
            agreement.append(q)
        for name,config in configs.items():
            d=correction(V,tr,te,*config,nuisance)
            a,why=gate(V,tr,radius,config,nuisance)
            P[name+'_fixed'][te]=np.clip(v+d,0,1);P[name+'_nested'][te]=np.clip(v+a*d,0,1)
            folds.append(dict(panel=panel,held_region=reg,arm=name,strength=a,reason=why,train_regions=int(V.loc[tr,'region'].nunique()),mean_abs_fixed_correction=float(np.mean(abs(d)))))
    for arm,p in P.items():
        assert np.isfinite(p).all()
        score(panel,V,arm,p)
        q=V[KEY+['n','y','v12']].copy();q['panel']=panel;q['arm']=arm;q['pred']=p;preds.append(q)
        # unsupported neighbourhoods retain exact v1.2, including on separate full comparison panel.
        if len(V)<len(B):
            U=B[KEY+['n','y','v12']].merge(q[KEY+['pred']],on=KEY,how='left',validate='1:1')
            pp=U.pred.fillna(U.v12).to_numpy()
            score(panel+'_all9_fallback',U,arm,pp)
            U['panel']=panel+'_all9_fallback';U['arm']=arm;U['pred']=pp;preds.append(U)
fern={'constant':('constant',[]),'environment':('nuisance',[]),'fern_raw':('raw',['fern_filmy']),'fern_adjusted':('adjusted',['fern_filmy'])}
run('fern_all9',B,0,env,fern)
for panel in ['known_40km_min3','known_20km_min3','known_60km_min3','known_40km_min1','known_plus_unknown_40km_min3','known_plus_unknown_60km_min3']:
    W=C[C.panel.eq(panel)].copy()
    W=W.rename(columns={c:'lichen_'+c for c in ['moisture','cyan','epiphyte','fruticose','foliose','trent']})
    cols=['lichen_moisture','lichen_cyan','lichen_epiphyte','lichen_fruticose','lichen_foliose']
    W=W.dropna(subset=cols)
    W['record_log']=np.log1p(W.records);W['dataset_log']=np.log1p(W.datasets);W['matched_log']=np.log1p(W.matched_species)
    X=B.merge(W.drop(columns='panel'),on=['region','k'],validate='m:1')
    nuisance=env+['record_log','dataset_log','matched_log']
    configs=dict(fern)
    for col in cols:configs[col+'_adjusted']=('adjusted',[col])
    LR=['lichen_moisture','lichen_cyan']
    configs['lichen_hydration']=('adjusted',LR)
    configs['joint_hydration']=('adjusted',['fern_filmy']+LR)
    configs['joint_raw']=('raw',['fern_filmy']+LR)
    configs['joint_consensus']=('consensus',['fern_filmy']+LR)
    configs['joint_ensemble']=('ensemble',['fern_filmy']+LR)
    configs['joint_all']=('adjusted',['fern_filmy']+cols)
    run(panel,X,int(panel.split('km')[0].split('_')[-1]),nuisance,configs)
if agreement:pd.concat(agreement,ignore_index=True).to_csv(O/'agreement_by_group.csv',index=False)
pd.DataFrame(statuses).to_csv(O/'panel_status.csv',index=False)
pd.DataFrame(folds).to_csv(O/'fold_strengths.csv',index=False)
R=pd.DataFrame(scores);R.to_csv(O/'region_scores.csv',index=False)
pd.concat(preds,ignore_index=True).to_csv(O/'predictions.csv.gz',index=False,compression='gzip')
M=R.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),abs_mean_bias=('abs_mean_bias','mean'),label_weighted_mae=('label_weighted_mae','mean'),regions=('region','nunique')).reset_index()
M.to_csv(O/'macro_scores.csv',index=False)
delta=[]
for panel,A in R.groupby('panel'):
    for metric in ['mae','mse','abs_mean_bias']:
        Q=A.pivot(index='region',columns='arm',values=metric)
        for arm in Q.columns:
            if arm=='v12':continue
            refs=['v12']
            if arm=='joint_hydration_nested':refs+=['fern_adjusted_nested','lichen_hydration_nested']
            if arm=='joint_consensus_nested':refs+=['fern_adjusted_nested','lichen_hydration_nested','joint_hydration_nested','joint_ensemble_nested']
            for ref in refs:
                d=(Q[arm]-Q[ref]).dropna()
                delta.append(dict(panel=panel,metric=metric,arm=arm,reference=ref,regions=len(d),delta=float(d.mean()),regions_improved=int((d<0).sum()),regions_worse=int((d>0).sum())))
pd.DataFrame(delta).to_csv(O/'paired_changes.csv',index=False)
D=dict(product_modified=False,primary='known_40km_min3',primary_arm='joint_consensus_nested',panels=statuses,primary_scores=M[M.panel.eq('known_40km_min3')].to_dict('records'),fern_scores=M[M.panel.eq('fern_all9')].to_dict('records'),primary_changes=[d for d in delta if d['panel']=='known_40km_min3' and d['metric']=='mae' and d['arm'] in ('joint_hydration_nested','joint_consensus_nested')],limits='Retrospective same camera groups; v1.2 anchored additive bounded probability offset (8 pp max); training-only nested strength, no new sites or thirty-year truth. Agreement between independently fitted single-proxy corrections, not proof of liquid-water physiology. Proxy adjustment not causal. Coarse observations and small number of regions. No product/raster edits.')
(O/'decision.json').write_text(json.dumps(D,indent=2));print(json.dumps(D,indent=2),flush=True)
