"""Fixed-model spatial transfer benchmark; uses frozen satellite matchup artifact."""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, mean_absolute_error
warnings.filterwarnings("ignore", category=RuntimeWarning)
SEED=20261226
RAW=['elev','terrain','mask','tau','radius','cth','vza','distance_km','month_sin','month_cos','hour','era']
PHYS=['dogma','micro','dogma_score','micro_score','lowcloud']
OUT=Path('treeout')
def features(d,cols):
    x=d[cols].astype(float).replace([np.inf,-np.inf], np.nan)
    # Fixed sentinel plus missingness; no global observed-target or feature fitting.
    return np.c_[x.fillna(-99999).to_numpy(),x.isna().to_numpy(dtype=float)]
def model(name,classification):
    if name=='hist':
        cls=HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        return cls(max_iter=150,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=5,learning_rate=.05,random_state=SEED)
    if name in ('rf','extra'):
        cls=({'rf':RandomForestClassifier,'extra':ExtraTreesClassifier} if classification else {'rf':RandomForestRegressor,'extra':ExtraTreesRegressor})[name]
        return cls(n_estimators=200,max_depth=8,min_samples_leaf=12,max_features=.7,random_state=SEED,n_jobs=2)
    if name=='lgbm':
        from lightgbm import LGBMClassifier,LGBMRegressor
        return (LGBMClassifier if classification else LGBMRegressor)(n_estimators=150,num_leaves=15,max_depth=5,min_child_samples=20,learning_rate=.05,reg_lambda=5,verbosity=-1,random_state=SEED,n_jobs=2)
    if name=='xgb':
        from xgboost import XGBClassifier,XGBRegressor
        return (XGBClassifier if classification else XGBRegressor)(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=5,reg_lambda=5,subsample=.8,colsample_bytree=.8,random_state=SEED,n_jobs=2)
    if name=='cat':
        from catboost import CatBoostClassifier,CatBoostRegressor
        return (CatBoostClassifier if classification else CatBoostRegressor)(iterations=150,depth=5,learning_rate=.05,l2_leaf_reg=5,verbose=False,random_seed=SEED,thread_count=2,allow_writing_files=False)
    raise ValueError(name)
def evaluate(d,task,models,scheme,arm):
    y=d['fog' if task=='fog' else 'cbh_obs'].to_numpy()
    group=d['block' if scheme=='space' else 'date'].to_numpy()
    if len(np.unique(group))<3 or len(d)<60 or (task=='fog' and (y.sum()<10 or (1-y).sum()<10)):
        return []
    group_splits=list(GroupKFold(n_splits=min(5,len(np.unique(group)))).split(d,y,group))
    if task=='fog' and any(y[tr].sum()<5 or (1-y[tr]).sum()<5 for tr,te in group_splits):return []
    cols=RAW+PHYS
    X={'raw':features(d,RAW),'physical':features(d,cols)}
    p={}
    # No truth, location coordinates, station IDs, visibility, or report type in features.
    if task=='fog':
        for k in ['dogma_score','micro_score','lowcloud','noaa_score','era_score']:
            p[k]=d[k].to_numpy()
        # Fixed probability reference is not asserted to be calibrated.
        ref=d.micro_score.to_numpy()
        off=np.clip(expit(ref/250),.001,.999)
    else:
        for k in ['dogma','micro','noaa','era']:p[k]=d[k].to_numpy()
        off=d.micro.to_numpy()
    for name in models:
        for variant in ('raw','physical','residual'):
            if variant=='residual' and arm!='micro_support':continue
            out=np.full(len(d),np.nan)
            for tr,te in group_splits:
                classification=task=='fog' and variant!='residual'
                m=model(name,classification)
                x=X['raw' if variant=='raw' else 'physical']
                train_y=y[tr] if variant!='residual' else y[tr]-off[tr]
                m.fit(x[tr],train_y)
                q=m.predict_proba(x[te])[:,1] if classification else m.predict(x[te])
                if variant=='residual':
                    q=q+off[te]
                    if task=='fog':q=np.clip(q,0,1)
                out[te]=q
            p[name+'_'+variant]=out
    results=d[['sid','date','block','elev','source']].copy()
    results['truth']=y;results['task']=task;results['scheme']=scheme;results['arm']=arm
    for k,v in p.items():results[k]=v
    return [results]
def metric(y,p,task):
    if task=='base':
        return {'mae':float(mean_absolute_error(y,p)), 'bias':float(np.mean(p-y))}
    if y.sum()<10 or (1-y).sum()<10:return {}
    return {'ap':float(average_precision_score(y,p)), 'auc':float(roc_auc_score(y,p))}
def summary(pred):
    scores=[];pairs=[]
    idcols={'sid','date','block','elev','source','truth','task','scheme','arm'}
    rng=np.random.default_rng(SEED)
    for (task,scheme,arm),q in pred.groupby(['task','scheme','arm']):
        cols=[c for c in q if c not in idcols and q[c].notna().any()]
        for stratum,s in [('all',q),('mountain',q[q.elev>=500]),('airport',q[q.source.isin(['IEM','NOAA'])])]:
            for m in cols:
                x=s.dropna(subset=[m])
                row=dict(task=task,scheme=scheme,arm=arm,stratum=stratum,model=m,n=len(x),sites=x.sid.nunique(),blocks=x.block.nunique(),dates=x.date.nunique(),positive_sites=x.loc[x.truth==1,'sid'].nunique() if task=='fog' else None,positives=int(x.truth.sum()) if task=='fog' else None)
                if len(x)>=30 and x.sid.nunique()>=3:
                    row.update(metric(x.truth.to_numpy(),x[m].to_numpy(),task))
                    if task=='fog' and m.endswith(('_raw','_physical','_residual')):
                        row['brier']=brier_score_loss(x.truth,x[m]);z=x.groupby('sid').agg(n=('truth','size'),obs=('truth','mean'),pred=(m,'mean'));z=z[z.n>=10];row['rank_sites']=len(z)
                        if len(z)>=5 and z.obs.nunique()>1 and z.pred.nunique()>1:row['site_rank']=spearmanr(z.obs,z.pred).statistic
                scores.append(row)
            # Same-row comparisons of incremental physical information and residual correction.
            combos=[(m,m.replace('_physical','_raw')) for m in cols if m.endswith('_physical')]
            combos += [(m,m.replace('_residual','_physical')) for m in cols if m.endswith('_residual')]
            combos += [(m,'micro_score' if task=='fog' else 'micro') for m in cols if m.endswith('_physical')]
            for m,b in combos:
                if b not in cols:continue
                x=s.dropna(subset=[m,b]).reset_index(drop=True)
                if len(x)<30 or x.sid.nunique()<3:continue
                yy=x.truth.to_numpy();a=x[m].to_numpy();bb=x[b].to_numpy()
                if task=='fog' and (yy.sum()<10 or (1-yy).sum()<10):continue
                def delta(ix):
                    y=yy[ix]
                    if task=='base':return np.mean(abs(a[ix]-y))-np.mean(abs(bb[ix]-y))
                    if y.sum()==0 or y.sum()==len(y):return np.nan
                    return average_precision_score(y,a[ix])-average_precision_score(y,bb[ix])
                row=dict(task=task,scheme=scheme,arm=arm,stratum=stratum,model=m,baseline=b,n=len(x),sites=x.sid.nunique(),positives=int(yy.sum()) if task=='fog' else None,delta=delta(np.arange(len(x))))
                # Both site and date block uncertainty, descriptive only.
                for block in ['sid','date']:
                    groups=list(x.groupby(block).indices.values())
                    if len(groups)<5:continue
                    vals=[delta(np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))])) for _ in range(200)]
                    if np.isfinite(vals).sum()>=100:row[block+'_lo'],row[block+'_hi']=np.nanquantile(vals,[.025,.975])
                pairs.append(row)
    return pd.DataFrame(scores),pd.DataFrame(pairs)
def main(path,models):
    OUT.mkdir(exist_ok=True)
    if not Path(path).is_file():
        (OUT/'summary.json').write_text(json.dumps({'status':'NO_MATCHED_ARTIFACT'}));return
    d=pd.read_csv(path)
    if d.empty:
        (OUT/'summary.json').write_text(json.dumps({'status':'EMPTY_MATCHUPS'}));return
    dt=pd.to_datetime(d.t,utc=True)
    d['date']=dt.dt.strftime('%Y-%m-%d');d['hour']=dt.dt.hour+dt.dt.minute/60
    d['month_sin']=np.sin(2*np.pi*(dt.dt.month-1)/12);d['month_cos']=np.cos(2*np.pi*(dt.dt.month-1)/12)
    # Deterministic ~100 km grid; no station identity shared across spatial folds.
    d['block']=(np.floor(d.lat*111/100).astype(int).astype(str)+'_'+np.floor(d.lon*111*np.cos(np.deg2rad(36))/100).astype(int).astype(str))
    d=d.drop_duplicates(['sid','obs_t'])
    assert d.groupby('sid').block.nunique().max()==1
    allpred=[];coverage=[]
    for task,truth,physical in [('base','cbh_obs','micro'),('fog','fog','micro_score')]:
        p=d[d[truth].notna()].copy()
        for arm,s in [('all_support',p),('micro_support',p[p[physical].notna()])]:
            coverage.append(dict(task=task,arm=arm,n=len(s),sites=s.sid.nunique(),mountain_sites=s.loc[s.elev>=500,'sid'].nunique(),positives=int(s[truth].sum()) if task=='fog' else None))
            for scheme in ['space','time']:
                allpred.extend(evaluate(s,task,models,scheme,arm))
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    if not allpred:
        (OUT/'summary.json').write_text(json.dumps({'status':'INSUFFICIENT_SUPPORT','coverage':coverage}));return
    pred=pd.concat(allpred,ignore_index=True);pred.to_csv(OUT/'oof.csv',index=False)
    scores,pairs=summary(pred);scores.to_csv(OUT/'scores.csv',index=False);pairs.to_csv(OUT/'paired.csv',index=False)
    (OUT/'summary.json').write_text(json.dumps({'status':'DESCRIPTIVE_PILOT','coverage':coverage,'warning':'Fixed hyperparameters; spatial and temporal tests separate, not joint. No product adoption; airport ceiling not mountain cloud base.'}))
    print(scores.to_string(index=False))
def test():
    # Synthetic plumbing check, not evidence of real performance.
    rng=np.random.default_rng(12);n=300
    d=pd.DataFrame({k:rng.normal(size=n) for k in set(RAW+PHYS+['noaa','noaa_score','era_score'])})
    d['sid']=np.repeat(['s'+str(i) for i in range(15)],20);d['block']=np.repeat(['b'+str(i) for i in range(5)],60)
    d['date']=np.tile([str(i) for i in range(20)],15);d['source']='IEM';d['elev']=600;d['fog']=(rng.random(n)<.2).astype(int);d['cbh_obs']=rng.normal(800,100,n)
    for task in ['fog','base']:
        p=evaluate(d,task,['hist'],'space','micro_support')[0];assert p.hist_physical.notna().all() and p.hist_residual.notna().all()
        s,a=summary(p);assert len(s)>0 and len(a)>0
    print('synthetic tests passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default='source/matched.csv');p.add_argument('--test',action='store_true');p.add_argument('--models',default='hist,rf,extra,lgbm,xgb,cat');a=p.parse_args()
    if a.test:test()
    else:main(a.input,a.models.split(','))
