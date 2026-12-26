"""Frozen physical-group ablation + true held-out month transfer."""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error, brier_score_loss
from dogma_regime_moe import NEW, BASE, learner, matrix
GROUPS={'inversion':['inv_strength','inv_depth','inv_gradient'],
        'cold':['cold_inflow','cold_outlet','cold_retention','radiative_cold'],
        'windterrain':['windward_relief','uplift_proxy']}
ARMS=['full','no_inversion','no_cold','no_windterrain']
OUT=Path('ablationout')
def weights(d,arm):
    inv=expit(d.inv_strength.to_numpy()/2) if arm!='no_inversion' else .5
    cold=expit(d.radiative_cold.to_numpy()/20) if arm!='no_cold' else .5
    rad=np.broadcast_to(inv*cold,len(d));adv=expit((d.advective_proxy.to_numpy()-2)/2)
    oro=expit((d.uplift_proxy.to_numpy()-.03)/.04) if arm!='no_windterrain' else np.full(len(d),.5)
    w=np.clip(np.c_[rad,adv,oro],.05,1)
    return w/w.sum(1,keepdims=True)
def load(root,task):
    files=glob.glob(root+'/**/features.csv.gz',recursive=True)
    if not files:return pd.DataFrame(),{'files':[]}
    d=pd.concat([pd.read_csv(f,dtype={'sid':str}) for f in files],ignore_index=True)
    d=d.drop_duplicates(['sid','t']);t=pd.to_datetime(d.t,utc=True)
    d['month']=t.dt.strftime('%Y-%m');d['date']=t.dt.strftime('%Y-%m-%d')
    d['block']=np.floor(d.lat*111/100).astype(int).astype(str)+'_'+np.floor(d.lon*111*.81/100).astype(int).astype(str)
    target='fog' if task=='fog' else 'cbh_obs'
    info={'files':files,'rows':len(d),'months':sorted(d.month.unique()),'missing':{c:int(d[c].isna().sum()) for c in NEW}}
    d=d.dropna(subset=NEW+[target]).reset_index(drop=True)
    info.update(complete=len(d),sites=d.sid.nunique(),mountain=int((d.elev>=500).sum()),positives=int(d[target].sum()) if task=='fog' else None)
    return d,info
def fit_predict(train,test,raw,task,models):
    fog=task=='fog';y=train['fog' if fog else 'cbh_obs'].to_numpy()
    if len(train)<60 or (fog and (y.sum()<10 or (1-y).sum()<10)):return {}
    result={}
    def fit(name,cols,sw=None):
        m=learner(name,fog);m.fit(matrix(train,cols),y,sample_weight=sw)
        x=matrix(test,cols)
        return m.predict_proba(x)[:,1] if fog else m.predict(x)
    for name in models:
        result[name+'_base']=fit(name,raw)
        for arm in ARMS:
            gone=GROUPS.get(arm.removeprefix('no_'),[])
            cols=raw+[c for c in NEW if c not in gone]
            assert not set(gone)&set(cols)
            result[name+'_single_'+arm]=fit(name,cols)
            w=weights(train,arm);v=weights(test,arm)
            ps=np.stack([fit(name,cols,w[:,k]/w[:,k].mean()) for k in range(3)],axis=1)
            result[name+'_moe_'+arm]=np.sum(ps*v,axis=1)
            if arm=='full':result[name+'_equal_full']=ps.mean(1)
        if not fog:
            result[name+'_legacy_raw']=fit(name,[c for c in raw if c not in ['dogma','micro','dogma_score','micro_score','lowcloud']])
    return result
def evaluate(d,task,models,scheme):
    truth='fog' if task=='fog' else 'cbh_obs';fog=task=='fog';rng=np.random.default_rng(71);scores=[];paired=[]
    for name,s in [('all',d),('mountain',d[d.elev>=500])]+[(str(j),x) for j,x in d.groupby('month')]:
        y=s[truth].to_numpy(); n=len(y);positive=int(y.sum()) if fog else None
        if n<30 or s.sid.nunique()<3 or (fog and (positive<10 or n-positive<10)):continue
        def metric(y,p):return average_precision_score(y,p) if fog else mean_absolute_error(y,p)
        for c in [k for k in s if any(k.startswith(m+'_') for m in models)]:
            p=s[c].to_numpy()
            if not np.isfinite(p).all():continue
            row=dict(scheme=scheme,stratum=name,model=c,n=n,sites=s.sid.nunique(),positives=positive,metric=metric(y,p))
            if fog:
                row.update(auc=roc_auc_score(y,p),brier=brier_score_loss(y,p))
                st=s.groupby('sid').agg(n=(truth,'size'),obs=(truth,'mean'),p=(c,'mean'));st=st[st.n>=10]
                if len(st)>=5 and st.obs.nunique()>1:row['site_rank']=spearmanr(st.obs,st.p).statistic
            scores.append(row)
        for m in models:
            pairs=[(m+'_single_full',m+'_base'),(m+'_moe_full',m+'_base'),(m+'_moe_full',m+'_single_full'),(m+'_moe_full',m+'_equal_full')]
            pairs += [(m+'_'+a+'_full',m+'_'+a+'_'+j) for a in ['single','moe'] for j in ARMS[1:]]
            for a,b in pairs:
                if a not in s or b not in s:continue
                pa=s[a].to_numpy();pb=s[b].to_numpy()
                if not np.isfinite(pa+pb).all():continue
                def delta(ix):
                    yy=y[ix]
                    if fog and (yy.sum()==0 or yy.sum()==len(yy)):return np.nan
                    return metric(yy,pa[ix])-metric(yy,pb[ix])
                row=dict(scheme=scheme,stratum=name,model=a,baseline=b,n=n,delta=delta(np.arange(n)))
                if name in ['all','mountain']:
                    for block in ['sid','date']:
                        ix=list(s.groupby(block).indices.values())
                        if len(ix)<5:continue
                        val=[delta(np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])) for _ in range(100)]
                        if np.isfinite(val).sum()>=50:row[block+'_lo'],row[block+'_hi']=np.nanquantile(val,[.025,.975])
                paired.append(row)
    return scores,paired
def main(task,trainroot,testroot,models,mode):
    OUT.mkdir(exist_ok=True);d,info=load(trainroot,task);q,tinfo=load(testroot,task)
    summary={'task':task,'train':info,'test':tinfo,'mode':mode};rows=[];pairs=[];preds=[]
    if len(d):
        skip=set(NEW+['sid','lat','lon','t','date','month','block','hourkey','fog','cbh_obs','visibility'])
        raw=[k for k in d if k not in skip and pd.api.types.is_numeric_dtype(d[k])] if task=='fog' else BASE
        truth='fog' if task=='fog' else 'cbh_obs'
        if mode in ['cv','both'] and d.block.nunique()>=3:
            for scheme in ['block','date']:
                if d[scheme].nunique()<3:continue
                out=[]
                for tr,te in GroupKFold(min(5,d[scheme].nunique())).split(d,groups=d[scheme]):
                    a,b=d.iloc[tr],d.iloc[te];p=fit_predict(a,b,raw,task,models)
                    if not p:break
                    out.append(b.assign(**p))
                else:
                    s=pd.concat(out);r,p=evaluate(s,task,models,scheme);rows+=r;pairs+=p;preds.append(s)
        if mode in ['transfer','both'] and len(q):
            assert not set(d.month)&set(q.month),'Month leakage'
            assert set(raw).issubset(q.columns)
            p=fit_predict(d,q,raw,task,models)
            if p:
                s=q.assign(**p);r,p=evaluate(s,task,models,'heldout_month');rows+=r;pairs+=p;preds.append(s)
    summary['status']='DESCRIPTIVE_PILOT' if rows else 'INSUFFICIENT_SUPPORT'
    (OUT/'summary.json').write_text(json.dumps(summary));pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    print(json.dumps(summary),flush=True);print(pd.DataFrame(rows).to_string(index=False),flush=True);print(pd.DataFrame(pairs).to_string(index=False),flush=True)
def test():
    r=np.random.default_rng(7);n=180
    d=pd.DataFrame({k:r.uniform(0,5,n) for k in NEW+['x']});d['fog']=(r.random(n)<.25).astype(int);d['cbh_obs']=r.normal(1000,100,n)
    for arm in ARMS:assert np.allclose(weights(d,arm).sum(1),1)
    for task in ['fog','base']:
        p=fit_predict(d.iloc[:120],d.iloc[120:],['x'],task,['hist']);assert len(p)>=10 and all(np.isfinite(v).all() for v in p.values())
    print('ablation test passed')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--task',choices=['fog','ceiling'],default='ceiling');a.add_argument('--train',default='train');a.add_argument('--test-root',default='holdout');a.add_argument('--models',default='xgb,cat');a.add_argument('--mode',choices=['cv','transfer','both'],default='both');a.add_argument('--test',action='store_true');b=a.parse_args()
    if b.test:test()
    else:main(b.task,b.train,b.test_root,b.models.split(','),b.mode)
