"""Held-site and held-year tests for fog reports on common observation rows."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from scripts.lee_obs_data import MODELS,TARGETS,load

SEED=2718
COMPARISONS=[('static','ordered'),('weather','ordered'),('static','profile'),
             ('profile','ordered'),('opposite','ordered'),('weather','static')]


def fit_predict(data,target):
    a=data.loc[data[target].notna()]
    train=a[a.year==2019]
    test=a[a.year!=2019]
    assert test.year.nunique()==1
    assert set(train.station).isdisjoint(test.station)
    cols=['station','slot_index','sector','temp_c','relief_m','close_'+target,'explicit_'+target,target]
    scores=test[cols].copy().reset_index(drop=True)
    scores.columns=['station','slot_index','sector','temp_c','relief_m','close','explicit','y']
    for name,keys in MODELS.items():
        model=HistGradientBoostingClassifier(max_iter=60,learning_rate=.1,max_leaf_nodes=15,
              min_samples_leaf=50,l2_regularization=1.,early_stopping=False,random_state=SEED)
        with threadpool_limits(limits=2):
            model.fit(train[keys],train[target].astype(int))
            scores[name]=model.predict_proba(test[keys])[:,1]
    return scores


def skill(a):
    n=len(a)
    y=a.y.to_numpy(dtype=int)
    p=int(y.sum())
    res=dict(n=n,positive=p,observed=p/n,auc_eligible=int(min(p,n-p)>=10))
    for model in MODELS:
        pred=a[model].to_numpy()
        res[model+'_mean']=pred.mean()
        res[model+'_brier']=np.mean((pred-y)**2)
        res[model+'_auc']=roc_auc_score(y,pred) if min(p,n-p)>=10 else np.nan
    return res


def evaluation_groups(v):
    return {'all':v,'relief300':v[v.relief_m>=300],'distance500':v[v.close],
            'explicit':v[v.explicit],'above_freezing':v[v.temp_c>0]}


def paired(values):
    v=np.array(values,float)
    v=v[np.isfinite(v)]
    result=dict(sites=len(v),greater=int((v>0).sum()),lower=int((v<0).sum()))
    if len(v):
        result.update(delta=v.mean(),median=np.median(v))
    if len(v)>1:
        rng=np.random.default_rng(SEED)
        boot=v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
        omit=(v.sum()-v)/(len(v)-1)
        lo,hi=np.quantile(boot,[.025,.975])
        result.update(lo=lo,hi=hi,omit_lo=omit.min(),omit_hi=omit.max())
    return result


def summarize(scores,target):
    sites,pooled,contrast=[],[],[]
    for group,a in evaluation_groups(scores).items():
        hdr=dict(target=target,subset=group)
        if a.empty:continue
        r=pd.DataFrame([dict(station=s,relief_m=rows.relief_m.iloc[0],**hdr,**skill(rows))
                        for s,rows in a.groupby('station',sort=True)])
        sites.extend(r.to_dict('records'))
        pooled.append(dict(**hdr,weight='row',stations=len(r),**skill(a)))
        common=dict(**hdr,weight='station',n=int(r.n.sum()),positive=int(r.positive.sum()),
                    observed=r.observed.mean(),stations=len(r),auc_eligible=int(r.auc_eligible.sum()))
        for field in ['auc','brier','mean']:
            for model in MODELS:
                key=model+'_'+field
                common[key]=r[key].mean()
        pooled.append(common)
        for before,after in COMPARISONS:
            for metric in ['auc','brier']:
                diff=r[after+'_'+metric]-r[before+'_'+metric]
                contrast.append(dict(**hdr,before=before,after=after,metric=metric,**paired(diff)))
    return sites,pooled,contrast


def run(frame,dest,save=None):
    collected=[[],[],[]]
    for target in TARGETS:
        p=fit_predict(frame,target)
        if save:
            save.mkdir(exist_ok=True,parents=True)
            p.to_csv(save/f'predictions_{target}.csv.gz',index=False,float_format='%.10g')
        tables=summarize(p,target)
        for tab,rows in zip(collected,tables):tab.extend(rows)
        print([r for r in tables[1] if r['subset']=='all'],flush=True)
    for name,rows in zip(['sites','scores','contrasts'],collected):
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False,float_format='%.10f')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--predictions',type=Path)
    ap.add_argument('--year',type=int,choices=[2021,2023],default=2023)
    args=ap.parse_args()
    data=load(args.src,args.dest,args.year)
    dest=args.dest/'repeat2021' if args.year==2021 else args.dest
    run(data,dest,args.predictions)
