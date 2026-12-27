"""Four-factor incremental ablation with strict outer year/month/region holdout.
Nested model selection uses only the training year and disjoint inner regions/months.
Satellite artificial masks and direct airport low-cloud reports are distinct targets."""
from pathlib import Path
from itertools import combinations
from math import factorial
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from hidden_v13_compare import metric_table
from hidden_v14_rank_transfer import shards,join,bounded
from hidden_v14_parcel_validate import BASE
OUT=Path('results');OUT.mkdir(exist_ok=True)
GROUPS={'Q':['up_q','up_flux','up_speed'],'W':['up_rise','up_w','up_barrier'],'L':['up_lcl_gap','up_saturated'],'I':['up_cap_gap']}
KEYS=list(GROUPS)
SUBS=[frozenset(x) for n in range(5) for x in combinations(KEYS,n)]
def name(s):return ''.join(k for k in KEYS if k in s) or 'base'
def cols(s):
    out=BASE+[x for k in KEYS if k in s for x in GROUPS[k]]
    if {'Q','W'}<=s:out+=['up_lift_moist']
    if {'W','I'}<=s:out+=['up_blocked']
    return out
def predict(tr,te,sub,target):
    features=[c for c in cols(sub) if c in tr and tr[c].notna().any()]
    model=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=5,early_stopping=False,random_state=1227)
    model.fit(tr[features],tr[target])
    return model.predict_proba(te[features])[:,1]
def sites(g,pred,mask,target,panel):
    ge=g[list(dict.fromkeys(['station','area','elev',target,'baseline']))].copy()
    ge['truth']=g[target];ge['visible']=g.baseline.where(~mask)
    for k,p in pred.items():ge['raw_'+k]=np.where(mask,p,g.baseline)
    cc=['truth','visible','elev']+['raw_'+k for k in pred]
    s=ge.groupby(['area','station'])[cc].mean().reset_index()
    s=s.dropna(subset=cc);s=s.groupby('area').filter(lambda x:len(x)>=5).reset_index(drop=True)
    s['yr']=0
    methods=[]
    for k in pred:
        raw='raw_'+k
        if panel=='mountain':
            s['shape']=.5*s.visible+.5*s[raw]
            # Same spatial shape, two independently pre-specified mean policies.
            s['halfmean']=.5*s.visible+.5*s[raw]
            for label,mean in [('fixed','visible'),('half','halfmean')]:
                key=label+'_'+k;s[key]=bounded(s,'shape',mean);methods.append(key)
        else:methods.append(raw)
    return s,methods
def macro(s,k):
    mae=(100*abs(s[k]-s.truth)).groupby(s.area).mean().mean()
    r=[spearmanr(t.truth,t[k]).statistic for _,t in s.groupby('area') if t.truth.nunique()>1 and t[k].nunique()>1]
    return float(mae),float(np.mean(r)) if r else np.nan
def choose(tr,target,panel):
    # Fixed split, with no access to outer test rows or labels.
    areas=sorted(tr.area.unique());months=sorted(tr.month.unique())
    valid_areas=set(areas[::3]);valid_months=set(months[::2])
    val=tr[tr.area.isin(valid_areas)&tr.month.isin(valid_months)].copy()
    fit=tr[~tr.area.isin(valid_areas)&~tr.month.isin(valid_months)].copy()
    mk='trainmask' if panel=='mountain' else 'hidden'
    fit=fit[fit[mk].eq(1)]
    if len(val)<50 or fit[target].nunique()<2:return 'base', 'fixed'
    assert not set(fit.area)&set(val.area) and not set(fit.month)&set(val.month)
    pred={name(sub):predict(fit,val,sub,target) for sub in SUBS}
    s,methods=sites(val,pred,val[mk].eq(1),target,panel)
    base='fixed_base' if panel=='mountain' else 'raw_base'
    if s.empty:return 'base','fixed'
    bm,br=macro(s,base)
    eligible=[]
    for k in methods:
        m,r=macro(s,k)
        if np.isfinite(r) and np.isfinite(br) and m<bm and r>br:
            eligible.append((m,-r,k))
    if not eligible:return 'base','fixed'
    k=min(eligible)[2];policy,sub=k.split('_',1)
    return sub,policy
def shapley(s,panel,year):
    prefix='fixed_' if panel=='mountain' else 'raw_'
    out=[]
    for area,t in s.groupby('area'):
        if len(t)<5:continue
        scores={sub:macro(t,prefix+name(sub)) for sub in SUBS}
        for k in KEYS:
            values=np.zeros(2)
            for sub in SUBS:
                if k in sub:continue
                w=factorial(len(sub))*factorial(3-len(sub))/factorial(4)
                delta=np.array(scores[sub|{k}])-np.array(scores[sub])
                values+=w*delta
            out.append(dict(panel=panel,year=year,area=area,factor=k,delta_mae=values[0],delta_rho=values[1]))
    return out
def run(d,panel):
    target='baseline' if panel=='mountain' else 'low'
    d=d.sort_values(['station','utc']).reset_index(drop=True)
    d['yr']=d.utc.dt.year;d['month']=d.utc.dt.month
    d['fold']=d.area.map({a:i%5 for i,a in enumerate(sorted(d.area.unique()))})
    if panel=='mountain':
        d['trainmask']=d.groupby(['station','yr','month']).hidden.transform(lambda x:np.roll(x.to_numpy(),3))
        d=d[d.hidden.eq(0)&d.fake.notna()].copy()
    names=[name(s) for s in SUBS]+['nested'];audit=[]
    for k in names:d['p_'+k]=np.nan
    d['mean_weight']=0.
    for (yr,fold,month),te in d.groupby(['yr','fold','month']):
        tr=d[(d.yr!=yr)&(d.fold!=fold)&(d.month!=month)]
        assert not set(tr.area)&set(te.area) and not set(tr.yr)&set(te.yr) and not set(tr.month)&set(te.month)
        sub,policy=choose(tr,target,panel)
        mk='trainmask' if panel=='mountain' else 'hidden'
        fit=tr[tr[mk].eq(1)]
        assert fit[target].nunique()==2
        for ss in SUBS:d.loc[te.index,'p_'+name(ss)]=predict(fit,te,ss,target)
        d.loc[te.index,'p_nested']=d.loc[te.index,'p_'+sub]
        d.loc[te.index,'mean_weight']=.5 if policy=='half' else 0.
        audit.append(dict(panel=panel,year=yr,fold=fold,month=month,chosen=sub,policy=policy,n_train=len(fit),n_test=len(te)))
        print('FOLD',audit[-1],flush=True)
    pd.DataFrame(audit).to_csv(OUT/f'{panel}_selection.csv',index=False)
    assert d[['p_'+k for k in names]].notna().all().all()
    rows=[];pairs=[];events=[];sh=[]
    for yr,g in d.groupby('yr'):
        mask=g.fake.eq(1) if panel=='mountain' else g.hidden.eq(1)
        pred={k:g['p_'+k].to_numpy() for k in names}
        if panel=='mountain':pred['prior']=g.sat_p.to_numpy()
        h=g[mask]
        for k in names:
            events.append(dict(panel=panel,year=yr,model=k,n=len(h),brier=brier_score_loss(h[target],h['p_'+k]),ap=average_precision_score(h[target],h['p_'+k])))
        s,methods=sites(g,pred,mask,target,panel)
        if panel=='mountain':
            # Apply training-selected mean strength, averaged across each held-out station's events.
            w=g.groupby(['area','station']).mean_weight.mean()
            w=s.set_index(['area','station']).index.map(w).to_numpy(float)
            s['selected_mean']=s.visible+w*(s.raw_nested-s.visible)
            s['shape']=.5*s.visible+.5*s.raw_nested
            s['nested_selected']=bounded(s,'shape','selected_mean');methods+=['nested_selected']
        base='fixed_base' if panel=='mountain' else 'raw_base'
        a,b=metric_table(s,methods,panel,yr,base);rows+=a;pairs+=b
        if panel=='mountain':
            a,b=metric_table(s,[k for k in methods if k!='fixed_prior']+['fixed_prior'],panel+'_vs_prior',yr,'fixed_prior');rows+=a;pairs+=b
        sh+=shapley(s,panel,yr)
        s.to_csv(OUT/f'{panel}_{yr}_sites.csv',index=False)
    return rows,pairs,events,sh
def main():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    era=shards('era','era_*.csv.gz');rh=shards('rh','rh_*.csv.gz')
    inv=shards('inv','inv_*.csv.gz').rename(columns={'above':'above_inv','below':'below_inv'})
    assert len(list(Path('upwind').rglob('parcel_*.csv.gz')))==12
    up=shards('upwind','parcel_*.csv.gz')
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']);m=m[m.utc.dt.hour.eq(1)].copy()
    m=join(join(join(join(m,era),rh),inv),up);m['elev']=m.station.map(loc.elev)
    rows,pairs,events,sh=run(m,'mountain')
    p=pd.read_csv('pred/airport.csv.gz',parse_dates=['utc']).merge(up,on=['station','utc'],validate='1:1')
    if len(p):
        p=join(join(p,rh),inv);p['elev']=p.station.map(loc.elev)
        if 'area' not in p:p['area']=p.station.map(loc.area)
        r,b,e,h=run(p,'airport');rows+=r;pairs+=b;events+=e;sh+=h
    for label,data in [('metrics',rows),('paired',pairs),('events',events),('shapley_area',sh)]:
        q=pd.DataFrame(data);q.to_csv(OUT/(label+'.csv'),index=False)
        if label=='metrics':print(q.to_string(index=False),flush=True)
    q=pd.DataFrame(sh);print('FACTOR CONTRIBUTIONS',q.groupby(['panel','year','factor'])[['delta_mae','delta_rho']].mean().to_string(),flush=True)
    ci=[];rng=np.random.default_rng(1227)
    for (panel,year,factor),g in q.groupby(['panel','year','factor']):
        for metric in ['delta_mae','delta_rho']:
            a=g[metric].dropna().to_numpy()
            if len(a)<3:continue
            b=a[rng.integers(0,len(a),(2000,len(a)))].mean(1)
            ci.append(dict(panel=panel,year=year,factor=factor,metric=metric,n=len(a),mean=a.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
    pd.DataFrame(ci).to_csv(OUT/'factor_bootstrap.csv',index=False)
    print(pd.DataFrame(ci).to_string(index=False),flush=True)
    # Paired area bootstrap, year-specific. Both outcomes must improve (CI excludes zero).
    rng=np.random.default_rng(1227);p=pd.DataFrame(pairs);rows=[]
    for (panel,year,model,baseline),g in p.groupby(['test','year','model','baseline']):
        x=g.set_index('metric')
        if {'mae_pp','macro_rho'}<=set(x.index):
            rows.append(dict(panel=panel,year=year,model=model,baseline=baseline,delta_mae=x.loc['mae_pp','area_delta'],delta_rho=x.loc['macro_rho','area_delta'],both_point=(x.loc['mae_pp','area_delta']<0 and x.loc['macro_rho','area_delta']>0),both_ci=(x.loc['mae_pp','hi']<0 and x.loc['macro_rho','lo']>0)))
    pd.DataFrame(rows).to_csv(OUT/'joint_gate.csv',index=False)
if __name__=='__main__':main()
