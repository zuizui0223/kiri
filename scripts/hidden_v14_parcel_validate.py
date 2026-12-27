"""Blocked event and spatial-frequency comparisons for physically motivated upstream features."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from hidden_v13_compare import COLS,metric_table
from hidden_v14_rank_transfer import shards,join,bounded
OUT=Path('results');OUT.mkdir(exist_ok=True)
BASE=COLS+['rh','inv','above_inv','below_inv','near_inv','strength']
FLUX=['up_q','up_flux','up_speed','up_w','up_lift_moist']
PARCEL=['up_lcl_gap','up_cap_gap','up_barrier','up_saturated','up_blocked','up_rise']
MODELS={'base':BASE,'flux':BASE+FLUX,'parcel':BASE+PARCEL,'all':BASE+FLUX+PARCEL}
def run(d,panel):
    target='baseline' if panel=='mountain' else 'low'
    d=d.copy().sort_values(['station','utc']).reset_index(drop=True)
    d['yr']=d.utc.dt.year;d['month']=d.utc.dt.month
    d['fold']=d.area.map({a:i%5 for i,a in enumerate(sorted(d.area.unique()))})
    if panel=='mountain':
        d['trainmask']=d.groupby(['station','yr','month']).hidden.transform(lambda x:np.roll(x.to_numpy(),3))
        d=d[d.hidden.eq(0)&d.fake.notna()].copy()
    for k in MODELS:d['p_'+k]=np.nan
    audit=[]
    for (yr,fold,month),te in d.groupby(['yr','fold','month']):
        tr=d[(d.yr!=yr)&(d.fold!=fold)&(d.month!=month)]
        assert set(tr.area).isdisjoint(te.area) and set(tr.yr).isdisjoint(te.yr) and set(tr.month).isdisjoint(te.month)
        tr=tr[tr.trainmask.eq(1)] if panel=='mountain' else tr[tr.hidden.eq(1)]
        if tr[target].nunique()<2:raise ValueError((panel,yr,fold,month,'training classes'))
        for k,cols in MODELS.items():
            cols=[x for x in cols if x in tr and tr[x].notna().any()]
            model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=5,early_stopping=False,random_state=1227)
            model.fit(tr[cols],tr[target])
            d.loc[te.index,'p_'+k]=model.predict_proba(te[cols])[:,1]
        audit.append(dict(panel=panel,year=yr,fold=fold,month=month,n_train=len(tr),n_test=len(te)))
    pd.DataFrame(audit).to_csv(OUT/f'{panel}_folds.csv',index=False)
    assert d[['p_'+k for k in MODELS]].notna().all().all()
    rows=[];pairs=[];events=[]
    for yr,g in d.groupby('yr'):
        g=g.copy();mask=g.fake.eq(1) if panel=='mountain' else g.hidden.eq(1)
        h=g[mask]
        g['visible']=g.baseline.where(~mask)
        g['truth']=g[target]
        for k in MODELS:
            events.append(dict(panel=panel,year=yr,model=k,n=len(h),brier=brier_score_loss(h[target],h['p_'+k]),ap=average_precision_score(h[target],h['p_'+k])))
            g['raw_'+k]=np.where(mask,g['p_'+k],g.baseline)
        raw=['raw_'+k for k in MODELS]
        cols=['truth','visible','elev']+raw
        if panel=='mountain':
            g['raw_prior']=np.where(mask,g.sat_p,g.baseline);cols+=['raw_prior']
        s=g.groupby(['area','station'])[cols].mean().reset_index()
        n=g.groupby(['area','station']).size()
        s=s[s.set_index(['area','station']).index.map(n)>=15].copy()
        s=s.dropna(subset=cols);s['yr']=yr
        methods=raw.copy();base='raw_base'
        if panel=='mountain':
            for k in list(MODELS)+['prior']:
                s['shape_'+k]=.5*s.visible+.5*s['raw_'+k]
                s['anchor_'+k]=bounded(s,'shape_'+k,'visible')
            methods+=['anchor_'+k for k in list(MODELS)+['prior']];base='anchor_base'
        a,b=metric_table(s,methods,panel,yr,base);rows+=a;pairs+=b
        s.to_csv(OUT/f'{panel}_{yr}_sites.csv',index=False)
    return rows,pairs,events
def main():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    era=shards('era','era_*.csv.gz');rh=shards('rh','rh_*.csv.gz')
    inv=shards('inv','inv_*.csv.gz').rename(columns={'above':'above_inv','below':'below_inv'})
    up=shards('upwind','parcel_*.csv.gz')
    print('NEW UPWIND SAMPLES',len(up),'distinct grid fraction',up.up_cell_changed.mean(),flush=True)
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']);m=m[m.utc.dt.hour.eq(1)].copy()
    m=join(join(join(join(m,era),rh),inv),up);m['elev']=m.station.map(loc.elev)
    rows,pairs,events=run(m,'mountain')
    # Airport: only exact overlapping timestamps, directly observed low cloud, not mountain fog.
    p=pd.read_csv('pred/airport.csv.gz',parse_dates=['utc'])
    p=p.merge(up,on=['station','utc'],validate='1:1')
    p=join(join(p,rh),inv);p['elev']=p.station.map(loc.elev)
    if 'area' not in p:p['area']=p.station.map(loc.area)
    print('AIRPORT OVERLAP',len(p),p.station.nunique(),flush=True)
    if len(p)>0:
        r,b,e=run(p,'airport');rows+=r;pairs+=b;events+=e
    for name,x in [('metrics',rows),('paired',pairs),('events',events)]:
        q=pd.DataFrame(x);q.to_csv(OUT/(name+'.csv'),index=False);print(q.to_string(index=False),flush=True)
if __name__=='__main__':main()
