"""Event-level humidity/inversion augmentation with exact external-year, region, month holdout.
All candidates fixed in advance. Mountain anchor computed across full eligible sampled grid
before restricting the Landsat evaluation subset. Airport target is separately observed low cloud."""
import glob
from pathlib import Path
import numpy as np,pandas as pd,rasterio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from hidden_v13_compare import COLS,metric_table
from hidden_v14_visible_anchor import redistribute_station
OUT=Path('results');OUT.mkdir(exist_ok=True)
INV=['inv','above_inv','below_inv','near_inv','strength']
FEATURES={'base':COLS,'rh':COLS+['rh'],'inv':COLS+INV,'both':COLS+['rh']+INV}
def read_shards(pattern):
    files=sorted(glob.glob(pattern,recursive=True))
    assert len(files)==24,(pattern,len(files))
    x=pd.concat([pd.read_csv(p,parse_dates=['utc']) for p in files],ignore_index=True)
    assert not x.duplicated(['station','utc']).any()
    return x
def merge_weather(d,w):
    n=len(d);d=d.merge(w,on=['station','utc'],how='left',validate='m:1')
    assert len(d)==n
    print('WEATHER COVERAGE',d[['rh']+INV].notna().mean().to_dict(),flush=True)
    assert d[['rh']+INV].notna().all().all()
    return d
def predict(d,target,panel):
    d=d.copy()
    d['yr']=d.utc.dt.year;d['month']=d.utc.dt.month
    d['fold']=d.area.map({a:i%5 for i,a in enumerate(sorted(d.area.unique()))})
    preds=list(FEATURES)
    for k in preds:d['p_'+k]=np.nan
    audit=[]
    for (yr,fold,mo),te in d.groupby(['yr','fold','month']):
        tr=d[(d.yr!=yr)&(d.fold!=fold)&(d.month!=mo)]
        if panel=='mountain':tr=tr[tr.hidden==0]
        assert not set(tr.area)&set(te.area) and not set(tr.yr)&set(te.yr) and not set(tr.month)&set(te.month)
        assert tr[target].nunique()==2
        for name,cols in FEATURES.items():
            mod=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1226).fit(tr[cols],tr[target])
            d.loc[te.index,'p_'+name]=mod.predict_proba(te[cols])[:,1]
        audit.append(dict(panel=panel,year=yr,fold=fold,month=mo,n_train=len(tr),n_test=len(te),train_areas=tr.area.nunique()))
        print('FOLD',panel,yr,fold,mo,len(tr),len(te),flush=True)
    assert d[['p_'+k for k in preds]].notna().all().all()
    pd.DataFrame(audit).to_csv(OUT/f'{panel}_fold_audit.csv',index=False)
    return d
def anchor(s):
    # Never use labels or restrict to proxy-station subset before this step.
    s=s.copy()
    for k in FEATURES:
        s['anchor_'+k]=redistribute_station(s,'raw_'+k,.5)
    return s
def scores(s,models,label,yr,ref,rows,pairs):
    a,b=metric_table(s,models,label,yr,ref);rows+=a;pairs+=b
    s.to_csv(OUT/f'{label}_{yr}_sites.csv')
def main():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    era=read_shards('era/**/era_*.csv.gz')
    rh=read_shards('rh/**/rh_*.csv.gz')
    inv=read_shards('inv/**/inv_*.csv.gz').rename(columns={'above':'above_inv','below':'below_inv'})
    w=rh.merge(inv,on=['station','utc'],validate='1:1')
    assert len(w)==len(rh)==len(inv)
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']).drop(columns=['fake','sat_p','sat_completed'])
    m=m.merge(era,on=['station','utc'],validate='1:1').merge(loc[['elev']],left_on='station',right_index=True,validate='m:1')
    m=merge_weather(m,w)
    m['yr']=m.utc.dt.year;m['hour']=m.utc.dt.hour;m['slot']=m.utc.dt.strftime('%m%d%H%M')
    oth=m[['station','yr','slot','hidden']].rename(columns={'yr':'other','hidden':'fake'})
    m['other']=4049-m.yr;m=m.merge(oth,on=['station','other','slot'],how='left',validate='1:1')
    assert m.fake.eq(1).any() and m.fake.eq(0).any()
    m=predict(m,'baseline','mountain')
    rows=[];pairs=[];event=[]
    raw=['raw_'+k for k in FEATURES];anch=['anchor_'+k for k in FEATURES]
    for yr,g in m[(m.hidden==0)&m.fake.notna()].groupby('yr'):
        g=g.copy();g['visible']=g.baseline.where(g.fake==0)
        h=g[g.fake==1]
        for k in FEATURES:
            event.append(dict(panel='artificial',year=yr,model=k,n=len(h),brier=brier_score_loss(h.baseline,h['p_'+k]),ap=average_precision_score(h.baseline,h['p_'+k])))
            g['raw_'+k]=np.where(g.fake,g['p_'+k],g.baseline)
        s=g.groupby('station')[['baseline','visible']+raw].mean().rename(columns={'baseline':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=30].dropna()
        assert len(s)>=1000
        scores(anchor(s),['visible']+raw+anch,'artificial',yr,'anchor_base',rows,pairs)
    g=m[m.hour==1].copy();g['visible']=g.baseline.where(g.hidden==0)
    for k in FEATURES:g['raw_'+k]=np.where(g.hidden,g['p_'+k],g.baseline)
    cols=['visible']+raw
    s=g.groupby(['station','month'])[cols].mean().dropna()
    s=s.groupby(level=0).filter(lambda a:len(a)==6).groupby(level=0).mean().join(loc[['area','elev']]).dropna()
    s=anchor(s)
    print('FULL GRID ANCHOR',len(s),s.area.nunique(),flush=True)
    ls=pd.read_csv('prior/station_metrics.csv');s['truth']=ls[ls.test=='landsat'].set_index('station').truth
    paths=list(Path('v13').rglob('kiri_slope_cloud_500m.tif'));assert len(paths)==1
    with rasterio.open(paths[0]) as src:
        assert src.descriptions[7]=='warm_1030'
        x=np.array(list(src.sample(zip(loc.lon,loc.lat),indexes=[8])),float).ravel();x[x==65535]=np.nan
    s['v13']=pd.Series(x*.0001,index=loc.index)
    scores(s,['v13','visible']+raw+anch,'landsat_proxy',0,'anchor_base',rows,pairs)
    # Independent instrument target: airport reports, not satellite pseudo-truth.
    a=pd.read_csv('pred/airport.csv.gz',parse_dates=['utc'])
    a=merge_weather(a,w)
    a=predict(a,'low','airport')
    for yr,g in a.groupby('yr'):
        g=g.copy();h=g[g.hidden==1]
        for k in FEATURES:
            event.append(dict(panel='airport_real_hidden',year=yr,model=k,n=len(h),brier=brier_score_loss(h.low,h['p_'+k]),ap=average_precision_score(h.low,h['p_'+k])))
            g['raw_'+k]=np.where(g.hidden,g['p_'+k],g.baseline)
        s=g.groupby('station')[['low','baseline']+raw].mean().rename(columns={'low':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=30]
        scores(s,['baseline']+raw,'airport_real',yr,'raw_base',rows,pairs)
    r=pd.DataFrame(rows);p=pd.DataFrame(pairs);e=pd.DataFrame(event)
    r.to_csv(OUT/'metrics.csv',index=False);p.to_csv(OUT/'paired.csv',index=False);e.to_csv(OUT/'event.csv',index=False)
    print(r.to_string(index=False),flush=True);print(e.to_string(index=False),flush=True);print(p.to_string(index=False),flush=True)
    assert set(e[e.panel=='airport_real_hidden'].year)=={2024,2025}
if __name__=='__main__':main()
