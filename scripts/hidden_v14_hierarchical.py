"""V1.4 candidate: calibrated ERA5 group mean + bounded tree redistribution.
No observed target from a held-out year, spatial fold or calendar month enters a fit.
The synthetic mask is observed in the other year; Landsat is only a spatial proxy.
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from hidden_v13_compare import physical, COLS, metric_table

OUT=Path('results')
OUT.mkdir(exist_ok=True)
MODELS=['raw_phys','raw_tree','raw_hybrid','cal_phys','hier_phys','hier_balanced','hier_no_terrain']
TERRAIN=['rise','barrier']

def fit_tree(train,test,cols):
    assert not set(train.yr)&set(test.yr)
    assert not set(train.area)&set(test.area)
    assert not set(train.month)&set(test.month)
    y=train.baseline
    assert y.nunique()==2
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1226).fit(train[cols],y).predict_proba(test[cols])[:,1]

def group_codes(g):
    return pd.factorize(pd.MultiIndex.from_frame(g[['area','utc']]),sort=False)[0]

def group_average(x,c):
    n=np.bincount(c)
    return np.bincount(c,weights=np.asarray(x))/n

def fit_physical(train):
    c=group_codes(train)
    a=group_average(train.physical,c)
    b=group_average(train.baseline,c)
    return IsotonicRegression(y_min=.001,y_max=.999,out_of_bounds='clip').fit(a,b,sample_weight=np.bincount(c))

def redistribute(tree,c,target):
    # Solve one monotone logit offset per mountain-area/time group. Exactly
    # preserve the prescribed group mean without using observed labels.
    logits=logit(np.clip(tree,1e-5,1-1e-5))
    low=np.full(len(target),-35.);high=np.full(len(target),35.)
    for _ in range(32):
        mid=(low+high)/2
        less=group_average(expit(logits+mid[c]),c)<target
        low=np.where(less,mid,low);high=np.where(less,high,mid)
    p=expit(logits+((low+high)/2)[c])
    assert np.max(abs(group_average(p,c)-target))<1e-6
    return p

def predict_mask(test,mask,cal,tree,noterrain):
    g=test.loc[mask].copy()
    out=pd.DataFrame(index=test.index,columns=MODELS,dtype=float)
    if g.empty:return out
    c=group_codes(g)
    p=g.physical.to_numpy()
    t=tree[mask];nt=noterrain[mask]
    q=cal.predict(group_average(p,c))
    bal=.5*(q+group_average(t,c))
    out.loc[g.index]=np.column_stack([p,t,.5*(p+t),q[c],redistribute(t,c,q),redistribute(t,c,bal),redistribute(nt,c,q)])
    return out

def main():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']).drop(columns=['fake','sat_p','sat_completed'])
    era=pd.concat([pd.read_csv(x,parse_dates=['utc']) for x in sorted(glob.glob('era/**/era_*.csv.gz',recursive=True))],ignore_index=True)
    assert not era.duplicated(['station','utc']).any()
    m=m.merge(era,on=['station','utc'],validate='1:1').merge(loc[['elev']],left_on='station',right_index=True,validate='m:1')
    m['yr']=m.utc.dt.year;m['month']=m.utc.dt.month;m['hour']=m.utc.dt.hour;m['slot']=m.utc.dt.strftime('%m%d%H%M')
    counterpart=m[['station','yr','slot','hidden']].rename(columns={'yr':'other','hidden':'fake'})
    m['other']=4049-m.yr;m=m.merge(counterpart,on=['station','other','slot'],how='left',validate='1:1')
    assert m.fake.eq(1).any() and m.fake.eq(0).any()
    m['fold']=m.area.map({a:i%5 for i,a in enumerate(sorted(m.area.unique()))})
    m['physical']=physical(m)
    assert m.physical.notna().all()
    print('FEATURES',list(m.columns),flush=True)
    print('SUPPORT',m.groupby('yr').agg(n=('station','size'),sites=('station','nunique'),areas=('area','nunique')),flush=True)
    for k in MODELS:
        m['real_'+k]=np.nan;m['fake_'+k]=np.nan
    audit=[]
    for (yr,fold,month),te in m.groupby(['yr','fold','month'],sort=True):
        tr=m[(m.yr!=yr)&(m.fold!=fold)&(m.month!=month)&(m.hidden==0)]
        t=fit_tree(tr,te,COLS)
        nt=fit_tree(tr,te,[k for k in COLS if k not in TERRAIN])
        cal=fit_physical(tr)
        for label,mask in [('real',te.hidden.eq(1).to_numpy()),('fake',(te.hidden.eq(0)&te.fake.eq(1)).to_numpy())]:
            pr=predict_mask(te,mask,cal,t,nt)
            m.loc[te.index,[label+'_'+k for k in MODELS]]=pr.to_numpy()
        audit.append(dict(year=yr,fold=fold,month=month,train_n=len(tr),test_n=len(te),train_areas=tr.area.nunique(),test_areas=te.area.nunique(),train_years=str(sorted(tr.yr.unique())),train_months=str(sorted(tr.month.unique()))))
        print('FOLD',yr,fold,month,len(tr),len(te),flush=True)
    pd.DataFrame(audit).to_csv(OUT/'fold_audit.csv',index=False)
    rows=[];pairs=[]
    for yr,g in m[(m.hidden==0)&m.fake.notna()].groupby('yr'):
        g=g.copy();g['zero']=np.where(g.fake,0,g.baseline);g['visible']=g.baseline.where(g.fake==0)
        for k in MODELS:
            assert g.loc[g.fake.eq(1),'fake_'+k].notna().all()
            g[k]=np.where(g.fake,g['fake_'+k],g.baseline)
        s=g.groupby('station')[['baseline','zero','visible']+MODELS].mean().rename(columns={'baseline':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=30]
        s.to_csv(OUT/f'artificial_{yr}_sites.csv')
        a,b=metric_table(s,['zero','visible']+MODELS,'artificial_strict',yr,'visible');rows+=a;pairs+=b
    # Exactly the same independent proxy sites / seasonal support as prior pilot.
    g=m[m.hour==1].copy();g['visible']=g.baseline.where(g.hidden==0)
    for k in MODELS:
        assert g.loc[g.hidden.eq(1),'real_'+k].notna().all()
        g[k]=np.where(g.hidden,g['real_'+k],g.baseline)
    cols=['baseline','visible']+MODELS
    s=g.groupby(['station','month'])[cols].mean().dropna()
    s=s.groupby(level=0).filter(lambda a:len(a)==6).groupby(level=0).mean().join(loc[['area','elev']])
    paths=list(Path('v13').rglob('kiri_slope_cloud_500m.tif'))
    assert len(paths)==1
    with rasterio.open(paths[0]) as src:
        assert src.descriptions[7]=='warm_1030'
        x=np.array(list(src.sample(zip(loc.lon,loc.lat),indexes=[8])),float).ravel()
        x[x==65535]=np.nan
    s['v13']=pd.Series(x*.0001,index=loc.index)
    ls=pd.read_csv('prior/station_metrics.csv');s['truth']=ls[ls.test=='landsat'].set_index('station').truth
    a,b=metric_table(s,cols+['v13'],'landsat_proxy_strict',0,'v13');rows+=a;pairs+=b
    s.to_csv(OUT/'landsat_sites.csv')
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print(pd.DataFrame(pairs).to_string(index=False),flush=True)
    assert {r['year'] for r in rows if r['test']=='artificial_strict'}=={2024,2025}
    assert any(r['test']=='landsat_proxy_strict' and r['n']>=250 for r in rows)

if __name__=='__main__':main()
