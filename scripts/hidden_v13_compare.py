"""Frozen V1.3 baseline, correct counterpart mask, physical+tree comparison."""
import glob,json
from pathlib import Path
import numpy as np,pandas as pd,rasterio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from scipy.stats import spearmanr
OUT=Path('results');OUT.mkdir(exist_ok=True)
CORE=['elev','hour','month','speed']
VERT=['under','near','lower','middle','above','upper']
COLS=CORE+VERT+['water_'+k for k in VERT]+['cb','contact','base_grid','no_base','zerr','rise','barrier']
def physical(d):
    # Maximum-overlap low cloud fraction proxy within 0–2 km AGL, not observed fog.
    return d[['near','lower','middle']].max(axis=1).clip(0,1)
def tree(train,test,target):
    assert set(train.yr).isdisjoint(test.yr) and set(train.area).isdisjoint(test.area)
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1226).fit(train[COLS],train[target]).predict_proba(test[COLS])[:,1]
def rho(a,b):
    return spearmanr(a,b).statistic if a.nunique()>1 and b.nunique()>1 else np.nan
def altitude_residual(s,c):
    z=s.elev.to_numpy(float);x=s[c].to_numpy(float);A=np.c_[np.ones(len(z)),z]
    return x-A@np.linalg.lstsq(A,x,rcond=None)[0]
def metric_table(s,models,label,year,base):
    s=s.dropna(subset=['truth','elev']+models);print('MATCH',label,year,len(s),s.area.nunique(),flush=True)
    if len(s)<3:return [],[]
    a=[];ranks=[]
    for area,t in s.groupby('area'):
        if len(t)<5:continue
        r={k:rho(t.truth,t[k]) for k in models}
        z={k:spearmanr(altitude_residual(t,'truth'),altitude_residual(t,k)).statistic for k in models}
        ranks.append(dict(area=area,n=len(t),**r,**{'elevadj_'+k:v for k,v in z.items()}))
    r=pd.DataFrame(ranks)
    for k in models:
        a.append(dict(test=label,year=year,model=k,n=len(s),areas=len(r),mae_pp=100*np.mean(abs(s[k]-s.truth)),bias_pp=100*np.mean(s[k]-s.truth),rho=rho(s.truth,s[k]),macro_rho=r[k].mean() if len(r) else np.nan,elevadj_rho=r['elevadj_'+k].mean() if len(r) else np.nan))
    pp=[];rng=np.random.default_rng(20261226)
    for k in models:
        if k==base:continue
        for name,delta in [('mae_pp',(100*(abs(s[k]-s.truth)-abs(s[base]-s.truth))).groupby(s.area).mean()),('macro_rho',r[k]-r[base] if len(r) else pd.Series(dtype=float)),('elevadj_rho',r['elevadj_'+k]-r['elevadj_'+base] if len(r) else pd.Series(dtype=float))]:
            delta=delta.dropna()
            if len(delta)<3:continue
            boot=delta.to_numpy()[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
            pp.append(dict(test=label,year=year,model=k,baseline=base,metric=name,area_delta=delta.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),areas=len(delta)))
    return a,pp
def main():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    paths=list(Path('v13').rglob('kiri_slope_cloud_500m.tif'))
    assert len(paths)==1,paths
    with rasterio.open(paths[0]) as src:
        assert src.descriptions[0]=='warm' and src.descriptions[7]=='warm_1030' and src.descriptions[15]=='warm_corrected'
        x=np.array(list(src.sample(zip(loc.lon,loc.lat),indexes=[1,8,16])),float);x[x==65535]=np.nan
        loc[['v13','v13_1030','v13_conditional']]=x*.0001
    airport=pd.read_csv('pred/airport.csv.gz'); airport['physical']=physical(airport);airport['hybrid']=.5*(airport.physical+airport.tree)
    prob=[];rows=[];pairs=[]
    for yr,g in airport.groupby('yr'):
        h=g[g.hidden==1]
        for k in ['physical','tree','hybrid','climate','baseline']:
            prob.append(dict(year=yr,model=k,n=len(h),sites=h.station.nunique(),brier=brier_score_loss(h.low,h[k]),ap=average_precision_score(h.low,h[k])))
        for k in ['physical','hybrid']:g[k]=np.where(g.hidden,g[k],g.baseline)
        s=g.groupby('station')[['low','baseline','tree','physical','hybrid']].mean().rename(columns={'low':'truth'}).join(loc[['area','elev','v13','v13_conditional']]);s=s.loc[g.groupby('station').size()>=30]
        a,b=metric_table(s,['baseline','tree','physical','hybrid','v13','v13_conditional'],'airport',yr,'v13');rows+=a;pairs+=b
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']).drop(columns=['fake','sat_p','sat_completed'])
    era=pd.concat([pd.read_csv(x,parse_dates=['utc']) for x in sorted(glob.glob('era/**/era_*.csv.gz',recursive=True))],ignore_index=True)
    assert len(era)>0 and not era.duplicated(['station','utc']).any()
    m=m.merge(era,on=['station','utc'],validate='1:1').merge(loc[['elev']],left_on='station',right_index=True,validate='m:1')
    m['yr']=m.utc.dt.year;m['month']=m.utc.dt.month;m['hour']=m.utc.dt.hour;m['slot']=m.utc.dt.strftime('%m%d%H%M')
    # Exact counterpart observation mask, not an inferred or random cloud label.
    ref=m[['station','yr','slot','hidden']].rename(columns={'yr':'other','hidden':'fake'})
    m['other']=4049-m.yr;m=m.merge(ref,on=['station','other','slot'],how='left',validate='1:1')
    print('MASK_SUPPORT',m.groupby('yr').fake.agg(['count','mean']).to_string(),flush=True)
    assert m.fake.eq(1).any() and m.fake.eq(0).any()
    m['fold']=m.area.map({a:i%5 for i,a in enumerate(sorted(m.area.unique()))});m['physical']=physical(m);m['sat_p']=np.nan
    for yr in [2024,2025]:
        for fold in sorted(m.fold.unique()):
            tr=m[(m.yr!=yr)&(m.fold!=fold)&(m.hidden==0)]
            te=(m.yr==yr)&(m.fold==fold)
            m.loc[te,'sat_p']=tree(tr,m[te],'baseline')
    assert m.sat_p.notna().all()
    m['hybrid_p']=.5*(m.physical+m.sat_p)
    m['quarter_p']=.75*m.sat_p+.25*m.physical
    for yr,g in m[(m.hidden==0)&m.fake.notna()].groupby('yr'):
        g=g.copy();g['zero']=np.where(g.fake,0,g.baseline);g['visible']=g.baseline.where(g.fake==0)
        for k,p in [('physical_fill','physical'),('tree_fill','sat_p'),('hybrid_fill','hybrid_p'),('quarter_fill','quarter_p')]:
            g[k]=np.where(g.fake,g[p],g.baseline)
        s=g.groupby('station')[['baseline','zero','visible','physical_fill','tree_fill','hybrid_fill','quarter_fill']].mean().rename(columns={'baseline':'truth'}).join(loc[['area','elev']]);s=s.loc[g.groupby('station').size()>=30]
        a,b=metric_table(s,['zero','visible','physical_fill','tree_fill','hybrid_fill','quarter_fill'],'artificial',yr,'zero');rows+=a;pairs+=b
    # Real high cloud: no hidden truth. Landsat is a spatial proxy only; compare same sites and hours.
    g=m[m.hour==1].copy();g['visible']=g.baseline.where(g.hidden==0)
    for k,p in [('physical_completed','physical'),('tree_completed','sat_p'),('hybrid_completed','hybrid_p'),('quarter_completed','quarter_p')]:
        g[k]=np.where(g.hidden,g[p],g.baseline)
    cols=['baseline','visible','ground_completed','physical_completed','tree_completed','hybrid_completed','quarter_completed']
    s=g.groupby(['station','month'])[cols].mean().dropna()
    s=s.groupby(level=0).filter(lambda a:len(a)==6).groupby(level=0).mean().join(loc[['area','elev','v13_1030']])
    ls=pd.read_csv('prior/station_metrics.csv');ls=ls[ls.test=='landsat'].set_index('station')
    s['truth']=ls.truth
    # fixed shrinkage between visible conditional frequency and model-completed frequency
    s['half_shrink']=.5*(s.visible+s.hybrid_completed)
    a,b=metric_table(s,cols+['half_shrink','v13_1030'],'landsat_proxy',0,'v13_1030');rows+=a;pairs+=b
    s.to_csv(OUT/'mountain_landsat_sites.csv')
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False);pd.DataFrame(prob).to_csv(OUT/'airport_hidden.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(prob).to_string(index=False))
    assert {r['year'] for r in rows if r['test']=='artificial'}=={2024,2025}
if __name__=='__main__':main()
