"""Calibrate an unchanged XGB occurrence rank on external Japanese highland observations."""
from __future__ import annotations
import argparse,collections,concurrent.futures,csv,hashlib,io,json,math,time,urllib.error,urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit,logit
from xgboost import XGBClassifier
import compare_fog as prior
from fog_observations import COLUMNS,series

YEARS=(2008,2013,2019,2022,2024)
AUX={'nikko':('476900',),'fuji':('476400',),'nagano_east':('476220',),
     'central_alps':('476170','476180','476200','476370')}
KYUSHU={'aso':'478210','unzen':'478180'}
NOAA='https://noaa-global-hourly-pds.s3.amazonaws.com'
XGB_ARGS=dict(n_estimators=220,max_depth=3,learning_rate=.045,min_child_weight=8,reg_lambda=8,subsample=.85,
              colsample_bytree=.85,tree_method='hist',n_jobs=3,random_state=20261221,eval_metric='logloss')

def allowed(test_region,test_year,candidate_region,candidate_year):
    return test_region!=candidate_region and test_year!=candidate_year

def apply_offset(p,delta):
    return expit(logit(np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6))+delta)

def offset(p,y,w):
    target=float(np.average(y,weights=w))
    assert 0<target<1
    return float(brentq(lambda d:float(np.average(apply_offset(p,d),weights=w))-target,-40,40))

def fetch_aux(pair):
    st,yr=pair;sid=st+'99999';uri=f'{NOAA}/{yr}/{sid}.csv'
    for k in range(3):
        try:
            with urllib.request.urlopen(uri,timeout=35) as f:b=f.read()
            if not b.startswith(b'"STATION","DATE"'):raise ValueError('unexpected NOAA header')
            rows=list(series(io.StringIO(b.decode('utf-8')),sid,yr,'external_highland'))
            return rows,dict(site=st,year=yr,url=uri,status='ok',sha256=hashlib.sha256(b).hexdigest())
        except urllib.error.HTTPError as e:
            if e.code in (403,404):return [],dict(site=st,year=yr,url=uri,status='not_available',error=str(e))
            if k==2:return [],dict(site=st,year=yr,url=uri,status='failed',error=str(e))
        except Exception as e:
            if k==2:return [],dict(site=st,year=yr,url=uri,status='failed',error=str(e))
        time.sleep(k+1)

def numeric_geography(frame):
    """Normalise NOAA metadata parsed by csv.DictReader before concatenation."""
    out=frame.copy()
    for name in ('lat','lon','elev'):
        out[name]=pd.to_numeric(out[name],errors='coerce')
    return out

def external():
    sites={s:k for k,v in AUX.items() for s in v}
    blocks=[];audit=[]
    with concurrent.futures.ThreadPoolExecutor(6) as p:
        for rows,a in p.map(fetch_aux,[(s,yr) for s in sites for yr in YEARS]):
            audit.append(a)
            if rows:blocks.append(pd.DataFrame(rows,columns=COLUMNS))
            print('external NOAA',a['site'],a['year'],a['status'],flush=True)
    Path('out/external_sources.json').write_text(json.dumps(audit,indent=2))
    if not blocks:raise RuntimeError('No external mountain observation tables')
    d=pd.concat(blocks,ignore_index=True)
    d=numeric_geography(d.rename(columns={'latitude_archive':'lat','longitude_archive':'lon','elevation_archive_m':'elev'}))
    d['site']=d.station_id.str[:6];d['region']=d.site.map(sites);assert d.region.notna().all()
    d['utc']=pd.to_datetime(d.time_utc,utc=True);d['period']=d.utc.dt.year
    d['y']=prior.prepare_labels(d.label)
    # Coverage (not number of positives) controls which site-years can enter the scientific panel.
    usable=d[d.y.notna()].groupby(['site','period']).size().rename('labelled_hours').reset_index()
    d=d.merge(usable.query('labelled_hours>=500'),on=['site','period'],how='inner',validate='many_to_one')
    assert not d.duplicated(['site','utc']).any()
    return d

def scored_metrics(g):
    # All d rows are fixed retrospective sampled labels. Within-fold scores avoid reinterpreting
    # cross-year rank changes after different intercepts are assigned to different folds.
    metrics=prior.split_metrics(g)
    ap=[];wt=[]
    for _,f in g.groupby(['experiment','test_region','period']):
        if f.y.nunique()==2:
            ap.append(float(prior.average_precision_score(f.y,f.prob)));wt.append(len(f))
    return dict(metrics,within_fold_ap_weighted=float(np.average(ap,weights=wt)) if ap else None,
                folds_ap=len(ap))

def control_contrast(x):
    q=x.pivot(index=['site','period','test_region','utc','y'],columns='model',values='prob').reset_index()
    a=q.groupby(['site','period','test_region']).agg(y=('y','mean'),raw=('raw_xgb','mean'),offset=('external_siteyear_offset','mean'),constant=('training_constant','mean')).reset_index()
    a['delta']=100*(abs(a.y-a.raw)-abs(a.y-a.offset))
    return dict(site_year_gain_mean_pp=float(a.delta.mean()),site_year_gain_vs_fit_const_pp=float((100*(abs(a.y-a.constant)-abs(a.y-a.offset))).mean()),
                improved_site_years=int((a.delta>0).sum()),site_years=len(a),
                by_region={k:dict(gain_pp=float(g.delta.mean()),site_years=len(g)) for k,g in a.groupby('test_region')})

def run(f):
    base=f[(f.source=='kyushu')&(f.role!='mountain')].copy()
    cal0=f[f.source=='external'].copy()
    hold=f[(f.source=='kyushu')&(f.role=='mountain')].copy()
    assert not set(cal0.site)&set(base.site) and not set(cal0.site)&set(hold.site)
    assert not set(base.site)&set(hold.site)
    folds=[]
    for e,d in [('kyushu_unzen_aso',hold),('external_region_cv',cal0)]:
        for rg,yr in d[['region','period']].drop_duplicates().sort_values(['region','period']).itertuples(index=False,name=None):
            folds.append((e,rg,int(yr),d[(d.region==rg)&(d.period==yr)]))
    results=[];receipts=[]
    model_cache={}
    for exp,rg,yr,te in folds:
        # Kyushu evaluation omits its geographic region from development as well as target year.
        # External regions are wholly absent from the lowland training pool throughout.
        tr=base[base.period!=yr]
        if exp=='kyushu_unzen_aso':
            tr=tr[tr.region!=rg]
        c=cal0[(cal0.period!=yr)&(cal0.region!=rg)]
        rec=dict(experiment=exp,region=rg,year=yr,sites=te.site.unique().tolist(),test_n=len(te),test_fog=int(te.y.sum()),
                 train_n=len(tr),train_fog=int(tr.y.sum()),cal_n=len(c),cal_sites=int(c.site.nunique()),
                 cal_regions=int(c.region.nunique()),cal_fog=int(c.y.sum()))
        if len(te)<500 or len(tr)<1000 or tr.y.sum()<20 or c.site.nunique()<3 or c.region.nunique()<2 or c.y.sum()<50 or (c.y==0).sum()<50:
            receipts.append(dict(rec,status='insufficient_support'));continue
        assert not set(te.site)&(set(tr.site)|set(c.site)) and yr not in set(tr.period)|set(c.period)
        assert not set(te.site)&set(c.site)
        key=(yr,rg if exp=='kyushu_unzen_aso' else '')
        if key not in model_cache:
            model_cache[key]=model=XGBClassifier(**XGB_ARGS).fit(tr[prior.FEATURES].to_numpy(dtype='float32'),tr.y.to_numpy())
        else:model=model_cache[key]
        cp=model.predict_proba(c[prior.FEATURES].to_numpy(dtype='float32'))[:,1]
        yp=np.clip(model.predict_proba(te[prior.FEATURES].to_numpy(dtype='float32'))[:,1],1e-6,1-1e-6)
        w=1./c.groupby(['site','period']).site.transform('size').to_numpy()
        delta=offset(cp,c.y,w);delta_hour=offset(cp,c.y,np.ones(len(c)))
        targets={'raw_xgb':yp,'external_siteyear_offset':apply_offset(yp,delta),
                 'external_hour_offset':apply_offset(yp,delta_hour),
                 'external_siteyear_constant':np.full(len(te),np.average(c.y,weights=w)),
                 'training_constant':np.full(len(te),(tr.y.sum()+.5)/(len(tr)+1))}
        order=np.argsort(yp,kind='stable')
        for kind,pp in targets.items():
            if kind.endswith('_offset'):
                assert np.array_equal(order,np.argsort(pp,kind='stable'))
            o=te[['site','period','utc','y']].copy()
            o['test_region']=rg;o['experiment']=exp;o['model']=kind;o['prob']=pp
            results.append(o)
        receipts.append(dict(rec,status='scored',delta_siteyear=delta,delta_hour=delta_hour))
        print(exp,rg,yr,'test',len(te),'fog',int(te.y.sum()),'delta',round(delta,3),flush=True)
    if not results:raise RuntimeError('No independent calibration folds have enough support')
    d=pd.concat(results,ignore_index=True)
    assert not d.duplicated(['experiment','site','utc','model']).any()
    result={}
    for exp,p in d.groupby('experiment'):
        mm={k:scored_metrics(g) for k,g in p.groupby('model')}
        by={str(k):{m:scored_metrics(g) for m,g in h.groupby('model')} for k,h in p.groupby('site')}
        result[exp]=dict(all=mm,by_site=by,contrast=control_contrast(p))
    return dict(years=YEARS,external=AUX,folds=receipts,experiments=result)

def main():
    p=argparse.ArgumentParser();p.add_argument('observations');args=p.parse_args()
    Path('out').mkdir(exist_ok=True)
    ky=prior.load_obs(args.observations);ky=ky[ky.period.isin(YEARS)].copy();ky['source']='kyushu'
    adj=external();adj['source']='external'
    q=pd.concat([ky,adj],ignore_index=True)
    info=prior.primary_panel(q)
    good=info.dropna(subset=prior.FEATURES+['y'])
    r=run(good)
    Path('out/calibration_results.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    for k,v in r['experiments'].items():
        print(k,{m:(z['n'],z['positives'],round(z['site_period_frequency_mae_pp'],4),round(z['brier'],6)) for m,z in v['all'].items()})
if __name__=='__main__':main()
