"""Locked, retrospective Kyushu fog comparison, with separate airport satellite ladder."""
import argparse,collections,concurrent.futures,datetime as dt,hashlib,itertools,json,math,time,urllib.error,urllib.parse,urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer,StandardScaler

OBS_REG = {
'north': ['478080','478530','478520','478140','477990'],
'west': ['478100','478180','478440','478550'],
'central': ['478210','478240','478560'],
'south': ['478290','478360','478500','478510','478570','478700']}
AIR_REG = {'north':['RJFF','RJFR','RJFO'],'west':['RJDB','RJFS','RJFE','RJFU'],
           'central':['RJFT'],'south':['RJFG','RJFK','RJFM']}
PRIMARY_VARS=['temperature_2m','dew_point_2m','cloud_cover_low','cloud_cover_mid','cloud_cover_high',
              'wind_speed_10m','wind_direction_10m','precipitation','surface_pressure']
FEATURES=['t','dep','dep3','u','v','rain','low','mid','high','pressure','elev','hs','hc','ds','dc']
AIR_BASE=['T','dep','u','v','lcc','lograin','logblh','dem','tpi5','rise','hs','hc','ds','dc']
AIR_VERTICAL=AIR_BASE+['mci','below','layer_contact','layer_base','layer_top']
AIR_SAT=AIR_VERTICAL+['B07','B13','B15','daylight']
SITE_MIN_ROWS=100
API='https://archive-api.open-meteo.com/v1/archive'

def prepare_labels(s):
    return s.map({'fog':1.,'fog_with_precipitation':1.,'non_fog_visibility':0.})
def regions(d,m):
    key={x:k for k,v in m.items() for x in v}
    z=d.map(key);assert z.notna().all(),d[z.isna()].unique()
    return z
def region_folds(d):
    for region,period in d[['region','period']].drop_duplicates().sort_values(['region','period']).itertuples(index=False,name=None):
        yield region,period,((d.region!=region)&(d.period!=period)),((d.region==region)&(d.period==period))
def date_features(d):
    t=d.utc.dt.tz_convert('Asia/Tokyo')
    h=t.dt.hour*2*np.pi/24
    j=t.dt.dayofyear*2*np.pi/365.2425
    d['hs'],d['hc'],d['ds'],d['dc']=np.sin(h),np.cos(h),np.sin(j),np.cos(j)
    return d
def load_obs(path):
    use=['station_id','role','time_utc','label','latitude_archive','longitude_archive','elevation_archive_m']
    d=pd.read_csv(path,usecols=use,dtype={'station_id':str})
    d['y']=prepare_labels(d.label)
    d['site']=d.station_id.str[:6]
    d['utc']=pd.to_datetime(d.time_utc,utc=True)
    d['period']=d.utc.dt.year
    d['region']=regions(d.site,OBS_REG)
    d=d.rename(columns={'latitude_archive':'lat','longitude_archive':'lon','elevation_archive_m':'elev'})
    assert not d.duplicated(['site','utc']).any()
    return d

def weather(req):
    site,yr,lat,lon,elev=req
    dst=Path('weather_cache')/f'{site}_{yr}.json';dst.parent.mkdir(exist_ok=True)
    params=dict(latitude=round(lat,5),longitude=round(lon,5),elevation=round(elev,1),models='era5',timezone='GMT',
        start_date=f'{yr-1}-12-31',end_date=f'{yr}-12-31',hourly=','.join(PRIMARY_VARS))
    url=API+'?'+urllib.parse.urlencode(params)
    row=dict(site=site,year=int(yr),source_url=url)
    for trial in range(4):
        try:
            if dst.exists(): body=dst.read_bytes()
            else:
                with urllib.request.urlopen(url,timeout=55) as response:body=response.read()
            x=json.loads(body)
            if x.get('error') or x.get('utc_offset_seconds')!=0 or any(v not in x.get('hourly',{}) for v in ['time',*PRIMARY_VARS]):
                raise ValueError('weather schema')
            if x.get('hourly_units',{}).get('wind_speed_10m')!='km/h':raise ValueError('wind unit')
            if not dst.exists():dst.write_bytes(body)
            y=pd.DataFrame(x['hourly']);y['utc']=pd.to_datetime(y.time,utc=True)
            assert not y.utc.duplicated().any() and len(y) in (8784,8808)
            y['t']=y.temperature_2m; y['dep']=y.t-y.dew_point_2m
            y['dep3']=y.dep.shift(3)
            theta=np.deg2rad(y.wind_direction_10m)
            y['u']=-y.wind_speed_10m/3.6*np.sin(theta);y['v']=-y.wind_speed_10m/3.6*np.cos(theta)
            y['rain']=np.log1p(y.precipitation)
            y['low'],y['mid'],y['high']=y.cloud_cover_low,y.cloud_cover_mid,y.cloud_cover_high
            y['pressure']=y.surface_pressure
            y['site']=site
            keep=['site','utc','t','dep','dep3','u','v','rain','low','mid','high','pressure']
            return y.loc[y.utc.dt.year==yr,keep],dict(row,status='ok',sha256=hashlib.sha256(body).hexdigest(),
                                                      era5_grid_lat=x['latitude'],era5_grid_lon=x['longitude'])
        except Exception as e:
            if trial==3:return None,dict(row,status='failed',error=str(e))
            time.sleep(2*(trial+1))
def primary_panel(obs):
    label=obs[obs.y.notna()]
    req=[]
    for (site,yr),g in label.groupby(['site','period']):
        v=g[['lat','lon','elev']].dropna()
        if len(v) and len(g)>=100:
            med=v.median()
            req.append((site,yr,med.lat,med.lon,med.elev))
    rows=[];support=[]
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for d,p in ex.map(weather,req):
            support.append(p)
            if d is not None:rows.append(d)
            print('ERA5',p['site'],p['year'],p['status'],flush=True)
    Path('out/era5_support.json').write_text(json.dumps(support,indent=2))
    if not rows or len(rows)/len(req)<.8:raise RuntimeError('ERA5 coverage less than 80% of expected station-years')
    d=label.merge(pd.concat(rows,ignore_index=True),on=['site','utc'],validate='one_to_one')
    return date_features(d)
def satellite_panel(path):
    required=['station','utc','fog','matched',*[x for x in AIR_SAT if x not in ('hs','hc','ds','dc')]]
    d=pd.read_csv(path,usecols=required)
    assert d.matched.isin([True,False]).all()
    d=d[d.matched].copy()
    d['site']=d.station;d['y']=d.fog
    d['region']=regions(d.site,AIR_REG)
    d['utc']=pd.to_datetime(d.utc,utc=True)
    assert not d.duplicated(['site','utc']).any() and d.utc.dt.year.nunique()==1
    d['period']=d.utc.dt.month
    d['role']='airport'
    return date_features(d)

def split_metrics(d):
    y=d.y.to_numpy();p=d.prob.to_numpy()
    site=d.groupby('site')[['y','prob']].mean()
    site_year=d.groupby(['site','period'])[['y','prob']].mean() if 'period' in d else site
    can=np.unique(y).size==2
    return dict(n=len(d),sites=len(site),positives=int(y.sum()),observed_pct=float(100*y.mean()),predicted_pct=float(100*p.mean()),
                ap=float(average_precision_score(y,p)) if can else None,
                auc=float(roc_auc_score(y,p)) if can else None,
                brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),
                site_frequency_mae_pp=float(100*abs(site.y-site.prob).mean()),
                site_period_frequency_mae_pp=float(100*abs(site_year.y-site_year.prob).mean()),
                site_mean_brier=float(d.assign(err=(d.y-d.prob)**2).groupby('site').err.mean().mean()))
def contrasts(pred):
    z=pred.pivot(index=['site','period','region','utc','y'],columns='model',values='prob').reset_index()
    b=z.groupby('site').agg(y=('y','mean'),gam=('gam','mean'),xgb=('xgb','mean'))
    x=100*(abs(b.y-b.gam)-abs(b.y-b.xgb)).to_numpy()
    r=np.random.default_rng(20261221)
    bx=x[r.integers(0,len(x),size=(4000,len(x)))].mean(axis=1)
    rr=[]
    for region,g in z.groupby('region'):
        stat=lambda m:split_metrics(g.assign(prob=g[m]))
        q,j=stat('gam'),stat('xgb')
        rr.append(dict(region=region,n=len(g),positives=int(g.y.sum()),site_mae_reduction_pp=q['site_frequency_mae_pp']-j['site_frequency_mae_pp'],
                       brier_reduction=q['brier']-j['brier']))
    return dict(xgb_site_mae_reduction_pp=float(x.mean()),paired_site_descriptive_interval_pp=list(map(float,np.quantile(bx,[.025,.975]))),
                by_region=rr, interval_scope='Fixed held-out site bootstrap; nearby sites and shared years may be dependent. Not independent-region uncertainty.')

def evaluate(d, feature_sets, tag):
    from xgboost import XGBClassifier
    u=list(dict.fromkeys(itertools.chain.from_iterable(feature_sets.values())))
    clean=d.replace([np.inf,-np.inf],np.nan).dropna(subset=[*u,'y']).copy()
    receipts=[]; output={}
    for name,features in feature_sets.items():
        results=[]
        for rg,yr,tr,te in region_folds(clean):
            train=clean[tr];test=clean[te]
            ok=len(test)>=50 and len(train)>=300 and int(train.y.sum())>=10 and int((train.y==0).sum())>=10
            receipts.append(dict(panel=tag,features=name,region=rg,period=int(yr),train=len(train),train_events=int(train.y.sum()),test=len(test),test_events=int(test.y.sum()),scored=ok))
            if not ok:continue
            xx=train[features].to_numpy(dtype='float32'); xt=test[features].to_numpy(dtype='float32'); y=train.y.to_numpy()
            varied=np.ptp(xx,axis=0)>1e-7
            xx=xx[:,varied];xt=xt[:,varied]
            # Same complete cases, same features. Additive cubic spline logistic is the GAM.
            # Uniform knots with constant boundary extrapolation are fixed and trained on the fit side only.
            models=dict(logistic=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000)),
                        gam=make_pipeline(SplineTransformer(degree=3,n_knots=5,knots='uniform',include_bias=False,extrapolation='constant'),
                                          StandardScaler(),LogisticRegression(C=.12,max_iter=1500)),
                        xgb=XGBClassifier(n_estimators=220,max_depth=3,learning_rate=.045,min_child_weight=8,
                                          reg_lambda=8,subsample=.85,colsample_bytree=.85,tree_method='hist',
                                          n_jobs=2,random_state=20261221,eval_metric='logloss'))
            for n,m in models.items():
                p=m.fit(xx,y).predict_proba(xt)[:,1]
                a=test[['site','period','region','role','utc','y']].copy()
                a['prob']=np.clip(p,1e-6,1-1e-6); a['model']=n;results.append(a)
            a=test[['site','period','region','role','utc','y']].copy()
            a['prob']=float((train.y.sum()+.5)/(len(train)+1));a['model']='constant';results.append(a)
        if not results:
            output[name]={'status':'no_scored_folds'};continue
        pred=pd.concat(results,ignore_index=True)
        assert not pred.duplicated(['site','utc','model']).any()
        report={m:split_metrics(q) for m,q in pred.groupby('model')}
        roles={k:{m:split_metrics(q) for m,q in v.groupby('model')} for k,v in pred.groupby('role')}
        output[name]=dict(status='scored',all=report,by_role=roles, xgb_vs_gam=contrasts(pred))
    result=dict(panel=tag,eligible_input_rows=len(d),common_complete_rows=len(clean),
                common_complete_events=int(clean.y.sum()),features=feature_sets,results=output,folds=receipts)
    Path(f'out/{tag}_scores.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(tag,'support',len(d),len(clean),int(clean.y.sum()),flush=True)
    for k,v in output.items():
        print(k,{m:(z['n'],z['positives'],round(z['brier'],5),round(z['site_frequency_mae_pp'],3)) for m,z in v.get('all',{}).items()},flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['primary','ahi']);p.add_argument('input');args=p.parse_args()
    Path('out').mkdir(exist_ok=True)
    if args.panel=='primary':
        z=primary_panel(load_obs(args.input))
        evaluate(z,{'same_era5':FEATURES},'primary_region_year')
    else:
        z=satellite_panel(args.input)
        evaluate(z,{'weather_terrain':AIR_BASE,'vertical':AIR_VERTICAL,'vertical_AHI':AIR_SAT},'airport_region_month')
if __name__=='__main__':main()
