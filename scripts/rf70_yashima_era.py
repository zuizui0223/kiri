"""RF70 target-only exact Yashima 09 JST point ERA5 extraction.
Use exact RF33 May-Oct 1991-2020 sampling times (120 at 09 JST).
Observed outcome file is read only after target predictions are frozen.
"""
import sys, glob, json, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
import rf33_seasonal_physics as r33
import rf70_protected_physics as model
O=Path('target');O.mkdir(exist_ok=True)
def prep():
    import requests,rasterio as rio
    import stewartia_species as ss
    from rasterio.io import MemoryFile
    R=pd.read_csv('rf68/frozen_sites.csv')
    assert len(R)==1
    g=R.iloc[0];assert g.site=='Yashima_9JST' and g.method==1 and g.eligible_geometry
    def unique(p):
        a=glob.glob(p,recursive=True);assert len(a)==1,(p,a);return a[0]
    with rio.open(unique('v12/**/*_method.tif')) as f:
        assert int(next(f.sample([(g.lon,g.lat)]))[0])==1
        a,b=f.index(g.lon,g.lat);assert (a,b)==(g.pixel_r,g.pixel_c)
        t=f.transform;assert f.crs.to_epsg()==4326 and t.b==t.d==0
        x0,y1=t*(b,a);x1,y0=t*(b+1,a+1)
    # The RF31 additional 5 km camera protection is maintained as well.
    ref=pd.read_csv('rf33prep/reference.csv')
    for c in r33.p.PROTECTED:
        p=ref[ref.cam.eq(c)].iloc[0]
        assert r33.p.km(g.lat,g.lon,p.lat,p.lon)>5
    assert int(np.floor(x0))==int(np.floor(x1)) and int(np.floor(y0))==int(np.floor(y1))
    url=ss.glo90(int(np.floor(x0)),int(np.floor(y0)))
    q=requests.get(url,timeout=120);q.raise_for_status()
    with MemoryFile(q.content) as m, m.open() as f:
        assert f.crs.to_epsg()==4326
        z=f.read(1,masked=True).astype(float).filled(np.nan);T=f.transform
        xx=T.c+(np.arange(f.width)+.5)*T.a;yy=T.f+(np.arange(f.height)+.5)*T.e
        z=z[np.ix_((yy>=y0)&(yy<y1),(xx>=x0)&(xx<x1))]
    z=z[np.isfinite(z)&(z>=0)&(z<5000)]
    assert len(z)>=3 and np.min(abs(z-g.elev))<=100,(z,g.elev)
    hh,nn=np.unique(25*np.round(z/25),return_counts=True)
    H=pd.DataFrame(dict(height=hh,w=nn/nn.sum()))
    H.to_csv(O/'native_hist.csv',index=False)
    R['z_native']=R.elev;R['dz']=R.elev-R.dem;R['subgrid_sd']=z.std(ddof=1)
    R.to_csv(O/'point.csv',index=False)
    S=pd.read_csv('rf33prep/camera_schedule.csv');S=S[S.hour.eq(9)].sort_values('t')
    assert len(S)==120 and S.month.value_counts().eq(20).all()
    S.to_csv(O/'schedule.csv',index=False)
    (O/'geometry_audit.json').write_text(json.dumps(dict(url=url,dem_sha256=hashlib.sha256(q.content).hexdigest(),native_n=len(z),native_mean=float(z.mean()),native_min=float(z.min()),native_max=float(z.max()),native_sd=float(z.std(ddof=1)),pixel_bounds=[x0,y0,x1,y1],method=1),indent=2))
def weather(part,n):
    ds,fac=r33.open_era()
    g=pd.read_csv(O/'point.csv').iloc[0];H=pd.read_csv(O/'native_hist.csv')
    S=pd.read_csv(O/'schedule.csv');S=S.iloc[np.array_split(np.arange(len(S)),n)[part]]
    lat=float(ds.latitude.values[np.argmin(abs(ds.latitude.values-g.lat))]);lon=float(ds.longitude.values[np.argmin(abs(ds.longitude.values-g.lon))])
    lv=[list(ds.level.values).index(v) for v in r33.core.LV]
    def read(ts,k):
        for attempt in range(4):
            try:
                x=ds[r33.VARS[k]].sel(time=np.datetime64(ts)).sel(latitude=lat,longitude=lon)
                if k in r33.PRESS:x=x.isel(level=lv).transpose('level')
                v=np.asarray(x.values,np.float32)
                assert np.isfinite(v).all()
                return k,v/fac if k=='lw_net' else v
            except Exception as e:print('retry',ts,k,attempt,str(e)[:160],flush=True);time.sleep(2**attempt)
        raise RuntimeError(f'missing ERA5 {ts} {k}')
    rows=[]
    primary={'z','cc','lw','sp','t','q','u','v','lw_net','t2m','d2m'}
    with ThreadPoolExecutor(8) as pool:
        for t in S.t:
            ts=pd.Timestamp(t)
            V=dict(pool.map(lambda k:read(ts,k),sorted(primary)))
            prev=[dict(pool.map(lambda k:read(ts-pd.Timedelta(hours=i*3),k),sorted(r33.CLOUD))) for i in range(1,r33.LOOK+1)]
            z=r33.physics(V,prev,np.array([g.elev]),np.array([1.]),np.array([g.dem]),np.array([1.]),g.elev,ts,g.lat,g.lon,(H.height.to_numpy(),H.w.to_numpy()))
            assert np.isfinite([z[c] for c in model.PHYS]).all()
            rows.append(dict(t=t,lat_era=lat,lon_era=lon,**z));print('target',part,len(rows),'/',len(S),t,flush=True)
    Path('wx').mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(f'wx/yashima-{part:02}.csv',index=False)
def score():
    B,_,ns=model.load()
    g=pd.read_csv(O/'point.csv').iloc[0];S=pd.read_csv(O/'schedule.csv');H=pd.read_csv('rf68/frozen_9jst.csv')
    X=pd.concat([pd.read_csv(p) for p in sorted(glob.glob('allwx/**/yashima-*.csv',recursive=True))],ignore_index=True)
    assert len(X)==120 and X.t.nunique()==120 and set(X.t)==set(S.t)
    assert np.isfinite(X[model.PHYS]).all().all()
    # Identical equal-month time sampling as RF33 camera features.
    T=g.to_dict();T.update(X[model.PHYS].mean().to_dict())
    T.update(region='Yashima',site='Yashima_9JST',hr=9,matched_species=g.matched_species_fixed,lichen_moisture=g.lichen_moisture_fixed,lichen_cyan=g.lichen_cyan_fixed,matched_log=np.log1p(g.matched_species_fixed))
    w=H[H.season.eq('warm')].iloc[0];T.update(v12=w.v12,rf57=w.rf57_original,rf63=w.rf63_original)
    Q=pd.DataFrame([T])
    assert np.isfinite(Q[model.GEO+model.PHYS+ns['NU']+ns['BIO']]).all().all()
    records=[];audit=[]
    for panel,base in [('unprotected_train',B[B.eligible]),('all_RF63_train_sensitivity',B)]:
        D=base[ns['buffer'](base,Q)];assert D.region.nunique()>=2
        P=model.correction(D,Q,ns);P.update(v12=np.array([w.v12]),rf57=np.array([w.rf57_original]),rf63=np.array([w.rf63_original]))
        for a in model.ARMS:
            records.append(dict(season='warm',fitpanel=panel,arm=a,prediction=float(P[a][0])))
            # Fit only May-Oct daylight: for the novel physics arms preserve
            # current public value in cold season, not extrapolate.
            c=H[H.season.eq('cold')].iloc[0]
            p={'rf57':c.rf57_original,'rf63':c.rf63_original}.get(a,c.v12)
            records.append(dict(season='cold',fitpanel=panel,arm=a,prediction=float(p)))
        audit.append(dict(fitpanel=panel,train_groups=len(D),train_regions=D.region.nunique(),regions=';'.join(sorted(D.region.unique())),train_labels=int(D.n.sum()),target_months='May-Oct',alpha=4.))
    P=pd.DataFrame(records);P.to_csv(O/'frozen_predictions.csv',index=False)
    Q.to_csv(O/'point_features.csv',index=False);X.to_csv(O/'physical_timeseries.csv',index=False);pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
    frozen=hashlib.sha256((O/'frozen_predictions.csv').read_bytes()).hexdigest()
    # Observation data were never accessed above, no outcome based arm selection.
    obs=pd.read_csv('rf68b/seasons_scored.csv');obs=obs[obs.arm.eq('v12')][['panel','season','observed','years','n']]
    Z=P.merge(obs,on='season',validate='m:m');Z['ae']=(Z.prediction-Z.observed).abs();Z['bias']=Z.prediction-Z.observed
    Z.to_csv(O/'scores.csv',index=False)
    M=Z.groupby(['panel','fitpanel','arm']).agg(mae=('ae','mean'),warm_mae=('ae',lambda x:float(x[Z.loc[x.index,'season'].eq('warm')].mean())),bias=('bias','mean'),seasons=('season','nunique')).reset_index()
    M.to_csv(O/'macro_scores.csv',index=False)
    J=dict(release_modified=False,RF63_fixed=True,frozen_sha256=frozen,weather_rows=len(X),exact_site=True,primary=json.loads(M[(M.panel=='exact_1991_2020')&(M.fitpanel=='unprotected_train')].to_json(orient='records')),limits='Yashima outcome already known as RF68B, retrospective new physical-model test, not a future blind test. 120 RF33 warm-day normal time samples, 2008-2020 exact station observed climate. Cold corrections remain zero for RF70 arms, no cold/day training support. Point-vs-camera elevation-band measurement mismatch remains.')
    (O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='prep':prep()
    elif sys.argv[1]=='weather':weather(int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='score':score()
