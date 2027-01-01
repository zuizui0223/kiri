"""RF71: protected warm-day fog transfer, paired surface moisture and night cooling.
Research only. Fixed 80 km blocked folds, no Yashima labels in training.
NOAA low visibility is an explicitly distinct endpoint.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import glob,sys,time,io,json,hashlib
import numpy as np,pandas as pd
import requests
O=Path('rf71');O.mkdir(exist_ok=True)
HR=[9,12,15]
GEO=['z_native','dz','subgrid_sd','tpi']
CLOUD=['contact','inv_strength','ivt700']
RH=['profile_rh95','surface_rh95','shallow_extra']
COOL=['dawn_moist','cool_moist','radiative_moist']
INT=['lowpos_shallow','lowpos_cool']
FEAT=CLOUD+RH+COOL+INT
ARMS={'bias':[],'geometry':GEO,'cloud':GEO+CLOUD,'surface':GEO+CLOUD+RH,
      'cooling':GEO+CLOUD+COOL,'surface_cooling':GEO+CLOUD+RH+COOL,
      'regime':GEO+CLOUD+RH+COOL+INT,
      'regime_without_cloud':GEO+RH+COOL+INT}
def onefile(pattern):
    a=glob.glob(pattern,recursive=True);assert len(a)==1,(pattern,a);return a[0]
def km(la,lo,bla,blo):
    return np.hypot((np.asarray(la)-bla)*111.2,(np.asarray(lo)-blo)*111.2*np.cos(np.radians(bla)))
def rel(p,d):
    p=np.asarray(p,float);lim=np.minimum(.08,.5*np.minimum(p,1-p));return p+np.clip(d,-lim,lim)
def prep():
    import rasterio as rio
    import rf33_seasonal_physics as r33
    from rasterio.io import MemoryFile
    import stewartia_species as ss
    digest=hashlib.sha256(Path('scripts/rf63_bias_biology_transfer.py').read_bytes()).hexdigest()
    assert digest=='d6e24f376358940179cc49c6aaa7ed77cdba798f18ac56e7335a4430978c4f80'
    F=pd.read_csv('rf33/camera_features.csv')
    P=pd.read_csv('rf70/camera_predictions.csv')
    protected_groups=P[~P.eligible & P.fitpanel.eq('unprotected_train')]
    assert len(protected_groups)==108
    for col in ['rf57','rf63','physics_gate_rf63']:assert np.allclose(protected_groups[col],protected_groups.v12,atol=0,rtol=0)
    protected_groups[['site','cam','h','hr','v12']].assign(rf71=protected_groups.v12).to_csv(O/'protected_unchanged.csv',index=False)
    X=P[P.eligible & P.fitpanel.eq('unprotected_train')].merge(F[['cam','h','hr','lat','lon','z_native','dz','subgrid_sd','protected_weight','eligible']],on=['cam','h','hr'],suffixes=('','_rf33'),validate='1:1')
    assert len(X)==105 and X.eligible_rf33.all() and X.protected_weight_rf33.eq(0).all()
    X=X.rename(columns={'physics_gate_rf63':'rf70'}).assign(kind='camera')
    R=F[F.region.eq('Rausu')&F.eligible&F.protected_weight.eq(0)].copy()
    R=R.rename(columns={'seen':'y','baseline':'v12'}).assign(kind='camera',rf57=np.nan,rf63=np.nan,rf70=np.nan)
    assert len(R)==66
    cols=['site','region','kind','cam','h','hr','lat','lon','z_native','dz','subgrid_sd','v12','rf57','rf63','rf70','y','n']
    B=pd.concat([X[cols],R[cols]],ignore_index=True)
    C=pd.read_csv('rf55/catalog.csv')
    C=C[C.source.eq('NOAA_2025')&C.raster_valid&C.height_ok&C.observed_groups.gt(0)&C.method.eq(1)].copy()
    assert len(C)==6
    H=pd.read_csv('rf33prep/reference.csv')
    protected=H[H.cam.isin(r33.p.PROTECTED)].drop_duplicates('cam')
    assert len(protected)>0
    C['outside_buffer']=C.apply(lambda r:np.min(km(protected.lat,protected.lon,r.lat,r.lon))>5,axis=1)
    C.to_csv(O/'station_eligibility.csv',index=False);C=C[C.outside_buffer]
    D=pd.read_csv('rf56/frozen_offsets.csv').set_index('site')
    E=pd.read_csv('rf63/fold_audit.csv');E=E[(E.panel=='external')&(E.arm=='joint_bias')].set_index('target')
    extra=[]
    with rio.open(onefile('v12/**/*_fog_by_hour_may-oct.tif')) as f, rio.open(onefile('v12/**/*_method.tif')) as m:
        assert f.count==8 and np.allclose(f.scales,1e-4)
        for r in C.itertuples():
            assert int(next(m.sample([(r.lon,r.lat)]))[0])==1
            a,b=f.index(r.lon,r.lat);assert (a,b)==(r.pixel_r,r.pixel_c)
            for hr in HR:
                p=float(next(f.sample([(r.lon,r.lat)],indexes=hr//3+1))[0])/10000
                assert 0<=p<=1
                extra.append(dict(site=r.site,region=r.site,kind='station',cam=-1,h=r.elev,hr=hr,lat=r.lat,lon=r.lon,
                    z_native=r.elev,dz=r.elev-r.dem,subgrid_sd=np.nan,v12=p,rf57=float(p+np.clip(D.loc[r.site,'direction_nested_delta'],-.5*min(p,1-p),.5*min(p,1-p))),
                    rf63=float(rel(p,E.loc[r.site,'delta'])),rf70=np.nan,y=np.nan,n=np.nan))
    g=pd.read_csv('target70/point.csv').iloc[0];w=pd.read_csv('target68/frozen_9jst.csv').query("season=='warm'").iloc[0]
    a=pd.read_csv('target70/frozen_predictions.csv').query("season=='warm' and fitpanel=='unprotected_train' and arm=='physics_gate_rf63'").prediction.iloc[0]
    assert g.method==1 and g.eligible_geometry and np.min(km(protected.lat,protected.lon,g.lat,g.lon))>5
    extra.append(dict(site=g.site,region='Yashima',kind='target',cam=-1,h=g.elev,hr=9,lat=g.lat,lon=g.lon,z_native=g.elev,dz=g.dz,subgrid_sd=g.subgrid_sd,
                      v12=w.v12,rf57=w.rf57_original,rf63=w.rf63_original,rf70=a,y=np.nan,n=np.nan))
    B=pd.concat([B,pd.DataFrame(extra)[cols]],ignore_index=True)
    B['id']=np.arange(len(B));B['tpi']=np.nan
    # Direct 90m tiles, no outcome-based feature selection. At camera locations,
    # TPI is an elevation-band relative to the camera-centred 5 km terrain,
    # not the exact location of an individual photographed slope.
    tiles={};logs=[]
    def tile(la,lo):
        k=(la,lo)
        if k not in tiles:
            u=ss.glo90(lo,la);r=requests.get(u,timeout=120);r.raise_for_status();tiles[k]=r.content
            logs.append(dict(lat=la,lon=lo,url=u,sha256=hashlib.sha256(r.content).hexdigest()))
        return tiles[k]
    for (la,lo),q in B.groupby(['lat','lon']):
        rad=.046;rx=rad/np.cos(np.radians(la));chunks=[];near=[]
        for j in range(int(np.floor(la-rad)),int(np.floor(la+rad))+1):
            for i in range(int(np.floor(lo-rx)),int(np.floor(lo+rx))+1):
                with MemoryFile(tile(j,i)) as mm, mm.open() as f:
                    assert f.crs.to_epsg()==4326
                    z=f.read(1,masked=True).astype(float).filled(np.nan);T=f.transform
                    xx=T.c+(np.arange(f.width)+.5)*T.a;yy=T.f+(np.arange(f.height)+.5)*T.e
                    ii=(xx>=lo-rx)&(xx<=lo+rx);jj=(yy>=la-rad)&(yy<=la+rad)
                    v=z[np.ix_(jj,ii)];d=km(yy[jj,None],xx[None,ii],la,lo)
                    valid=np.isfinite(v)&(v>=0)&(v<5000)
                    chunks.extend(v[valid&(d<=5)]);near.extend(v[valid&(d<=.35)])
        assert len(chunks)>100 and len(near)>3,(la,lo)
        p10,med,p90=np.percentile(chunks,[10,50,90])
        B.loc[q.index,'tpi']=np.clip((q.z_native-med)/max(p90-p10,100),-2,2)
        B.loc[q.index,'subgrid_sd']=q.subgrid_sd.fillna(np.std(near,ddof=1))
    assert np.isfinite(B[GEO]).all().all()
    pd.DataFrame(logs).to_csv(O/'dem_sources.csv',index=False)
    B[B.kind.eq('camera')][['id','y','n']].to_csv(O/'camera_labels.csv',index=False)
    B.drop(columns=['y','n']).to_csv(O/'groups.csv',index=False)
    S=pd.read_csv('rf33prep/camera_schedule.csv');assert len(S)==360 and S.groupby(['month','hour']).size().eq(20).all()
    S.to_csv(O/'schedule.csv',index=False)
    H=pd.read_csv('rf33prep/histograms.csv.gz').query("kind=='native'")
    H.to_csv(O/'histograms.csv.gz',index=False)
    print('prepared',B.groupby('kind').size().to_dict(),flush=True)
def surface(v,dawn,evening,night,h,w,tpi):
    # Calculate the approximate ERA surface height from the nearest above-ground
    # pressure level. No subterranean extrapolation of the pressure-level profile.
    z=v['z']/9.80665;pp=np.array([500,550,600,650,700,750,800,850,875,900,925,950,975,1000],float)
    sp=float(v['sp'])/100;ok=(pp<=sp)&np.isfinite(z+v['t']+v['q'])
    if ok.sum()<2:raise ValueError('invalid above-ground pressure levels')
    z,t,q,p=[a[ok][::-1] for a in (z,v['t'],v['q'],pp)]
    assert np.all(np.diff(z)>0)
    zs=z[0]-287.05*float(v['t2m'])/9.80665*np.log(sp/p[0])
    dh=h-zs
    def es(T):
        c=np.clip(T-273.15,-70,60);return 6.112*np.exp(17.67*c/(c+243.5))
    def ramp(rh):return np.clip((rh-.85)/.15,0,1)
    # RH from pressure-layer water vapor; strictly valid above first pressure level.
    zh=np.clip(h,z.min(),z.max());qh=np.interp(zh,z,q);ph=np.interp(zh,z,p);th=np.interp(zh,z,t)
    rh=(qh*ph/(.622+.378*qh))/es(th)
    profile=ramp(rh)*((h>=z.min())&(h<=z.max()))
    # Fixed lapse estimate; proximity makes the near-surface proxy decay
    # rapidly where the real mountain is far above/below the ERA surface.
    a=np.exp(-abs(dh)/350)
    pl=sp*np.exp(-9.80665*dh/(287.05*float(v['t2m'])))
    srh=es(float(v['d2m']))*(pl/sp)/es(float(v['t2m'])-.0065*dh)
    s=ramp(srh)*a
    drh=es(float(dawn['d2m']))*(pl/sp)/es(float(dawn['t2m'])-.0065*dh)
    calm=np.clip(1-np.hypot(float(dawn['u10']),float(dawn['v10']))/6,0,1)
    dm=ramp(drh)*a*calm
    cool=np.clip((float(evening['t2m'])-float(dawn['t2m']))/6,0,1)
    rad=np.clip(-float(night['lw_net'])/80,0,1)
    # Fixed, soft low-position gate; diagnostic proxy, not a valley classifier.
    low=np.clip(.5-tpi,0,1)
    return profile,s,dm,dm*cool,dm*rad,low
def weather(part,n):
    import rf33_seasonal_physics as r33
    ds,fac=r33.open_era();B=pd.read_csv(O/'groups.csv')
    S=pd.read_csv(O/'schedule.csv').sort_values('t');S=S.iloc[np.array_split(np.arange(len(S)),n)[part]]
    H=pd.read_csv(O/'histograms.csv.gz')
    hist={(int(c),h):(q.height.to_numpy(),q.w.to_numpy()) for (c,h),q in H.groupby(['cam','h'])}
    lat,lon=ds.latitude.values,ds.longitude.values
    bi=np.flatnonzero((lat>=np.floor(B.lat.min()*4)/4)&(lat<=np.ceil(B.lat.max()*4)/4))
    bj=np.flatnonzero((lon>=np.floor(B.lon.min()*4)/4)&(lon<=np.ceil(B.lon.max()*4)/4))
    bi,bj=slice(bi[0],bi[-1]+1),slice(bj[0],bj[-1]+1);la,lo=lat[bi],lon[bj]
    lv=[list(ds.level.values).index(v) for v in r33.core.LV]
    def read(ts,k):
        for attempt in range(4):
            try:
                x=ds[r33.VARS[k]].sel(time=np.datetime64(ts)).isel(latitude=bi,longitude=bj)
                if k in r33.PRESS:x=x.isel(level=lv).transpose('level','latitude','longitude')
                else:x=x.transpose('latitude','longitude')
                v=np.asarray(x.values,np.float32)
                return k,v/fac if k=='lw_net' else v
            except Exception as e:print('retry',ts,k,attempt,str(e)[:130],flush=True);time.sleep(2**attempt)
        raise RuntimeError(f'missing ERA5 {ts} {k}')
    def at(d,i,j):return {k:v[...,i,j] for k,v in d.items()}
    out=[];primary=['z','t','q','cc','lw','sp','t2m','d2m','u','v']
    with ThreadPoolExecutor(8) as pool:
        for r in S.itertuples():
            ts=pd.Timestamp(r.t);day=(ts+pd.Timedelta(hours=9)).normalize()-pd.Timedelta(hours=9)
            def load(t,keys):return dict(pool.map(lambda k:read(t,k),keys))
            V=load(ts,primary);D=load(day+pd.Timedelta(hours=6),['t2m','d2m','u10','v10'])
            E=load(day-pd.Timedelta(hours=6),['t2m']);N=load(day+pd.Timedelta(hours=3),['lw_net'])
            for g in B[B.hr.eq(r.hour)].itertuples():
                i,j=np.argmin(abs(la-g.lat)),np.argmin(abs(lo-g.lon));v,d,e,night=[at(a,i,j) for a in (V,D,E,N)]
                assert all(np.isfinite(x).all() for a in (v,d,e,night) for x in a.values())
                h,w=hist[(g.cam,g.h)] if g.kind=='camera' else (np.array([g.z_native]),np.array([1.]))
                assert np.isclose(w.sum(),1)
                f=r33.a.layer_stats(h,r33.layers(v))[:,0];inv,_,ivt,_=r33.profile(v,g.z_native)
                pr,s,dm,co,ra,low=surface(v,d,e,night,h,w,g.tpi)
                extra=(1-f)*s
                z=dict(id=g.id,t=r.t,hr=r.hour,month=r.month,contact=w@f,inv_strength=inv,ivt700=ivt,
                       profile_rh95=w@pr,surface_rh95=w@s,shallow_extra=w@extra,dawn_moist=w@dm,cool_moist=w@co,
                       radiative_moist=w@ra,lowpos_shallow=low*(w@extra),lowpos_cool=low*(w@co))
                assert np.isfinite([z[k] for k in FEAT]).all();out.append(z)
            print('RF71 ERA',part,r.t,len(out),flush=True)
    Path('wx71').mkdir(exist_ok=True);pd.DataFrame(out).to_csv(f'wx71/part-{part:02}.csv.gz',index=False)
def measure(A,c):
    if c not in A:return pd.Series(np.nan,index=A.index)
    f=A[c].str.split(',',n=2,expand=True).reindex(columns=[0,1])
    return pd.to_numeric(f[0],errors='coerce').where(f[1].isin(['0','1','4','5']))
def station_year(a):
    r,year=a;u=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{r.site.removeprefix("NOAA_")}.csv'
    log=dict(site=r.site,year=year,url=u)
    try:
        for i in range(3):
            try:
                q=requests.get(u,timeout=50)
                if q.status_code in (200,404,403):break
            except requests.RequestException:
                if i==2:raise
            time.sleep(2**i)
        log['status']=q.status_code
        if q.status_code!=200:return [],log
        A=pd.read_csv(io.StringIO(q.text),dtype=str,low_memory=False)
        la=pd.to_numeric(A.LATITUDE,errors='coerce');lo=pd.to_numeric(A.LONGITUDE,errors='coerce');h=pd.to_numeric(A.ELEVATION,errors='coerce')
        # Same 500m-scale location, no historical station relocation.
        A=A[(km(la,lo,r.lat,r.lon)<=.5)&(abs(h-r.z_native)<=100)].copy()
        vis=measure(A,'VIS');vis=vis.where(vis.between(0,999998));temp=measure(A,'TMP');dew=measure(A,'DEW')
        tdvalid=temp.between(-800,600)&dew.between(-800,600)&(temp-dew).between(-5,800)
        dt=pd.to_datetime(A.DATE,errors='coerce',utc=True,format='mixed').dt.tz_convert('Asia/Tokyo')
        ht=dt.dt.round('h');dif=(dt-ht).abs().dt.total_seconds()
        B=pd.DataFrame(dict(t=ht,dif=dif,vis=vis,tdvalid=tdvalid,sat=(temp-dew).between(-5,10))).dropna(subset=['t','vis'])
        B=B[B.dif.le(600)].sort_values(['t','dif']).drop_duplicates('t')
        B=B[B.t.dt.year.eq(year)&B.t.dt.hour.isin(HR)&B.t.dt.month.between(5,10)].copy()
        B['month']=B.t.dt.month;B['hr']=B.t.dt.hour;B['lowvis']=B.vis<1000;B['satlowvis']=B.lowvis&B.sat
        rows=[]
        for (month,hr),b in B.groupby(['month','hr']):
            if len(b)<10:continue
            rows.append(dict(site=r.site,year=year,month=month,hr=hr,endpoint='lowvis',y=b.lowvis.mean(),n=len(b)))
            t=b[b.tdvalid]
            if len(t)>=10 and len(t)/len(b)>=.8:
                rows.append(dict(site=r.site,year=year,month=month,hr=hr,endpoint='satlowvis',y=t.satlowvis.mean(),n=len(t)))
        return rows,dict(log,valid_hours=len(B),month_hour_groups=len(rows))
    except Exception as e:return [],dict(log,error=str(e)[:300])
def observe():
    B=pd.read_csv(O/'groups.csv').query("kind=='station'").drop_duplicates('site')
    rows=[];logs=[]
    with ThreadPoolExecutor(10) as ex:
        for d,l in ex.map(station_year,[(r,y) for r in B.itertuples() for y in range(1991,2021)]):
            rows.extend(d);logs.append(l)
    pd.DataFrame(logs).to_csv(O/'noaa_audit.csv',index=False)
    D=pd.DataFrame(rows,columns=['site','year','month','hr','endpoint','y','n']);D.to_csv(O/'noaa_month_hours.csv',index=False)
    A=D.groupby(['site','month','hr','endpoint']).agg(y=('y','mean'),n=('n','sum'),years=('year','nunique')).reset_index()
    A=A[A.years.ge(10)];A=A[A.groupby(['site','hr','endpoint']).month.transform('nunique').eq(6)]
    A.groupby(['site','hr','endpoint']).agg(y=('y','mean'),n=('n','sum'),min_years=('years','min')).reset_index().to_csv(O/'station_labels.csv',index=False)
def fit(D,Q,cols):
    from sklearn.linear_model import Ridge
    p=Q.v12.to_numpy();w=1/D.region.map(D.region.value_counts()).to_numpy()
    y=D.y-D.v12
    # Equal total region weights; no fitting across held region or <=80 km.
    if not cols:d=np.full(len(Q),np.average(y,weights=w))
    else:
        a=D[cols].to_numpy();b=Q[cols].to_numpy();mu=np.average(a,axis=0,weights=w)
        sd=np.maximum(np.sqrt(np.average((a-mu)**2,axis=0,weights=w)),1e-6)
        d=Ridge(alpha=4.).fit((a-mu)/sd,y,sample_weight=w).predict(np.clip((b-mu)/sd,-3,3))
    return rel(p,d)
def score():
    B=pd.read_csv(O/'groups.csv');S=pd.read_csv(O/'schedule.csv');L=pd.read_csv(O/'camera_labels.csv');A=pd.read_csv(O/'station_labels.csv')
    X=pd.concat([pd.read_csv(f) for f in glob.glob('allwx71/**/part-*.csv.gz',recursive=True)],ignore_index=True)
    assert not X.duplicated(['id','t']).any()
    expect=B[['id','hr']].merge(S,left_on='hr',right_on='hour')[['id','t']]
    assert len(X)==len(expect) and len(X.merge(expect,on=['id','t'],validate='1:1'))==len(expect)
    B=B.merge(X.groupby('id')[FEAT].mean().reset_index(),on='id',validate='1:1').merge(L,on='id',how='left',validate='1:1')
    B=B.merge(A.query("endpoint=='lowvis'")[['site','hr','y','n']].rename(columns={'y':'station_y','n':'station_n'}),on=['site','hr'],how='left',validate='m:1')
    B['y']=B.y.fillna(B.station_y);B['n']=B.n.fillna(B.station_n)
    B.to_csv(O/'features.csv',index=False)
    out=[];audit=[]
    for panel in ['camera_only','camera_plus_lowvis']:
        T=B[B.y.notna() & (B.kind.eq('camera') | ((panel=='camera_plus_lowvis')&B.kind.eq('station')))]
        for reg,Q in B.groupby('region'):
            mask=T.region.ne(reg)
            for z in Q[['lat','lon']].drop_duplicates().itertuples():mask&=km(T.lat,T.lon,z.lat,z.lon)>80
            D=T[mask];assert D.region.nunique()>=2,(panel,reg)
            P=Q[['id','region','site','kind','hr','v12','rf57','rf63','rf70']].copy()
            for name,cols in ARMS.items():P[name]=fit(D,Q,cols)
            p=Q.v12.to_numpy()
            # Fixed physics-prior union and sign switch: no target outcomes.
            union=Q.contact+Q.shallow_extra
            P['union25']=rel(p,.25*(union-p))
            P['cloud_prior25']=rel(p,.25*(Q.contact-p))
            P['shallow25']=rel(p,.25*Q.shallow_extra)
            # Correction selected by the physical regime, not by observed error.
            # Low-position dawn-moisture gate blends the cloud-residual expert
            # with a positive shallow-contact prior; gate is fixed a priori.
            g=np.clip(.5-Q.tpi,0,1)*np.clip(2*Q.dawn_moist,0,1)
            P['regime_prior']=rel(p,(1-g)*(P.regime-p)+g*.25*Q.shallow_extra)
            P['rf63_regime_gate']=np.where(Q.rf63.notna(),rel(p,(1-g)*(Q.rf63-p)+g*(P.regime_prior-p)),np.nan)
            P['fitpanel']=panel;out.append(P)
            audit.append(dict(fitpanel=panel,target=reg,train_regions=D.region.nunique(),regions=';'.join(sorted(D.region.unique())),train_groups=len(D),station_groups=int(D.kind.eq('station').sum()),buffer_km=80))
    P=pd.concat(out,ignore_index=True);P.to_csv(O/'frozen_predictions.csv',index=False)
    sha=hashlib.sha256((O/'frozen_predictions.csv').read_bytes()).hexdigest()
    Y=pd.read_csv('target68b/seasons_scored.csv').query("panel=='exact_1991_2020' and season=='warm' and arm=='v12'").iloc[0]
    L=B[['id','kind','site','hr','y','n']].copy();L.loc[L.kind.eq('target'),['y','n']]=[Y.observed,Y.n]
    L=L[L.y.notna()].assign(endpoint=lambda q:np.where(q.kind.eq('station'),'lowvis','fog_observation'))
    Z=B[B.kind.eq('station')][['id','site','hr','kind']].merge(A.query("endpoint=='satlowvis'")[['site','hr','y','n']],on=['site','hr'],validate='1:1').assign(endpoint='satlowvis')
    L=pd.concat([L,Z],ignore_index=True)
    models=['v12','rf57','rf63','rf70']+list(ARMS)+['union25','cloud_prior25','shallow25','regime_prior','rf63_regime_gate']
    K=P.drop(columns=['kind','site','hr']).merge(L,on='id',validate='m:m').melt(id_vars=['id','region','fitpanel','kind','site','hr','y','n','endpoint'],value_vars=models,var_name='arm',value_name='prediction').dropna(subset=['prediction'])
    K['ae']=(K.prediction-K.y).abs();K['bias']=K.prediction-K.y
    K['comparison']=np.where(K.kind.eq('camera'),np.where(K.region.eq('Rausu'),'Rausu','RF70_camera'),K.kind)
    K.to_csv(O/'scores.csv',index=False);pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
    Q=K.groupby(['fitpanel','comparison','endpoint','region','arm']).agg(mae=('ae','mean'),bias=('bias','mean'),groups=('ae','size'),labels=('n','sum')).reset_index()
    Q.to_csv(O/'site_scores.csv',index=False)
    M=Q.groupby(['fitpanel','comparison','endpoint','arm']).agg(mae=('mae','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum')).reset_index()
    M.to_csv(O/'macro_scores.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(release_modified=False,RF63_fixed=True,frozen_sha256=sha,sampled_era_rows=len(X),station_labels=len(A),note='Research only; prior camera and Yashima outcomes already examined. Station 1991-2020 09/12/15 warm normals are new clock-matched aggregations of previously used stations. Low visibility and saturated low visibility are proxy endpoints, not verified fog. Camera-centred terrain position approximate. No night-frequency extrapolation.'),indent=2))
    print(M.to_string(index=False))
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prep':prep()
    elif cmd=='weather':weather(int(sys.argv[2]),int(sys.argv[3]))
    elif cmd=='observe':observe()
    elif cmd=='score':score()
