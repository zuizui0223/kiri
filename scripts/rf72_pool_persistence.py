"""RF72: 90 m multiscale terrain + overnight saturation persistence.
Fixed v1.2/RF63, legacy cohorts locked. New NOAA candidates never fitted.
Research only. Daytime May–Oct; no national extrapolation.
"""
import glob,sys,io,json,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests
import rf71_surface_cooling as prev
O=Path('rf72');O.mkdir(exist_ok=True)
HR=prev.HR
GEO=prev.GEO
TERR=['flat500','relief2000','depth2000','depth5000','closure','pool_gate']
WX=['persist_raw','persist_pool','pool_contact','moist_contact','pool_delta','cold_gain','dawn_cooling','cooling_persist','shallow_corrected']
FEAT=prev.FEAT+WX
ARMS={'bias':[],'geometry_refit':GEO,'multiscale_geometry':GEO+TERR,
      'rf71_regime_refit':prev.ARMS['regime'],
      'multiscale_cloud':GEO+TERR+prev.CLOUD,
      'saturation_persistence':GEO+TERR+prev.CLOUD+prev.RH+['persist_raw','moist_contact'],
      'pool_only':GEO+TERR+prev.CLOUD+['pool_contact','pool_delta','cold_gain'],
      'pool_persistence':GEO+TERR+prev.CLOUD+prev.RH+prev.COOL+WX,
      'without_cold_pool':GEO+TERR+prev.CLOUD+prev.RH+prev.COOL+['persist_raw','moist_contact','dawn_cooling'],
      'without_persistence':GEO+TERR+prev.CLOUD+prev.RH+prev.COOL+['pool_delta','cold_gain','shallow_corrected']}
def load_dem(lat,lon,cache):
    import stewartia_species as ss
    from rasterio.io import MemoryFile
    from rasterio.warp import reproject,Resampling
    from rasterio.transform import from_origin
    from rasterio.crs import CRS
    # Azimuthal equidistant 90m grid centred on location. 12 km envelope
    # gives valid context for a 5 km camera band and terrain neighbourhoods.
    n=267;step=90.;edge=(n/2)*step
    tr=from_origin(-edge,edge,step,step)
    crs=CRS.from_string(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs')
    z=np.full((n,n),np.nan,np.float32)
    rad=.115;rx=rad/np.cos(np.radians(lat))
    for j in range(int(np.floor(lat-rad)),int(np.floor(lat+rad))+1):
        for i in range(int(np.floor(lon-rx)),int(np.floor(lon+rx))+1):
            key=(j,i)
            if key not in cache:
                url=ss.glo90(i,j)
                r=requests.get(url,timeout=90)
                if r.status_code==404:cache[key]=(url,None)
                else:r.raise_for_status();cache[key]=(url,r.content)
            url,data=cache[key]
            if data is None:continue
            out=np.full_like(z,np.nan)
            with MemoryFile(data) as m,m.open() as src:
                a=src.read(1,masked=True).astype(np.float32).filled(np.nan)
                reproject(a,out,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,
                          dst_transform=tr,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.bilinear)
            valid=np.isfinite(out)&(out>=0)&(out<5000);z[valid]=out[valid]
    return z
def terrain(z):
    from scipy.ndimage import gaussian_filter,shift
    valid=np.isfinite(z);a=np.nan_to_num(z,nan=0.);weight=valid.astype(float)
    def mean_sd(radius):
        # Gaussian scale is sigma=radius/2, truncated at 2 sigma.
        sig=radius/180
        den=gaussian_filter(weight,sig,truncate=2.,mode='constant')
        m=gaussian_filter(a,sig,truncate=2.,mode='constant')/np.maximum(den,1e-6)
        m2=gaussian_filter(a*a,sig,truncate=2.,mode='constant')/np.maximum(den,1e-6)
        return m,np.sqrt(np.maximum(m2-m*m,0)),den
    m500,s500,d500=mean_sd(500);m2,s2,d2=mean_sd(2000);m5,_,d5=mean_sd(5000)
    # Eight sector sample elevations at 1.5 km, smoothed over 500 m.
    # Minimum directional barrier approximates the lowest drainage outlet;
    # this is a geometric proxy and not a dynamical trajectory.
    rings=[]
    for a0 in np.arange(8)*np.pi/4:
        dy,dx=np.sin(a0)*1500/90,np.cos(a0)*1500/90
        v=shift(m500,(dy,dx),order=1,cval=np.nan)
        den=shift(d500,(dy,dx),order=1,cval=0.)
        rings.append(np.where(den>.75,v,np.nan))
    ring=np.stack(rings);good=np.isfinite(ring).sum(0)>=6
    minimum=np.min(np.where(np.isfinite(ring),ring,np.inf),axis=0)
    cl=np.where(good,np.clip((minimum-z)/100,0,1),0)
    flat=np.exp(-s500/30)
    dep2=np.clip((m2-z)/100,0,2);dep5=np.clip((m5-z)/250,0,2)
    gate=np.clip(.60*flat+.25*np.clip(dep2,0,1)+.15*cl,0,1)
    features=np.stack([flat,s2,dep2,dep5,cl,gate],axis=-1)
    ok=valid&(d500>.80)&(d2>.75)&(d5>.65)&good&np.isfinite(features).all(-1)
    return features,ok
def select_new(B,ref):
    """Station candidates based only on archive metadata, map support and geography."""
    import rasterio as rio
    import rf33_seasonal_physics as r33
    u='https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv'
    r=requests.get(u,timeout=120);r.raise_for_status()
    A=pd.read_csv(io.StringIO(r.text),dtype=str);A.columns=A.columns.str.strip()
    for c,new in [('LAT','lat'),('LON','lon'),('ELEV(M)','elev')]:A[new]=pd.to_numeric(A[c],errors='coerce')
    A['sid']=A.USAF.str.zfill(6)+A.WBAN.str.zfill(5)
    A['station_name']=A['STATION NAME']
    A['start']=pd.to_numeric(A.BEGIN.str[:4],errors='coerce');A['end']=pd.to_numeric(A.END.str[:4],errors='coerce')
    A=A[A.CTRY.eq('JA')&A.elev.ge(550)&A.lat.between(24,46)&A.lon.between(123,147)&(np.minimum(A.end,2020)-np.maximum(A.start,1991)+1>=10)].copy()
    # RF55 prior catalog and all RF31 reference locations are prior evidence.
    old=pd.read_csv('rf55/catalog.csv');old=old[old.lat.notna()&old.lon.notna()]
    pr=ref[ref.cam.isin(r33.p.PROTECTED)].drop_duplicates('cam')
    rows=[];eligible=[];cohort=[]
    with rio.open(prev.onefile('v12/**/*_method.tif')) as m,rio.open(prev.onefile('v12/**/*_fog_by_hour_may-oct.tif')) as f:
        assert f.count==8 and np.allclose(f.scales,1e-4)
        for r in A.sort_values(['start','sid']).itertuples():
            sid='NOAA_'+r.sid; dist=float(np.min(prev.km(old.lat,old.lon,r.lat,r.lon)))
            prot=float(np.min(prev.km(pr.lat,pr.lon,r.lat,r.lon)))
            near=float(np.min(prev.km(B.lat,B.lon,r.lat,r.lon)))
            method=int(next(m.sample([(r.lon,r.lat)]))[0])
            p=np.asarray(next(f.sample([(r.lon,r.lat)])),float)[np.array(HR)//3]/10000
            rec=dict(site=sid,name=r.station_name,lat=r.lat,lon=r.lon,elev=r.elev,first=r.start,last=r.end,method=method,
                     prior_site_km=dist,prior_cohort_km=near,protected_camera_km=prot,valid_p=bool(np.all((p>=0)&(p<=1))))
            reason='eligible'
            if sid in set(old.site) or dist<5 or near<5:reason='prior or duplicate site'
            elif prot<=5 or method!=1:reason='outside unprotected product'
            elif not rec['valid_p']:reason='invalid raster'
            elif any(prev.km(r.lat,r.lon,a,b)<5 for a,b in cohort):reason='duplicate new site'
            if reason=='eligible':
                cohort.append((r.lat,r.lon))
                for hr,val in zip(HR,p):
                    eligible.append(dict(site=sid,region=sid,kind='new_station',cam=-1,h=r.elev,hr=hr,lat=r.lat,lon=r.lon,
                          z_native=r.elev,dz=np.nan,subgrid_sd=np.nan,tpi=np.nan,v12=val,rf57=np.nan,rf63=np.nan,rf70=np.nan))
            rows.append(dict(**rec,reason=reason))
    pd.DataFrame(rows).to_csv(O/'candidate_inventory.csv',index=False)
    print('new metadata candidates',len(rows),'geographically eligible',len(eligible)//3,flush=True)
    return pd.DataFrame(eligible,columns=B.columns)
def prep():
    # Verify hash against prior RF63 and preserve RF71 groups/predictions.
    h=hashlib.sha256(Path('scripts/rf63_bias_biology_transfer.py').read_bytes()).hexdigest()
    assert h=='d6e24f376358940179cc49c6aaa7ed77cdba798f18ac56e7335a4430978c4f80'
    P=Path('rf71in');B=pd.read_csv(P/'groups.csv')
    assert len(B)==190 and B.kind.value_counts().to_dict()=={'camera':171,'station':18,'target':1}
    protected=pd.read_csv(P/'protected_unchanged.csv');assert len(protected)==108 and np.array_equal(protected.v12,protected.rf71)
    protected.assign(rf72=protected.v12).to_csv(O/'protected_unchanged.csv',index=False)
    ref=pd.read_csv('rf33prep/reference.csv');N=select_new(B,ref)
    B=pd.concat([B,N],ignore_index=True);B['id']=np.arange(len(B));cache={};rm=[];audit=[]
    for c in TERR:B[c]=np.nan
    for (lat,lon),q in B.groupby(['lat','lon']):
        z=load_dem(lat,lon,cache);f,valid=terrain(z)
        iy,ix=np.indices(z.shape);d=90*np.hypot(iy-(z.shape[0]-1)/2,ix-(z.shape[1]-1)/2)
        centre=(z.shape[0]//2,z.shape[1]//2)
        for g in q.itertuples():
            if g.kind=='new_station':
                # Match actual local terrain first; never move to a favourable cell.
                pix=z[centre]
                if not np.isfinite(pix) or abs(pix-g.z_native)>100:
                    rm.append(g.id);audit.append(dict(id=g.id,site=g.site,reason='native height mismatch',native=pix,reported=g.z_native));continue
                near=z[(d<=350)&np.isfinite(z)]
                if len(near)<4:rm.append(g.id);continue
                B.loc[g.Index,'dz']=g.z_native-pix;B.loc[g.Index,'subgrid_sd']=np.std(near)
                zz=z[(d<=5000)&np.isfinite(z)];p10,med,p90=np.percentile(zz,[10,50,90])
                B.loc[g.Index,'tpi']=np.clip((g.z_native-med)/max(p90-p10,100),-2,2)
            if g.kind=='camera':
                # Approximate terrain band within camera-centred search support,
                # never claim a unique photographed pixel or exact microtopography.
                ok=valid&(d<=5000)&(abs(z-g.h)<=100)
                if ok.sum()<5:
                    ok=valid&(d<=6500)&(abs(z-g.h)<=150)
                if ok.sum()<5:
                    # Explicitly diagnose terrain support failure rather than
                    # silently fabricate a band; use nearest height support.
                    ok=valid&(d<=6500)
                    assert ok.sum()>=5
                    jj=np.flatnonzero(ok);ii=jj[np.argsort(np.abs(z.ravel()[jj]-g.h))[:20]]
                    ok=np.zeros(z.shape,bool);ok.ravel()[ii]=True
                a=-.5*((z[ok]-g.h)/75)**2;w=np.exp(a-a.max());w=w/w.sum()
                val=w@f[ok]
            else:
                ok=valid&(d<=180)
                if not ok.any():ok=valid&(d<=500)
                if not ok.any():
                    if g.kind=='new_station':rm.append(g.id);continue
                    raise ValueError(f'missing exact-site DEM {g.site}')
                val=f[ok].mean(0)
            assert np.isfinite(val).all()
            B.loc[g.Index,TERR]=val
            audit.append(dict(id=g.id,site=g.site,reason='accepted',native=z[centre],reported=g.z_native,support=int(ok.sum()),
                              support_min=float(np.nanmin(z[ok])),support_max=float(np.nanmax(z[ok]))))
        print('terrain',lat,lon,len(q),flush=True)
    B=B[~B.id.isin(rm)].copy();assert len(B[B.kind.ne('new_station')])==190 and np.isfinite(B[GEO+TERR]).all().all()
    pd.DataFrame(audit).to_csv(O/'terrain_audit.csv',index=False)
    pd.DataFrame([dict(lat=k[0],lon=k[1],url=v[0],sha256=hashlib.sha256(v[1]).hexdigest() if v[1] else None) for k,v in cache.items()]).to_csv(O/'dem_sources.csv',index=False)
    B.to_csv(O/'groups.csv',index=False)
    for name in ['camera_labels.csv','schedule.csv','histograms.csv.gz','station_labels.csv']:
        import shutil
        shutil.copyfile(P/name,O/name)
    print('prepared',B.kind.value_counts().to_dict(),flush=True)
def persistence(v,h,w,history,cloud,gate,hr):
    """Smooth near-ground saturation and uninterrupted 3h contact from 18 JST.
    AGL proximity protects against projecting a valley surface onto a summit.
    Fixed cold anomaly <=3 K, decays after sunrise; no label-dependent tuning.
    """
    p=np.array([500,550,600,650,700,750,800,850,875,900,925,950,975,1000],float)
    sp=float(v['sp'])/100;z=v['z']/9.80665
    ok=(p<=sp)&np.isfinite(z+v['t'])
    assert ok.sum()>=2
    zs=z[ok][-1]-287.05*float(v['t2m'])/9.80665*np.log(sp/p[ok][-1])
    dh=h-zs;prox=np.exp(-abs(dh)/350)
    def es(T):
        c=np.clip(T-273.15,-70,60);return 6.112*np.exp(17.67*c/(c+243.5))
    ps=np.exp(-9.80665*dh/(287.05*float(v['t2m'])))
    d0=history[0]['t2m'];dawn=history[4]
    cool=np.clip((float(d0)-float(dawn['t2m']))/6,0,1)
    calm=np.clip(1-np.hypot(float(dawn['u10']),float(dawn['v10']))/6,0,1)
    # Night net longwave radiation is the 03 JST value, in W m^-2.
    rad=np.clip(-float(history[3]['lw_net'])/80,0,1)
    strength=3*gate*calm*(.5*cool+.5*rad)
    raw=[];pool=[]
    for i,q in enumerate(history):
        T=float(q['t2m'])-.0065*dh;e=es(float(q['d2m']))*ps
        age=max(0,3*(i-4))
        anomaly=strength*(min(1,i/2) if i<=4 else np.exp(-age/5))
        def sat(t):return np.clip((e/es(t)-.85)/.15,0,1)
        raw.append(sat(T));pool.append(sat(T-anomaly))
    raw=np.array(raw);pool=np.array(pool)
    # Duration proxy: consecutive backward samples in a soft occupancy sequence.
    # Sum products gives expected uninterrupted intervals, max 9h.
    def dur(a):
        alive=np.ones(len(h));total=np.zeros(len(h))
        for x in a[-3:][::-1]:
            alive*=x;total+=alive
        return total/3
    dr,dp=dur(raw),dur(pool)
    m=(1-cloud)*raw[-1]*prox
    q=(1-cloud)*pool[-1]*prox
    rec=dict(persist_raw=w@(dr*prox),persist_pool=w@(dp*prox),pool_contact=w@(q*dp),
             moist_contact=w@(m*dr),pool_delta=w@np.maximum(q-m,0),cold_gain=strength*np.exp(-max(0,hr-6)/5),
             dawn_cooling=cool,cooling_persist=w@(dp*prox)*cool*calm,shallow_corrected=w@q)
    assert np.isfinite(list(rec.values())).all();return rec
def weather(part,n):
    import rf33_seasonal_physics as r33
    ds,fac=r33.open_era();B=pd.read_csv(O/'groups.csv')
    S=pd.read_csv(O/'schedule.csv').sort_values('t');S=S.iloc[np.array_split(np.arange(len(S)),n)[part]]
    H=pd.read_csv(O/'histograms.csv.gz');hist={(int(c),h):(q.height.to_numpy(),q.w.to_numpy()) for (c,h),q in H.groupby(['cam','h'])}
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
                v=np.asarray(x.values,np.float32);return k,v/fac if k=='lw_net' else v
            except Exception as e:print('retry',ts,k,attempt,str(e)[:120],flush=True);time.sleep(2**attempt)
        raise RuntimeError(f'missing ERA5 {ts} {k}')
    out=[];primary=['z','t','q','cc','lw','sp','t2m','d2m','u','v']
    def at(d,i,j):return {k:v[...,i,j] for k,v in d.items()}
    with ThreadPoolExecutor(12) as pool:
        for row in S.itertuples():
            ts=pd.Timestamp(row.t);day=(ts+pd.Timedelta(hours=9)).normalize()-pd.Timedelta(hours=9)
            clocks=list(range(-6,row.hour+1,3));assert clocks[-1]==row.hour
            jobs=[(ts,k) for k in primary]
            for t in clocks[:-1]:
                jobs.extend((day+pd.Timedelta(hours=t),k) for k in ['t2m','d2m']+(['u10','v10'] if t==6 else [])+(['lw_net'] if t==3 else []))
            R={}
            for (tt,k),(_,v) in zip(jobs,pool.map(lambda x:read(*x),jobs)):R.setdefault(tt,{})[k]=v
            V=R[ts]
            for g in B[B.hr.eq(row.hour)].itertuples():
                i,j=np.argmin(abs(la-g.lat)),np.argmin(abs(lo-g.lon))
                v=at(V,i,j);history=[at(R[day+pd.Timedelta(hours=t)],i,j) for t in clocks]
                assert all(np.isfinite(x).all() for a in history for x in a.values())
                h,w=hist[(g.cam,g.h)] if g.kind=='camera' else (np.array([g.z_native]),np.array([1.]))
                assert np.isclose(w.sum(),1)
                f=r33.a.layer_stats(h,r33.layers(v))[:,0];inv,_,ivt,_=r33.profile(v,g.z_native)
                pr,s,dm,co,ra,low=prev.surface(v,history[4],history[0],history[3],h,w,g.tpi)
                extra=(1-f)*s
                rec=dict(id=g.id,t=row.t,hr=row.hour,month=row.month,contact=w@f,inv_strength=inv,ivt700=ivt,
                    profile_rh95=w@pr,surface_rh95=w@s,shallow_extra=w@extra,dawn_moist=w@dm,cool_moist=w@co,
                    radiative_moist=w@ra,lowpos_shallow=low*(w@extra),lowpos_cool=low*(w@co),**persistence(v,h,w,history,f,g.pool_gate,row.hour))
                assert np.isfinite([rec[k] for k in FEAT]).all();out.append(rec)
            print('RF72 ERA',part,row.t,len(out),flush=True)
    Path('wx72').mkdir(exist_ok=True);pd.DataFrame(out).to_csv(f'wx72/part-{part:02}.csv.gz',index=False)
def observe():
    B=pd.read_csv(O/'groups.csv').query("kind=='new_station'").drop_duplicates('site')
    rows=[];logs=[]
    with ThreadPoolExecutor(12) as ex:
        for d,l in ex.map(prev.station_year,[(r,y) for r in B.itertuples() for y in range(1991,2021)]):
            rows.extend(d);logs.append(l)
    D=pd.DataFrame(rows,columns=['site','year','month','hr','endpoint','y','n'])
    D.to_csv(O/'new_month_hours.csv',index=False);pd.DataFrame(logs,columns=list(dict.fromkeys(k for x in logs for k in x)) or ['site','year','status']).to_csv(O/'new_noaa_audit.csv',index=False)
    A=D.groupby(['site','month','hr','endpoint']).agg(y=('y','mean'),n=('n','sum'),years=('year','nunique')).reset_index()
    A=A[A.years.ge(10)];A=A[A.groupby(['site','hr','endpoint']).month.transform('nunique').eq(6)]
    A.groupby(['site','hr','endpoint']).agg(y=('y','mean'),n=('n','sum'),min_years=('years','min')).reset_index().to_csv(O/'new_station_labels.csv',index=False)
def score():
    B=pd.read_csv(O/'groups.csv');S=pd.read_csv(O/'schedule.csv');L=pd.read_csv(O/'camera_labels.csv')
    A=pd.read_csv(O/'station_labels.csv')
    X=pd.concat([pd.read_csv(f) for f in glob.glob('allwx72/**/part-*.csv.gz',recursive=True)],ignore_index=True)
    exp=B[['id','hr']].merge(S,left_on='hr',right_on='hour')[['id','t']]
    assert not X.duplicated(['id','t']).any() and len(X)==len(exp) and len(X.merge(exp,on=['id','t'],validate='1:1'))==len(exp)
    B=B.merge(X.groupby('id')[FEAT].mean().reset_index(),on='id',validate='1:1').merge(L,on='id',how='left',validate='1:1')
    B=B.merge(A.query("endpoint=='lowvis'")[['site','hr','y','n']].rename(columns={'y':'station_y','n':'station_n'}),on=['site','hr'],how='left',validate='m:1')
    B['y']=B.y.fillna(B.station_y);B['n']=B.n.fillna(B.station_n)
    assert B[B.kind.isin(['target','new_station'])].y.isna().all()
    B.to_csv(O/'features.csv',index=False)
    old=pd.read_csv('rf71in/frozen_predictions.csv');out=[];audit=[]
    for panel in ['camera_only','camera_plus_lowvis']:
        T=B[B.y.notna() & (B.kind.eq('camera') | ((panel=='camera_plus_lowvis')&B.kind.eq('station')))]
        for reg,Q in B.groupby('region'):
            mask=T.region.ne(reg)
            for z in Q[['lat','lon']].drop_duplicates().itertuples():mask&=prev.km(T.lat,T.lon,z.lat,z.lon)>80
            D=T[mask];assert D.region.nunique()>=2,(panel,reg)
            P=Q[['id','region','site','kind','hr','v12','rf57','rf63','rf70']].copy()
            for name,cols in ARMS.items():P[name]=prev.fit(D,Q,cols)
            p=Q.v12.to_numpy();g=Q.pool_gate.to_numpy()
            # Fixed shallow occupancy addition and physics gate. Positive and
            # relative caps unchanged; no artificial sign change for ridge sites.
            P['pool_prior25']=prev.rel(p,.25*Q.pool_contact)
            P['pool_prior100']=prev.rel(p,Q.pool_contact)
            P['shallow_prior100']=prev.rel(p,Q.shallow_corrected)
            P['union25']=prev.rel(p,.25*(Q.contact+Q.shallow_corrected-p))
            P['rf63_pool_gate']=np.where(Q.rf63.notna(),prev.rel(p,(1-g)*(Q.rf63-p)+g*Q.pool_contact),np.nan)
            # For RF70-covered points, retain its correction in nonflat terrain;
            # otherwise use the no-biology cloud fit, not a fabricated RF70 value.
            base=np.where(Q.rf70.notna(),Q.rf70,P.multiscale_cloud)
            P['two_regime_gate']=prev.rel(p,(1-g)*(base-p)+g*Q.pool_contact)
            P['fitpanel']=panel;out.append(P)
            audit.append(dict(fitpanel=panel,target=reg,train_regions=D.region.nunique(),regions=';'.join(sorted(D.region.unique())),train_groups=len(D),station_groups=int(D.kind.eq('station').sum()),buffer_km=80))
    P=pd.concat(out,ignore_index=True)
    cols=['id','fitpanel','geometry','regime','regime_prior','rf63_regime_gate']
    old=old[cols].rename(columns={c:'rf71_'+c for c in cols[2:]});P=P.merge(old,on=['id','fitpanel'],how='left',validate='1:1')
    P.to_csv(O/'frozen_predictions.csv',index=False);sha=hashlib.sha256((O/'frozen_predictions.csv').read_bytes()).hexdigest()
    # Only after predictions are frozen, read outcome for Yashima and new sites.
    N=pd.read_csv(O/'new_station_labels.csv')
    Y=pd.read_csv('target68b/seasons_scored.csv').query("panel=='exact_1991_2020' and season=='warm' and arm=='v12'").iloc[0]
    L=B[['id','kind','site','hr','y','n']].copy();L.loc[L.kind.eq('target'),['y','n']]=[Y.observed,Y.n]
    L=L[L.y.notna()].assign(endpoint=lambda q:np.where(q.kind.eq('station'),'lowvis','fog_observation'))
    Z=B[B.kind.isin(['station','new_station'])][['id','site','hr','kind']].merge(pd.concat([A.query("endpoint=='satlowvis'"),N],ignore_index=True)[['site','hr','endpoint','y','n']],on=['site','hr'],validate='1:m')
    L=pd.concat([L,Z],ignore_index=True)
    models=['v12','rf57','rf63','rf70']+list(ARMS)+['pool_prior25','pool_prior100','shallow_prior100','union25','rf63_pool_gate','two_regime_gate']+['rf71_'+c for c in cols[2:]]
    K=P.drop(columns=['kind','site','hr']).merge(L,on='id',validate='m:m').melt(id_vars=['id','region','fitpanel','kind','site','hr','y','n','endpoint'],value_vars=models,var_name='arm',value_name='prediction').dropna(subset=['prediction'])
    K['ae']=(K.prediction-K.y).abs();K['bias']=K.prediction-K.y
    K['comparison']=np.where(K.kind.eq('camera'),np.where(K.region.eq('Rausu'),'Rausu','RF70_camera'),K.kind)
    K.to_csv(O/'scores.csv',index=False);pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
    Q=K.groupby(['fitpanel','comparison','endpoint','region','arm']).agg(mae=('ae','mean'),bias=('bias','mean'),groups=('ae','size'),labels=('n','sum')).reset_index()
    Q.to_csv(O/'site_scores.csv',index=False)
    M=Q.groupby(['fitpanel','comparison','endpoint','arm']).agg(mae=('mae','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum')).reset_index()
    M.to_csv(O/'macro_scores.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(release_modified=False,RF63_fixed=True,frozen_sha256=sha,weather_rows=len(X),new_station_candidates=int(B[B.kind.eq('new_station')].site.nunique()),new_station_labels=len(N),new_station_sites=int(N.site.nunique()),note='Research only. Yashima retrospective holdout; NOAA low visibility proxy. Newly screened stations entirely excluded from training; nearby legacy locations excluded by 80km. No product extrapolation. Terrain and cold anomaly are proxies, not observed flow.'),indent=2))
    print(M.to_string(index=False))
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prep':prep()
    elif cmd=='weather':weather(int(sys.argv[2]),int(sys.argv[3]))
    elif cmd=='observe':observe()
    elif cmd=='score':score()
