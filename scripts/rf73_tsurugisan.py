"""RF73: ascertain Tsurugisan station geolocation before scoring.
Do not choose a pixel using observed fog. Published coordinates only.
1981–90 hourly visibility is an explicitly out-of-period diagnostic.
"""
from pathlib import Path
import sys,json,hashlib,shutil
import pandas as pd,numpy as np
import rf72_pool_persistence as m
import rf71_surface_cooling as p
O=Path('rf73');O.mkdir(exist_ok=True)
Z=1944.8
def prep():
    import rasterio as rio
    import rf33_seasonal_physics as r33
    R=pd.read_csv('rf33prep/reference.csv');pr=R[R.cam.isin(r33.p.PROTECTED)].drop_duplicates('cam')
    J=pd.read_csv('stationaudit/jma_station_history.csv')
    J=J[(J.code==894)&(J.start<=19810101)&(J.end>=19810101)]
    assert len(J)==1
    j=J.iloc[0]
    coords={'JMA_history':(j.lat,j.lon),'NOAA_reported':(33.850,134.10),'published_2017':(33+51/60,134+5.8/60)}
    cache={};out=[];groups=[]
    with rio.open(p.onefile('v12/**/*_method.tif')) as a,rio.open(p.onefile('v12/**/*_fog_by_hour_may-oct.tif')) as f:
        for site,(lat,lon) in coords.items():
            z=m.load_dem(lat,lon,cache);feat,valid=m.terrain(z)
            iy,ix=np.indices(z.shape);d=90*np.hypot(iy-(z.shape[0]-1)/2,ix-(z.shape[1]-1)/2)
            centre=float(z[z.shape[0]//2,z.shape[1]//2]);near=z[(d<=350)&np.isfinite(z)]
            v=z[(d<=5000)&np.isfinite(z)];p10,med,p90=np.percentile(v,[10,50,90])
            method=int(next(a.sample([(lon,lat)]))[0]);v12=np.array(next(f.sample([(lon,lat)])),float)/10000
            protect=float(np.min(p.km(pr.lat,pr.lon,lat,lon)))
            # Use documented primary coordinate, never choose by proximity to y.
            accept=bool(site=='JMA_history' and abs(centre-Z)<=100 and method==1 and protect>5)
            out.append(dict(coordinate=site,lat=lat,lon=lon,dem90=centre,z_station=Z,dz=Z-centre,dem350_min=near.min(),dem350_max=near.max(),method=method,protected_camera_km=protect,accepted_primary=accept,v12_9=v12[3],v12_15=v12[5]))
            if accept:
                terrain=dict(zip(m.TERR,feat[valid&(d<=180)].mean(0)))
                for k,hr in enumerate([9,15]):
                    groups.append(dict(site='Tsurugisan',region='Shikoku-Tsurugisan',kind='historical_station',cam=-1,h=Z,hr=hr,lat=lat,lon=lon,z_native=Z,dz=Z-centre,subgrid_sd=np.std(near),tpi=np.clip((Z-med)/max(p90-p10,100),-2,2),v12=v12[hr//3],id=200000+k,**terrain))
    pd.DataFrame(out).to_csv(O/'coordinate_audit.csv',index=False)
    (O/'eligible.txt').write_text('true' if groups else 'false')
    print(pd.DataFrame(out).to_string(index=False),flush=True)
    if groups:
        pd.DataFrame(groups).to_csv(O/'groups.csv',index=False)
        # 120 independent dates per clock in each period, fixed calendar days,
        # not selected from observed fog. Normal and historical separate.
        rows=[]
        for period,years in [('historical',range(1981,1991)),('normal',range(1991,2021))]:
            for i,y in enumerate(years):
                for mo in range(5,11):
                    for hr in [9,15]:
                        days=[5,20] if period=='historical' else ([5] if (i+mo+hr//3)%3!=0 else [])
                        for day in days:
                            rows.append(dict(t=(pd.Timestamp(y,mo,day,hr)-pd.Timedelta(hours=9)).isoformat(),hour=hr,month=mo,period=period))
        S=pd.DataFrame(rows);assert S.groupby(['period','hour']).size().eq(120).all()
        S.to_csv(O/'schedule.csv',index=False)
        shutil.copyfile('rf72recovered/histograms.csv.gz',O/'histograms.csv.gz')
def weather(part,n):
    m.O=O;m.weather(part,n)
def score():
    if (O/'eligible.txt').read_text()!='true':return
    B=pd.read_csv('rf72recovered/features.csv');Q=pd.read_csv(O/'groups.csv')
    X=pd.concat([pd.read_csv(f) for f in Path('allwx73').rglob('part-*.csv.gz')],ignore_index=True)
    S=pd.read_csv(O/'schedule.csv');E=Q[['id','hr']].merge(S,left_on='hr',right_on='hour')[['id','t']]
    assert len(X)==len(E) and not X.duplicated(['id','t']).any() and len(X.merge(E,on=['id','t'],validate='1:1'))==len(E)
    X=X.merge(S[['t','period']],on='t',validate='m:1');out=[]
    for period,F in X.groupby('period'):
        G=Q.merge(F.groupby('id')[m.FEAT].mean().reset_index(),on='id',validate='1:1')
        for panel in ['camera_only','camera_plus_lowvis']:
            D=B[B.y.notna() & (B.kind.eq('camera') | ((panel=='camera_plus_lowvis')&B.kind.eq('station')))]
            D=D[p.km(D.lat,D.lon,G.lat.iloc[0],G.lon.iloc[0])>80]
            P=G[['hr','v12']].copy()
            for arm,cols in m.ARMS.items():P[arm]=p.fit(D,G,cols)
            P['cloud_contact_raw']=G.contact
            P['shallow_prior100']=p.rel(G.v12.to_numpy(),G.shallow_corrected)
            P['pool_prior100']=p.rel(G.v12.to_numpy(),G.pool_contact)
            P['period']=period;P['fitpanel']=panel;out.append(P)
    P=pd.concat(out,ignore_index=True);P.to_csv(O/'frozen_predictions.csv',index=False)
    sha=hashlib.sha256((O/'frozen_predictions.csv').read_bytes()).hexdigest()
    Y=pd.read_csv('stationaudit/station_year_audit.csv').query("site=='NOAA_47894099999' and 1981<=year<=1990")
    A=Y.groupby(['endpoint','hr','month']).agg(y=('y','mean'),years=('year','nunique'),n=('n','sum')).reset_index()
    assert len(A)==24 and A.years.eq(10).all()
    L=A.groupby(['endpoint','hr']).agg(y=('y','mean'),n=('n','sum')).reset_index()
    K=P.merge(L,on='hr').melt(id_vars=['hr','period','fitpanel','endpoint','y','n'],var_name='arm',value_name='prediction')
    K['ae']=abs(K.prediction-K.y);K.to_csv(O/'scores.csv',index=False)
    U=K.groupby(['endpoint','period','fitpanel','arm']).agg(mae=('ae','mean')).reset_index();U.to_csv(O/'macro_scores.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(frozen_sha256=sha,weather_rows=len(X),observed='1981–1990 09/15 JST May–October',warning='All v1.2-based scores compare a 1991–2020 map with earlier observations; historical ERA5 features contrast only, not a period-matched reconstruction. lowvis and satlowvis proxies; no direct fog label. No product change, no retraining of RF63.'),indent=2))
    print(U.to_string(index=False))
if __name__=='__main__':
    if sys.argv[1]=='prep':prep()
    elif sys.argv[1]=='weather':weather(int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='score':score()
