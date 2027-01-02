"""RF72B: truly separate published Sugadaira dry-fog aggregate validation.
No fitting on literature outcomes, no invented warm/hourly truth.
Also audit legacy station georeference/observation archives before using them.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,io,json,hashlib,zipfile,shutil
import numpy as np,pandas as pd,requests
import rf72_pool_persistence as m
import rf71_surface_cooling as p
O=Path('rf72b');O.mkdir(exist_ok=True)
LAT=36+(31+25/60)/60;LON=138+(20+52/60)/60;ELEV=1320.
SUGA='Sugadaira_SRS'
def prep():
    import rasterio as rio
    import rf33_seasonal_physics as r33
    ref=pd.read_csv('rf33prep/reference.csv');pr=ref[ref.cam.isin(r33.p.PROTECTED)].drop_duplicates('cam')
    P=Path('rf72base')
    B=pd.read_csv(P/'groups.csv');assert len(B)==190
    assert np.min(p.km(pr.lat,pr.lon,LAT,LON))>5
    cache={};z=m.load_dem(LAT,LON,cache);feat,valid=m.terrain(z)
    iy,ix=np.indices(z.shape);d=90*np.hypot(iy-(z.shape[0]-1)/2,ix-(z.shape[1]-1)/2)
    centre=z[z.shape[0]//2,z.shape[1]//2];assert np.isfinite(centre) and abs(centre-ELEV)<=100,(centre,ELEV)
    near=z[(d<=350)&np.isfinite(z)];v=z[(d<=5000)&np.isfinite(z)];p10,med,p90=np.percentile(v,[10,50,90])
    sample=valid&(d<=180);assert sample.any()
    terrain=dict(zip(m.TERR,feat[sample].mean(0)))
    rows=[];raster=[]
    with rio.open(p.onefile('v12/**/*_method.tif')) as a,rio.open(p.onefile('v12/**/*_fog_by_hour_may-oct.tif')) as f,rio.open(p.onefile('v12/**/*_fog_without_rain_by_hour_may-oct.tif')) as g,rio.open(p.onefile('v12/**/*_fog_without_rain.tif')) as ann:
        method=int(next(a.sample([(LON,LAT)]))[0]);assert method==1,method
        warm=np.array(next(f.sample([(LON,LAT)])),float)/10000
        dry=np.array(next(g.sample([(LON,LAT)])),float)/10000
        annual=float(next(ann.sample([(LON,LAT)],indexes=3))[0])/10000
        assert np.all((warm>=0)&(warm<=1)) and np.all((dry>=0)&(dry<=warm+1e-4)) and 0<=annual<=1
        for j,hr in enumerate(p.HR):
            i=hr//3;val=warm[i]
            rows.append(dict(site=SUGA,region='Sugadaira',kind='literature',cam=-1,h=ELEV,hr=hr,lat=LAT,lon=LON,z_native=ELEV,dz=ELEV-centre,subgrid_sd=np.std(near),tpi=np.clip((ELEV-med)/max(p90-p10,100),-2,2),v12=val,rf57=np.nan,rf63=np.nan,rf70=np.nan,id=100000+j,**terrain))
            raster.append(dict(id=100000+j,hr=hr,method=method,warm_total=val,warm_dry=dry[i],annual_dry=annual))
    D=pd.DataFrame(rows);D.to_csv(O/'groups.csv',index=False);pd.DataFrame(raster).to_csv(O/'dry_baseline.csv',index=False)
    for name in ['schedule.csv','histograms.csv.gz']:shutil.copyfile(P/name,O/name)
    pd.DataFrame([dict(lat=k[0],lon=k[1],url=v[0],sha256=hashlib.sha256(v[1]).hexdigest() if v[1] else None) for k,v in cache.items()]).to_csv(O/'dem_sources.csv',index=False)
    print('Sugadaira',D.to_string(index=False),flush=True)
def weather(part,n):
    m.O=O;m.weather(part,n)
def score():
    B=pd.read_csv('rf72recovered/features.csv');Q=pd.read_csv(O/'groups.csv')
    X=pd.concat([pd.read_csv(f) for f in Path('allwx_suga').rglob('part-*.csv.gz')],ignore_index=True)
    S=pd.read_csv(O/'schedule.csv');expected=Q[['id','hr']].merge(S,left_on='hr',right_on='hour')[['id','t']]
    assert len(X)==len(expected) and not X.duplicated(['id','t']).any() and len(X.merge(expected,on=['id','t'],validate='1:1'))==len(expected)
    Q=Q.merge(X.groupby('id')[m.FEAT].mean().reset_index(),on='id',validate='1:1')
    Q.to_csv(O/'features.csv',index=False);out=[];audit=[]
    for panel in ['camera_only','camera_plus_lowvis']:
        T=B[B.y.notna() & (B.kind.eq('camera') | ((panel=='camera_plus_lowvis')&B.kind.eq('station')))]
        D=T[p.km(T.lat,T.lon,LAT,LON)>80];assert D.region.nunique()>=2
        P=Q[['id','hr','v12']].copy()
        for name,cols in m.ARMS.items():P[name]=p.fit(D,Q,cols)
        base=Q.v12.to_numpy();g=Q.pool_gate.to_numpy()
        P['pool_prior25']=p.rel(base,.25*Q.pool_contact)
        P['pool_prior100']=p.rel(base,Q.pool_contact)
        P['shallow_prior100']=p.rel(base,Q.shallow_corrected)
        P['union25']=p.rel(base,.25*(Q.contact+Q.shallow_corrected-base))
        P['two_regime_gate']=p.rel(base,(1-g)*(P.multiscale_cloud-base)+g*Q.pool_contact)
        P['fitpanel']=panel;out.append(P)
        audit.append(dict(fitpanel=panel,train_regions=D.region.nunique(),regions=';'.join(sorted(D.region.unique())),train_groups=len(D)))
    P=pd.concat(out,ignore_index=True);P.to_csv(O/'frozen_predictions.csv',index=False)
    sha=hashlib.sha256((O/'frozen_predictions.csv').read_bytes()).hexdigest()
    pd.DataFrame(audit).to_csv(O/'fold_audit.csv',index=False)
    R=pd.read_csv(O/'dry_baseline.csv');T=P.merge(R,on=['id','hr'],validate='m:1')
    # Yang & Ueno (2022), section III: WMO code 30, visibility <1 km,
    # no precipitation, 2010 Nov–2020 Oct. Annual occurrence ratio 2.26%.
    # Published annual endpoint ONLY. Retain all other 5 clocks and all cold
    # months; apply warm-clock correction to the existing dry/all share.
    y=.0226;rows=[]
    for panel,D in T.groupby('fitpanel'):
        r=np.divide(D.warm_dry.to_numpy(),D.warm_total.to_numpy(),out=np.zeros(len(D)),where=D.warm_total.to_numpy()>0)
        for a in ['v12']+list(m.ARMS)+['pool_prior25','pool_prior100','shallow_prior100','union25','two_regime_gate']:
            pred=float(D.annual_dry.iloc[0]+(184/365.25)/8*np.sum(r*(D[a]-D.warm_total)))
            assert 0<=pred<=1
            rows.append(dict(fitpanel=panel,arm=a,annual_dry_pred=pred,annual_observed_dry=y,ae=abs(pred-y),bias=pred-y))
    U=pd.DataFrame(rows);U.to_csv(O/'annual_dry_scores.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(release_modified=False,RF63_fixed=True,frozen_sha256=sha,weather_rows=len(X),source='https://doi.org/10.5026/jgeography.131.393',period='2010-11 to 2020-10',observed_annual_dry=.0226,endpoint='WMO 30, fog without precipitation',note='1991–2020 baseline versus 2010–2020 observation: period mismatch; annual aggregate only, no invented season×hour labels. Published fog ratio 2.26% (paper section III). Holdout entirely excluded, 80 km buffer; apply only warm 9/12/15 correction while retaining all other hours. Dry share fixed from v1.2. No RF63 location-specific prediction available.'),indent=2))
    print(U.to_string(index=False))
def station_audit():
    """Download JMA metadata and NOAA station-year files; no fabricated coordinate repair."""
    u='https://www.data.jma.go.jp/stats/data/mdrr/chiten/meta/smaster.index.zip'
    try:
        r=requests.get(u,timeout=60);r.raise_for_status();z=zipfile.ZipFile(io.BytesIO(r.content))
        f=[x for x in z.namelist() if x.endswith('smaster.index')][0];raw=z.read(f)
    except Exception as e:
        (O/'jma_metadata_error.txt').write_text(str(e));raw=b''
    rows=[]
    for line in raw.splitlines():
        code=line[:3].decode('ascii',errors='ignore')
        if code not in ('894','806','627'):continue
        def coord(x,n):return int(x[:n])+int(x[n:])/6000
        try:
            rows.append(dict(code=code,name=line[80:92].decode('cp932',errors='replace').strip(),lat=coord(line[36:42],2),lon=coord(line[42:49],3),
                  start=line[64:72].decode(),end=line[72:80].decode(),height_raw=line[118:123].decode(),weather_obs=line[140:141].decode()))
        except Exception:continue
    pd.DataFrame(rows).to_csv(O/'jma_station_history.csv',index=False)
    # NOAA reported coordinates from the inventory, not guessed corrected positions.
    # First assess usable visibility in the normal interval and a historic period.
    C=pd.read_csv('rf72base/candidate_inventory.csv')
    C=C[C.site.isin(['NOAA_47894099999','NOAA_47806099999','NOAA_47627099999'])].rename(columns={'elev':'z_native'})
    out=[];logs=[]
    with ThreadPoolExecutor(10) as ex:
        for d,l in ex.map(p.station_year,[(q,y) for q in C.itertuples() for y in range(1981,2021)]):
            out.extend(d);logs.append(l)
    D=pd.DataFrame(out,columns=['site','year','month','hr','endpoint','y','n'])
    D.to_csv(O/'station_year_audit.csv',index=False);pd.DataFrame(logs).to_csv(O/'station_file_audit.csv',index=False)
    print('JMA metadata',len(rows),'NOAA records',len(D),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prep':prep()
    elif sys.argv[1]=='weather':weather(int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='score':score()
    elif sys.argv[1]=='station_audit':station_audit()
