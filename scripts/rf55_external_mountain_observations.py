"""RF55: freeze RF54 method, external point-observation transfer. No raster update.
New target endpoints: historical Akagi/Oyama and NOAA 2025 visibility stations.
Eligibility is based on coverage, geography, support and published method, not target error.
"""
from pathlib import Path
import glob,io,json,sqlite3,sys,time,calendar
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests,rasterio as rio
from pyproj import CRS,Transformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from rf52_targeted_lichen import pull
from rf47_italic_lichen_traits import call,align,field,number,as_text
O=Path('rf55');O.mkdir(exist_ok=True)
G=pd.read_csv('prep/grids.csv')
env=['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction']
bio=['fern_filmy','lichen_moisture','lichen_cyan']
nuisance=env+['record_log','dataset_log','matched_log']
def onefile(pattern):
    p=glob.glob(pattern,recursive=True);assert len(p)==1,(pattern,p);return p[0]
def request(url):
    for i in range(3):
        r=requests.get(url,timeout=55,headers={'User-Agent':'Kiri reproducible research github.com/zuizui0223/kiri'})
        if r.status_code in (401,403,404):return r
        if r.status_code==429 or r.status_code>=500:
            time.sleep(3*(i+1));continue
        return r
    return r
def phot(s):
    s=str(s).strip().lower()
    if s in ('ch','tr'):return 0.
    if s in ('cy.h','cy.c'):return 1.
    if 'cyanobacteria' in s and 'green algae' in s:return np.nan
    if 'cyanobacteria' in s:return 1.
    if 'green algae' in s or s=='trentepohlia':return 0.
    return np.nan
def traits(T):
    T=T[T.accepted_name.notna()].copy()
    T['moisture']=(6-(T.aridity_min+T.aridity_max)/2).where(T.aridity_min.between(1,5)&T.aridity_max.between(1,5)&(T.aridity_min<=T.aridity_max))
    T['cyan']=T.photobiont.map(phot)
    T['epiphyte']=T.substrata.map(lambda s:float('epiphytic' in str(s).lower()) if pd.notna(s) and str(s).strip() else np.nan)
    for t in ['fruticose','foliose']:
        T[t]=T.growth_form.map(lambda s,t=t:float(t in str(s).lower()) if pd.notna(s) and str(s).strip() else np.nan)
    return T.dropna(subset=['moisture','cyan','epiphyte','fruticose','foliose'])
def composition():
    F=pd.read_csv('prep/traits.csv',index_col=0)
    P=pd.read_csv('source/japan_ferns_comm_full.csv').set_index('grids').loc[G.grids,F.index].to_numpy(float)
    f=F.filmy.to_numpy(float);Y=np.log((P@f+.5)/(P.sum(1)-P@f+.5))
    cov=['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','annual','dry_annual','warm_minus_cold','warm_night_minus_day']
    Z=np.zeros(len(G))
    for block in G.block.unique():
        tr=G.block.ne(block).to_numpy();te=~tr
        s=StandardScaler().fit(G.loc[tr,cov]);x=s.transform(G[cov]);m=Ridge(alpha=20).fit(x[tr],Y[tr])
        err=Y[tr]-m.predict(x[tr]);Z[te]=np.clip((Y[te]-m.predict(x[te]))/max(float(err.std()),.1),-3,3)
    return G.assign(fern_filmy=Z)
def noaa_metadata():
    audit=[]
    for u in ['https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv','https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv']:
        try:
            r=request(u);audit.append(dict(url=u,status=r.status_code))
            if r.status_code in (401,403):break
            if r.status_code!=200:continue
            A=pd.read_csv(io.StringIO(r.text),dtype=str)
            A=A[A.CTRY.eq('JA')&A.END.ge('20250101')&A.BEGIN.le('20251231')].copy()
            for a,b in [('LAT','lat'),('LON','lon'),('ELEV(M)','elev')]:A[b]=pd.to_numeric(A[a],errors='coerce')
            A=A[A.elev.between(600,4000)&A.lat.between(24,46)&A.lon.between(122,146)]
            A['sid']=A.USAF.str.zfill(6)+A.WBAN.str.zfill(5)
            A=A.sort_values('END',ascending=False).drop_duplicates(['lat','lon'])
            return A.assign(site='NOAA_'+A.sid,name=A['STATION NAME'],source='NOAA_2025')[['site','name','source','lat','lon','elev','sid']],audit
        except Exception as e:audit.append(dict(url=u,error=str(e)[:200]))
    return pd.DataFrame(columns=['site','name','source','lat','lon','elev','sid']),audit
def noaa_obs(r):
    audit=dict(site=r.site,status=None)
    u='https://noaa-global-hourly-pds.s3.amazonaws.com/2025/'+str(r.sid)+'.csv'
    try:
        w=request(u);audit.update(url=u,status=w.status_code)
        if w.status_code!=200:return [],audit
        a=pd.read_csv(io.StringIO(w.text),dtype=str,low_memory=False)
        if 'VIS' not in a:return [],dict(audit,reason='no VIS')
        v=a.VIS.str.split(',',expand=True)
        if v.shape[1]<2:return [],dict(audit,reason='invalid VIS group')
        dist=pd.to_numeric(v[0],errors='coerce')
        valid=dist.between(0,999998)&v[1].isin(['0','1','4','5'])
        dt=pd.to_datetime(a.DATE,errors='coerce',utc=True).dt.tz_convert('Asia/Tokyo')
        # Keep one quality-controlled report per clock hour, actual report within 30 minutes of hour.
        h=dt.dt.round('h');dif=(dt-h).abs().dt.total_seconds()
        b=pd.DataFrame(dict(t=h,dif=dif,vis=dist[valid],valid=valid)).dropna(subset=['t','vis'])
        b=b.sort_values(['t','dif']).drop_duplicates('t')
        b=b[b.t.dt.year.eq(2025)&b.t.dt.hour.isin(range(0,24,3))].copy()
        b['month']=b.t.dt.month;b['hour']=b.t.dt.hour;b['lowvis']=b.vis<1000
        g=b.groupby(['month','hour']).agg(n=('lowvis','size'),y=('lowvis','mean')).reset_index()
        # Require >=10 separate days at each of all eight hours, use equal-hour monthly mean.
        q=[]
        for m,f in g.groupby('month'):
            if len(f)!=8 or f.n.min()<10:continue
            q.append(dict(site=r.site,source='NOAA_2025',year=2025,month=int(m),quarter=(int(m)-1)//3+1,observed=float(f.y.mean()),n=int(f.n.sum()),endpoint='visibility_below_1km_month'))
        if len(q)<6:q=[]
        audit.update(valid_3h=len(b),eligible_months=len(q))
        return q,audit
    except Exception as e:return [],dict(audit,error=str(e)[:300])
def get_catalog():
    P=pd.read_csv('rf33prep/points.csv')[['site','lat','lon','z_native']].rename(columns={'z_native':'elev'})
    P['name']=P.site;P['source']='published_point';P['sid']=''
    N,meta=noaa_metadata();C=pd.concat([P,N],ignore_index=True)
    s=sqlite3.connect('source/japan_ferns_shape_full.gpkg')
    bounds=s.execute("select min_x,min_y from gpkg_contents where data_type='features'").fetchone()
    wkt=s.execute("select definition from gpkg_spatial_ref_sys where srs_id=100000").fetchone()[0];s.close()
    crs=CRS.from_wkt(wkt);tf=Transformer.from_crs(4326,crs,always_xy=True);inv=Transformer.from_crs(crs,4326,always_xy=True)
    x,y=tf.transform(C.lon.to_numpy(),C.lat.to_numpy())
    C['k']=np.floor((x-bounds[0])/20000).astype(int)*10000+np.floor((y-bounds[1])/20000).astype(int)
    GC=composition();C=C.merge(GC[['k','x','y','fern_filmy']+env],on='k',how='left',validate='m:1')
    B=pd.read_csv('rf48/predictions.csv').merge(GC[['k','fern_filmy']],on='k')
    assert np.allclose(B.filmy,B.fern_filmy,atol=1e-7)
    with rio.open(onefile('v12/**/*_fog_by_month.tif')) as f:
        assert f.count==12 and np.allclose(f.scales,1e-4)
        vals=np.array(list(f.sample(zip(C.lon,C.lat))))
        C['raster_valid']=(vals<65535).all(1)&(vals>=0).all(1)
        for m in range(1,13):C[f'm{m}']=np.where(C.raster_valid,vals[:,m-1]*1e-4,np.nan)
        r,c=rio.transform.rowcol(f.transform,C.lon,C.lat)
        C['pixel_r']=r;C['pixel_c']=c
        L=pd.read_pickle(onefile('land/**/jp.pkl'))
        rr,cc=rio.transform.rowcol(f.transform,L.lo,L.la)
        lookup=pd.DataFrame(dict(pixel_r=rr,pixel_c=cc,dem=L.z)).drop_duplicates(['pixel_r','pixel_c'])
    C=C.merge(lookup,on=['pixel_r','pixel_c'],how='left',validate='m:1')
    with rio.open(onefile('v12/**/*_method.tif')) as f:C['method']=[int(v[0]) for v in f.sample(zip(C.lon,C.lat))]
    C['height_ok']=abs(C.dem-C.elev)<=150
    C['atlas_ok']=C.fern_filmy.notna()
    C['eligible_geometry']=C.raster_valid&C.height_ok&C.atlas_ok&C.method.eq(1)
    # Samples only from observed data; no error screening.
    Obs=[]
    A=pd.read_csv('rf34input/akagi_month_observed.csv')
    for r in A.itertuples():Obs.append(dict(site='Akagi',source='published_point',year=int(r.year),month=int(r.month),quarter=(int(r.month)-1)//3+1,observed=float(r.observed),n=np.nan,endpoint='digitized_month_fog_frequency'))
    Y=pd.read_csv('rf33prep/oyama_labels.csv')
    for q,f in Y.groupby('quarter'):Obs.append(dict(site='Tanzawa_Oyama',source='published_point',year=2019,month=np.nan,quarter=int(q),observed=float(f.observed.mean()),n=np.nan,endpoint='digitized_quarter_8hour_mean'))
    audits=[]
    N=C[C.source.eq('NOAA_2025')&C.raster_valid&C.height_ok]
    with ThreadPoolExecutor(4) as ex:
        for rows,a in ex.map(noaa_obs,N.itertuples(index=False)):Obs.extend(rows);audits.append(a)
    D=pd.DataFrame(Obs);D.to_csv(O/'observations.csv',index=False)
    C['observed_groups']=C.site.map(D.groupby('site').size()).fillna(0).astype(int)
    C.to_csv(O/'catalog.csv',index=False)
    (O/'noaa_audit.json').write_text(json.dumps(dict(metadata=meta,observations=audits),indent=2))
    return C,D,inv,tf
def acquire():
    C,D,inv,tf=get_catalog()
    T=pd.read_csv('rf52/italic_augmented_traits.csv')
    Orows=[];eff=[];aud=[]
    eligible=C[C.eligible_geometry&C.observed_groups.gt(0)]
    # Use exactly the same 40km grid-centre support as RF54.
    for k,g in eligible.groupby('k'):
        r=g.iloc[0];bb=inv.transform_bounds(r.x-40000,r.y-40000,r.x+40000,r.y+40000,densify_pts=41)
        bb=(bb[0]-.02,bb[1]-.02,bb[2]+.02,bb[3]+.02)
        try:
            rows,meta=pull(bb);aud.append(dict(k=int(k),queries=meta))
        except Exception as e:aud.append(dict(k=int(k),error=str(e)[:300]));continue
        fields=['key','species','acceptedScientificName','scientificName','taxonRank','decimalLongitude','decimalLatitude','coordinateUncertaintyInMeters','year','datasetKey','occurrenceStatus']
        A=pd.DataFrame(rows,columns=fields).drop_duplicates('key')
        for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:A[c]=pd.to_numeric(A[c],errors='coerce')
        A=A[A.occurrenceStatus.isin(['PRESENT','DETECTED'])&A.datasetKey.notna()&A.coordinateUncertaintyInMeters.between(0,20000)&A.year.between(1950,2026)&A.decimalLatitude.between(24,46)&A.decimalLongitude.between(122,146)].copy()
        alias=A.acceptedScientificName.fillna(A.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
        A['species']=A.species.fillna(alias.where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))).str.strip().str.replace(' ','_',regex=False)
        A=A[A.species.notna()];xx,yy=tf.transform(A.decimalLongitude.to_numpy(),A.decimalLatitude.to_numpy())
        A=A[np.hypot(xx-r.x,yy-r.y)+A.coordinateUncertaintyInMeters.to_numpy()<=40000]
        Orows.append(A.groupby('species').size().rename('records').reset_index().assign(k=k))
        eff.append(dict(k=int(k),records=len(A),datasets=int(A.datasetKey.nunique())))
    U=pd.concat(Orows,ignore_index=True) if Orows else pd.DataFrame(columns=['species','records','k'])
    E=pd.DataFrame(eff,columns=['k','records','datasets']);U.to_csv(O/'lichen_counts.csv',index=False);E.to_csv(O/'lichen_effort.csv',index=False);(O/'gbif_audit.json').write_text(json.dumps(aud,indent=2))
    # New exact matches selected without target fog observations; existing RF52 table kept.
    pool=U.groupby('species').agg(cells=('k','nunique'),records=('records','sum')).reset_index()
    names=pool[~pool.species.isin(T.species)].sort_values(['cells','records','species'],ascending=[False,False,True]).head(120).species.tolist()
    raw={};matches={}
    def match(n):
        d,http=call('match',n.replace('_',' '));a,why=align(n,d) if d is not None else (None,'request_failed');return n,d,http,a,why
    with ThreadPoolExecutor(4) as ex:
        for n,d,http,a,why in ex.map(match,names):raw[n]=d;matches[n]=(a,why,http)
    accepted=sorted({a for a,_,_ in matches.values() if a is not None});eco={}
    with ThreadPoolExecutor(4) as ex:
        for n,(d,http) in zip(accepted,ex.map(lambda n:call('ecology-traits',n),accepted)):eco[n]=(d,http)
    new=[]
    for n,(a,why,mhttp) in matches.items():
        d,http=eco.get(a,(None,'not_requested'));z=dict(species=n,accepted_name=a,match_decision=why,match_http=mhttp,ecology_http=http)
        for f in ['substrata','photobiont','growth_form','phytoclimatic_range','special_requirements_for_water','reproductive_strategy']:z[f]=as_text(field(d,f)) if d is not None else ''
        for base in ['aridity','solar_irradiation','ph_of_the_substrata','eutrophication']:
            for side in ['min','max']:z[base+'_'+side]=number(d,base,side) if d is not None else None
        new.append(z)
    T=pd.concat([T,pd.DataFrame(new)],ignore_index=True)
    T.to_csv(O/'trait_table.csv',index=False)
    (O/'new_match_responses.json').write_text(json.dumps(raw,ensure_ascii=False));(O/'new_ecology_responses.json').write_text(json.dumps(eco,ensure_ascii=False))
    J=dict(product_modified=False,targets=len(C),noaa_metadata_sites=int(C.source.eq('NOAA_2025').sum()),geometry_supported=int(C.eligible_geometry.sum()),observed_sites=int(C.observed_groups.gt(0).sum()),noaa_observed_sites=int((C.source.eq('NOAA_2025')&C.observed_groups.gt(0)).sum()),lichen_cells=len(E),new_trait_queries=len(names),new_exact=int(pd.DataFrame(new).accepted_name.notna().sum()) if new else 0,limits='targets use existing exact atlas support, 40 km known-precision lichen records, published method=1, 150m height agreement; NOAA 2025 visibility endpoint includes non-fog low visibility; historical Akagi/Oyama digitized records, not new observations; month/quarter normals are period-mismatched.')
    (O/'acquisition.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
if __name__=='__main__':acquire()
