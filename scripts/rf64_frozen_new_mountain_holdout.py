"""RF64: source-defined new station holdout. No release writes, no target-label tuning.
Geo/height/atlas/occurrence guards and RF57/RF63 recipes unchanged. Predictions
are saved before downloading new ISD observations. A separate literature registry
records direct fog data that cannot yet be assigned to an exact raster pixel.
"""
from pathlib import Path
import io,json,hashlib,sqlite3
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,rasterio as rio
from pyproj import CRS,Transformer
from rf55_external_mountain_observations import request,composition,traits,onefile
from rf52_targeted_lichen import pull
O=Path('rf64');O.mkdir(exist_ok=True)
def frozen(path,stop):
    p=Path('scripts')/path
    src=p.read_text()
    ns={'__name__':'frozen_'+p.stem}
    exec(compile(src.split(stop,1)[0],str(p),'exec'),ns)
    return ns,hashlib.sha256(p.read_bytes()).hexdigest()
f57,h57=frozen('rf56_external_biology_transfer.py','B=pd.read_csv(')
f63,h63=frozen('rf63_bias_biology_transfer.py','G=pd.read_csv(')
f60,h60=frozen('rf60_fog_weather_audit.py','tasks=[')
env=f63['ENV'];bio=f63['BIO'];nu=f63['NU']
G=composition()
B=pd.read_csv('rf48/predictions.csv').merge(G[['k']+env+['fern_filmy']],on='k',validate='m:1')
assert np.allclose(B.filmy,B.fern_filmy,atol=1e-7)
W=pd.read_csv('rf50/coverage.csv')
W=W[W.panel.eq('known_40km_min3')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).dropna(subset=['lichen_moisture','lichen_cyan']).copy()
for a,b in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[a]=np.log1p(W[b])
B=B.merge(W[['region','k','matched_species','lichen_moisture','lichen_cyan','record_log','dataset_log','matched_log']],on=['region','k'],validate='m:1')
assert len(B)==213 and B.n.sum()==30635 and B.region.nunique()==5
# Dates, geographic sector and height define candidates, never their errors.
U='https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv'
resp=request(U);resp.raise_for_status()
A=pd.read_csv(io.StringIO(resp.text),dtype=str)
A=A[A.CTRY.eq('JA')].copy()
for a,b in [('LAT','lat'),('LON','lon'),('ELEV(M)','elev')]:A[b]=pd.to_numeric(A[a],errors='coerce')
A=A[A.lat.between(24,46)&A.lon.between(122,146)&A.elev.between(300,4000)].copy()
A['sid']=A.USAF.str.zfill(6)+A.WBAN.str.zfill(5);A['site']='NOAA_'+A.sid;A['name']=A['STATION NAME']
A['begin_year']=pd.to_numeric(A.BEGIN.str[:4],errors='coerce');A['end_year']=pd.to_numeric(A.END.str[:4],errors='coerce')
A['normal_years']=(A.end_year.clip(upper=2020)-A.begin_year.clip(lower=1991)+1).clip(lower=0)
# Include active 2021-2025 as separate contemporary panel; never interpret as 30-year normals.
A['recent_years']=(A.end_year.clip(upper=2025)-A.begin_year.clip(lower=2021)+1).clip(lower=0)
A['kyushu_target_sector']=A.lat.between(31.9,33.3)&A.lon.between(130.7,131.8)
A['akagi_sector']=A.lat.between(36.35,36.75)&A.lon.between(139.0,139.5)
A=A[(A.elev.ge(400)|A.kyushu_target_sector|A.akagi_sector)&((A.normal_years>=10)|(A.recent_years>=3))].copy()
old=pd.read_csv('rf55/catalog.csv')
A['prior_station_id']=A.site.isin(old.site)
# Distance to previously used point validation sites, not just ID.
s=sqlite3.connect('source/japan_ferns_shape_full.gpkg')
bounds=s.execute("select min_x,min_y from gpkg_contents where data_type='features'").fetchone()
wkt=s.execute("select definition from gpkg_spatial_ref_sys where srs_id=100000").fetchone()[0];s.close()
crs=CRS.from_wkt(wkt);tf=Transformer.from_crs(4326,crs,always_xy=True);inv=Transformer.from_crs(crs,4326,always_xy=True)
x,y=tf.transform(A.lon.to_numpy(),A.lat.to_numpy());ox,oy=tf.transform(old.lon.to_numpy(),old.lat.to_numpy())
A['prior_point_km']=np.min(np.hypot(x[:,None]-ox,y[:,None]-oy),axis=1)/1000
A['k']=np.floor((x-bounds[0])/20000).astype(int)*10000+np.floor((y-bounds[1])/20000).astype(int)
A['camera_grid_km']=[min(f63['dist'](B.k.to_numpy(),k)) for k in A.k]
A['novel_region']=~A.prior_station_id&A.prior_point_km.ge(40)&A.camera_grid_km.gt(80)
# Exclude duplicated / previously evaluated point sites from new observation panel.
A=A.sort_values(['normal_years','recent_years','sid'],ascending=[False,False,True])
A['new_site']=~A.prior_station_id&A.prior_point_km.ge(5)
A['selected']=A.new_site&~A.duplicated(['lat','lon'])
A.to_csv(O/'station_screen.csv',index=False)
C=A[A.selected].copy()
C=C.merge(G[['k','x','y','fern_filmy']+env],on='k',how='left',validate='m:1')
with rio.open(onefile('v12/**/*_fog_by_month.tif')) as f:
    assert f.count==12 and np.allclose(f.scales,1e-4)
    vals=np.array(list(f.sample(zip(C.lon,C.lat)))).reshape(-1,12)
    C['raster_valid']=(vals<65535).all(1)&(vals>=0).all(1)
    for m in range(1,13):C[f'm{m}']=np.where(C.raster_valid,vals[:,m-1]*1e-4,np.nan)
    C['pixel_r'],C['pixel_c']=rio.transform.rowcol(f.transform,C.lon,C.lat)
    L=pd.read_pickle(onefile('land/**/jp.pkl'));rr,cc=rio.transform.rowcol(f.transform,L.lo,L.la)
    lookup=pd.DataFrame(dict(pixel_r=rr,pixel_c=cc,dem=L.z)).drop_duplicates(['pixel_r','pixel_c'])
C=C.merge(lookup,on=['pixel_r','pixel_c'],how='left',validate='m:1')
with rio.open(onefile('v12/**/*_method.tif')) as f:C['method']=[int(v[0]) for v in f.sample(zip(C.lon,C.lat))]
C['height_ok']=abs(C.dem-C.elev)<=150;C['atlas_ok']=C.fern_filmy.notna()
C['eligible_geometry']=C.raster_valid&C.height_ok&C.atlas_ok&C.method.eq(1)
C.to_csv(O/'geometry.csv',index=False)
print(C[['site','name','elev','normal_years','recent_years','novel_region','eligible_geometry','kyushu_target_sector','akagi_sector']].to_string(index=False),flush=True)
# Frozen exact matches: use RF55's table, do not extend traits after seeing target errors.
T=traits(pd.read_csv('rf55/trait_table.csv'));assert not T.species.duplicated().any()
rows=[];eff=[];aud=[]
for k,g in C[C.eligible_geometry].groupby('k'):
    r=g.iloc[0];bb=inv.transform_bounds(r.x-40000,r.y-40000,r.x+40000,r.y+40000,densify_pts=41)
    try:
        rec,meta=pull((bb[0]-.02,bb[1]-.02,bb[2]+.02,bb[3]+.02));aud.append(dict(k=int(k),queries=meta))
        F=['key','species','acceptedScientificName','scientificName','taxonRank','decimalLongitude','decimalLatitude','coordinateUncertaintyInMeters','year','datasetKey','occurrenceStatus']
        D=pd.DataFrame(rec,columns=F).drop_duplicates('key')
        for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:D[c]=pd.to_numeric(D[c],errors='coerce')
        D=D[D.occurrenceStatus.isin(['PRESENT','DETECTED'])&D.datasetKey.notna()&D.coordinateUncertaintyInMeters.between(0,20000)&D.year.between(1950,2026)&D.decimalLatitude.between(24,46)&D.decimalLongitude.between(122,146)].copy()
        alias=D.acceptedScientificName.fillna(D.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
        D['species']=D.species.fillna(alias.where(D.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))).str.strip().str.replace(' ','_',regex=False)
        D=D[D.species.notna()];xx,yy=tf.transform(D.decimalLongitude.to_numpy(),D.decimalLatitude.to_numpy())
        D=D[np.hypot(xx-r.x,yy-r.y)+D.coordinateUncertaintyInMeters.to_numpy()<=40000]
        Z=D.groupby('species').size().rename('records').reset_index().assign(k=k);rows.append(Z)
        eff.append(dict(k=int(k),records=len(D),datasets=int(D.datasetKey.nunique())))
    except Exception as e:aud.append(dict(k=int(k),error=str(e)[:300]))
    print('lichen grid',k,flush=True)
U=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['species','records','k'])
E=pd.DataFrame(eff,columns=['k','records','datasets']);U.to_csv(O/'lichen_counts.csv',index=False);E.to_csv(O/'lichen_effort.csv',index=False)
(O/'gbif_audit.json').write_text(json.dumps(aud,indent=2))
K=U.merge(T[['species','accepted_name','moisture','cyan']],on='species',validate='m:1').drop_duplicates(['k','accepted_name'])
K=K.groupby('k').agg(matched_species=('accepted_name','size'),lichen_moisture=('moisture','mean'),lichen_cyan=('cyan','mean')).reset_index()
C=C.merge(K,on='k',how='left',validate='m:1').merge(E,on='k',how='left',validate='m:1')
for a,b in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:C[a]=np.log1p(C[b].astype(float))
C['supported']=False;C['rf57_delta']=0.;C['rf63_delta']=0.;C['bias_delta']=0.;C['reason']=''
fold=[]
for i,r in C.iterrows():
    if not r.eligible_geometry:why='geometry/atlas/method'
    elif pd.isna(r.matched_species) or r.matched_species<3:why='lichen traits <3'
    elif not np.isfinite(r[bio+nu].to_numpy(float)).all():why='missing features'
    else:
        target=r.to_dict();target.update(region=r.site,y=np.nan,v12=np.nan)
        V=pd.concat([B,pd.DataFrame([target])],ignore_index=True)
        tr,te=f57['split'](V,np.ones(len(V),bool),r.site,40)
        D=B[f63['buffer'](B,V[te])];assert np.array_equal(V[tr].k.to_numpy(),D.k.to_numpy())
        if D.region.nunique()<3:why='training regions <3'
        else:
            d,_=f57['corrections'](V,tr,te);s,_=f57['inner_strength'](V,tr,40)
            C.loc[i,'rf57_delta']=float(d['direction'][0]*s['direction'])
            opt,n=f63['tune'](D);v=f63['raw'](D,V[te])
            for arm,col in [('joint_bias','rf63_delta'),('bias_only','bias_delta')]:
                al,st,loss=opt[arm];C.loc[i,col]=float(v[arm,al][0]*st)
                fold.append(dict(site=r.site,arm=arm,alpha=al,strength=st,inner_mae=loss,inner_regions=n,training_regions=D.region.nunique(),groups=len(D)))
            C.loc[i,'supported']=True;why='fixed eligible'
    C.loc[i,'reason']=why
C.to_csv(O/'frozen_sites.csv',index=False);pd.DataFrame(fold).to_csv(O/'fold_audit.csv',index=False)
P=[]
for r in C.itertuples():
    for m in range(1,13):
        p=getattr(r,'m'+str(m))
        P.append(dict(site=r.site,month=m,v12=p,rf57=float(f63['rel'](p,r.rf57_delta)),rf63=float(f63['rel'](p,r.rf63_delta)),bias_only=float(f63['rel'](p,r.bias_delta))))
P=pd.DataFrame(P,columns=['site','month','v12','rf57','rf63','bias_only'])
assert (C.loc[C.method.ne(1),['rf57_delta','rf63_delta','bias_delta']]==0).all().all()
P.to_csv(O/'frozen_months.csv',index=False)
(O/'freeze.json').write_text(json.dumps(dict(rf56_sha256=h57,rf63_sha256=h63,rf60_sha256=h60,training_groups=len(B),training_labels=int(B.n.sum()),targets=len(C),supported=int(C.supported.sum()),product_modified=False,freeze_sha256=hashlib.sha256((O/'frozen_months.csv').read_bytes()).hexdigest()),indent=2))
# Observations accessed only AFTER writing frozen predictions; coordinate and weather quality guards identical to RF60.
tasks=[]
for r in C[C.raster_valid&C.height_ok].itertuples(index=False):
    for year in range(max(1991,int(r.begin_year)),min(2025,int(r.end_year))+1):
        if year<=2020 or r.recent_years>=3:tasks.append((r,year))
rows=[];audit=[]
with ThreadPoolExecutor(8) as ex:
    for j,(data,z) in enumerate(ex.map(f60['one'],tasks)):
        rows.extend(data);audit.append(z)
        if j%40==0:print('weather',j,'/',len(tasks),flush=True)
R=pd.DataFrame(rows,columns=['site','year','month','endpoint','observed','n','min_hour_coverage'])
R.to_csv(O/'year_month_observations.csv',index=False);pd.DataFrame(audit).to_csv(O/'weather_audit.csv',index=False)
# Primary 15+ years, >=6 months, period-aligned. Recent and short histories separate.
N=R[R.year.between(1991,2020)].groupby(['site','month','endpoint']).agg(observed=('observed','mean'),years=('year','nunique'),n=('n','sum')).reset_index()
recent=R[R.year.between(2021,2025)].groupby(['site','month','endpoint']).agg(observed=('observed','mean'),years=('year','nunique'),n=('n','sum')).reset_index()
V=pd.concat([N[N.years.ge(15)].assign(panel='normal_15yr'),N[N.years.ge(5)].assign(panel='historic_5yr_sensitivity'),recent[recent.years.ge(2)].assign(panel='recent_2yr_sensitivity')],ignore_index=True)
V=V[V.groupby(['panel','site','endpoint']).month.transform('size').ge(6)]
V=V.merge(P,on=['site','month'],validate='m:1').merge(C[['site','name','novel_region','supported','kyushu_target_sector','akagi_sector']],on='site',validate='m:1')
V.to_csv(O/'observed_vs_frozen.csv',index=False)
S=[]
for a in ['v12','rf57','rf63','bias_only']:
    q=V.assign(arm=a,ae=abs(V[a]-V.observed),se=(V[a]-V.observed)**2,bias=V[a]-V.observed)
    S.append(q.groupby(['panel','endpoint','site','name','novel_region','supported','arm']).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),months=('month','size'),hours=('n','sum'),min_years=('years','min')).reset_index())
S=pd.concat(S,ignore_index=True);S.to_csv(O/'site_scores.csv',index=False)
M=[]
for scope,q in [('all_new',S),('strict_new_region',S[S.novel_region]),('strict_new_region_supported',S[S.novel_region&S.supported])]:
    Z=q.groupby(['panel','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','nunique'),months=('months','sum'),hours=('hours','sum')).reset_index();Z['scope']=scope;M.append(Z)
M=pd.concat(M,ignore_index=True);M.to_csv(O/'macro_scores.csv',index=False)
J=dict(product_modified=False,station_screen=len(A),new_sites=len(C),strict_new_regions=int(C.novel_region.sum()),strict_new_regions_supported=int((C.novel_region&C.supported).sum()),kyushu_sector_candidates=int(C.kyushu_target_sector.sum()),akagi_sector_candidates=int(C.akagi_sector.sum()),download_tasks=len(tasks),http200=sum(z.get('status')==200 for z in audit),scored_sites=V.site.nunique(),strict_scored_sites=V[V.novel_region].site.nunique(),scores=M.to_dict('records'),limits='Explicit fog-low visibility distinguished from near-saturated low visibility and visibility only. Strict novelty relative to RF55 point and RF63 camera sets; not a proof of unused in all Kiri history. 1991–2020 monthly 15-year eligibility is primary; other periods sensitivity, not normals. No undocumented station locations or proxy-to-fog substitutions. Exact RF55 trait table reused, unsupported locations unchanged. No raster promotion.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
