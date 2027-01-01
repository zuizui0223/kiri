"""RF65: source-defined archival direct fog sensor holdout. No release writes, no target-label tuning.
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
O=Path('rf65');O.mkdir(exist_ok=True)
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
# Archival fog-sensor observations; geometry fixed from source descriptions, not error.
# Akagi: two anchors due to disagreement in recorded site height/location; sensitivity only.
# Rokko: exact coordinates reported in 2007 study, separate 2005 three-month endpoint.
old=pd.read_csv('rf55/catalog.csv')
C=pd.DataFrame([
 dict(site='Rokko_2005',name='Rokko nature protection center',lat=34+45/60+24/3600,lon=135+13/60+45/3600,elev=800,source='Rokko_2007',exact=True),
 dict(site='Akagi_1994_visitor',name='Akagi visitor center vicinity',lat=36.54369,lon=139.188014,elev=1400,source='Akagi_1998',exact=False),
 dict(site='Akagi_1994_prior',name='Akagi previous observation anchor',lat=36.5378,lon=139.1814,elev=1500,source='Akagi_1998',exact=False)])
s=sqlite3.connect('source/japan_ferns_shape_full.gpkg')
bounds=s.execute("select min_x,min_y from gpkg_contents where data_type='features'").fetchone()
wkt=s.execute("select definition from gpkg_spatial_ref_sys where srs_id=100000").fetchone()[0];s.close()
crs=CRS.from_wkt(wkt);tf=Transformer.from_crs(4326,crs,always_xy=True);inv=Transformer.from_crs(crs,4326,always_xy=True)
x,y=tf.transform(C.lon.to_numpy(),C.lat.to_numpy());ox,oy=tf.transform(old.lon.to_numpy(),old.lat.to_numpy())
C['prior_point_km']=np.min(np.hypot(x[:,None]-ox,y[:,None]-oy),axis=1)/1000
C['k']=np.floor((x-bounds[0])/20000).astype(int)*10000+np.floor((y-bounds[1])/20000).astype(int)
C['camera_grid_km']=[min(f63['dist'](B.k.to_numpy(),k)) for k in C.k]
C['novel_region']=C.exact&C.prior_point_km.ge(40)&C.camera_grid_km.gt(80)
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
print(C[['site','name','elev','novel_region','eligible_geometry']].to_string(index=False),flush=True)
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
# Published observation values read only below the model freeze.
# Source audit includes Haruna but no exact georeference: cannot score a 500m pixel.
Registry=pd.DataFrame([
 dict(site='Rokko_2005',period='2005-01',observed=.051,endpoint='fog_sensor_lwc',source='https://www.jstage.jst.go.jp/article/jsmeenv/2007.17/0/2007.17_386/_pdf',location='section 3.2, coordinates reported; value section 4.2'),
 dict(site='Rokko_2005',period='2005-02',observed=.115,endpoint='fog_sensor_lwc',source='https://www.jstage.jst.go.jp/article/jsmeenv/2007.17/0/2007.17_386/_pdf',location='section 4.2'),
 dict(site='Rokko_2005',period='2005-03',observed=.156,endpoint='fog_sensor_lwc',source='https://www.jstage.jst.go.jp/article/jsmeenv/2007.17/0/2007.17_386/_pdf',location='section 4.2'),
 dict(site='Akagi_1994',period='1994-1998 May-Nov',observed=.157,endpoint='fog_sensor_duration',source='https://ynu.repo.nii.ac.jp/record/4874/files/12251538-01.pdf',location='Table 6-1; approximate two anchors only; 2777h31min / 17717h05min'),
 dict(site='Haruna_1994',period='1994-1998 May-Nov',observed=.101,endpoint='fog_sensor_duration',source='https://ynu.repo.nii.ac.jp/record/4874/files/12251538-01.pdf',location='Table 6-1; school site not georeferenced; 1451h27min / 14428h39min; unscored')])
Registry.to_csv(O/'published_observation_registry.csv',index=False)
R=[]
for s in C.itertuples():
    if not (s.raster_valid and s.height_ok):continue
    q=P[P.site.eq(s.site)].sort_values('month')
    if s.site=='Rokko_2005':
        for m,ob in [(1,.051),(2,.115),(3,.156)]:
            z=q[q.month.eq(m)].iloc[0]
            for a in ['v12','rf57','rf63','bias_only']:
                R.append(dict(site=s.site,novel_region=s.novel_region,supported=s.supported,panel='single_year_month',month=m,arm=a,predicted=z[a],observed=ob))
    else:
        # May-Nov and May-Oct are separate sensitivity windows (unknown actual monthly uptime).
        for label,months in [('May_Nov',range(5,12)),('May_Oct',range(5,11))]:
            z=q[q.month.isin(months)]
            for a in ['v12','rf57','rf63','bias_only']:
                w=[31,30,31,31,30,31,30][:len(z)]
                R.append(dict(site=s.site,novel_region=False,supported=s.supported,panel=label,month=0,arm=a,predicted=float(np.average(z[a],weights=w)),observed=.157))
F=pd.DataFrame(R,columns=['site','novel_region','supported','panel','month','arm','predicted','observed'])
F['ae']=abs(F.predicted-F.observed);F['bias']=F.predicted-F.observed
F.to_csv(O/'observed_vs_frozen.csv',index=False)
M=F.groupby(['site','novel_region','supported','panel','arm']).agg(mae=('ae','mean'),bias=('bias','mean'),groups=('ae','size')).reset_index()
M.to_csv(O/'site_scores.csv',index=False)
J=dict(product_modified=False,registry_rows=len(Registry),sites_scored=F.site.nunique(),scores=M.to_dict('records'),limitations='Rokko exact coordinates, only Jan-Mar 2005; not a 30-year normal. Akagi historical period but same mountain, two approximate anchors with different source heights, unknown actual month exposure; May-Nov and May-Oct sensitivity, not primary. Haruna location unresolved, no pixel score. Fixed prior model and exact support, no recalibration.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
