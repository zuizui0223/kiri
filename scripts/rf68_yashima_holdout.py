"""RF68: new Yashima/Kirigamine 9 JST station holdout.
Original RF38 training atlas and 213 camera groups fixed. Extend only target
features for complete exact atlas cells that meet pixel/abundance gates but
previously failed 30% mountain fraction. No target-observation fitting.
Compare full extension, reliability shrinkage, and expanded RF57. Exploratory
reused archival observations; Kyushu summit geometry is not a fog label.
"""
from pathlib import Path
import io,json,hashlib,sqlite3
from concurrent.futures import ThreadPoolExecutor
import re,unicodedata,datetime,calendar,fitz,requests
import numpy as np,pandas as pd,rasterio as rio
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import rf37_fern_traits as atlas
from pyproj import CRS,Transformer
from rf55_external_mountain_observations import request,composition,traits,onefile
from rf52_targeted_lichen import pull
O=Path('rf68');O.mkdir(exist_ok=True)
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
# Reconstruct exact original raw atlas; only feature application to new rows changes.
raw,comm,tc=atlas.prepare()
required=list(dict.fromkeys(atlas.BASE+atlas.A+atlas.S+atlas.H+atlas.D))
eligible=raw[(raw.mountain_pixels>=30)&(raw.abundance>=50)].dropna(subset=required).copy()
assert set(G.k)==set(eligible.loc[eligible.mountain_fraction.ge(.30),'k'])
F=pd.read_csv('prep/traits.csv',index_col=0)
P=comm.loc[G.grids,F.index].to_numpy(float)
f=F.filmy.to_numpy(float);Y=np.log((P@f+.5)/(P.sum(1)-P@f+.5))
cov=['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','annual','dry_annual','warm_minus_cold','warm_night_minus_day']
# Exactly RF55's block-exclusion residual fit; original G is the only training set.
E=eligible.copy();E['fern_filmy']=np.nan;E['fern_raw']=np.nan
for block in E.block.unique():
    tr=G.block.ne(block).to_numpy();te=E.block.eq(block).to_numpy()
    X=StandardScaler().fit(G.loc[tr,cov]);x=X.transform(G.loc[tr,cov]);m=Ridge(alpha=20).fit(x,Y[tr])
    res=Y[tr]-m.predict(x)
    Q=comm.loc[E.loc[te,'grids'],F.index].to_numpy(float)
    yy=np.log((Q@f+.5)/(Q.sum(1)-Q@f+.5))
    E.loc[te,'fern_raw']=yy
    E.loc[te,'fern_filmy']=np.clip((yy-m.predict(X.transform(E.loc[te,cov])))/max(float(res.std()),.1),-3,3)
Z=G[['k','fern_filmy']].merge(E[['k','fern_filmy']],on='k',validate='1:1')
assert len(Z)==len(G) and np.allclose(Z.fern_filmy_x,Z.fern_filmy_y,atol=1e-7)
# Audit how many actual exact cells, NOT how many independent observations.
E['in_original']=E.k.isin(G.k);atlas_n=len(E);atlas_ext=int((~E.in_original).sum());E.to_csv(O/'atlas_eligible_features.csv',index=False)
old=pd.read_csv('rf55/catalog.csv')
C=pd.DataFrame([dict(site='Yashima_9JST',kind='independent_9JST',lat=36+7/60+8.43/3600,lon=138+9/60+33.76/3600,elev=1656,exact=True,name='Yashima meteorological station')])
s=sqlite3.connect('source/japan_ferns_shape_full.gpkg')
bounds=s.execute("select min_x,min_y from gpkg_contents where data_type='features'").fetchone()
wkt=s.execute("select definition from gpkg_spatial_ref_sys where srs_id=100000").fetchone()[0];s.close()
crs=CRS.from_wkt(wkt);tf=Transformer.from_crs(4326,crs,always_xy=True);inv=Transformer.from_crs(crs,4326,always_xy=True)
x,y=tf.transform(C.lon.to_numpy(),C.lat.to_numpy());ox,oy=tf.transform(old.lon.to_numpy(),old.lat.to_numpy())
C['prior_point_km']=np.min(np.hypot(x[:,None]-ox,y[:,None]-oy),axis=1)/1000
C['k']=np.floor((x-bounds[0])/20000).astype(int)*10000+np.floor((y-bounds[1])/20000).astype(int)
C['camera_grid_km']=[min(f63['dist'](B.k.to_numpy(),k)) for k in C.k]
C['novel_region']=C.exact&C.prior_point_km.ge(40)&C.camera_grid_km.gt(80)
C=C.merge(E[['k','x','y','fern_filmy','fern_raw','abundance','mountain_pixels','in_original']+env],on='k',how='left',validate='m:1')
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
for k,g in C[C.atlas_ok].groupby('k'):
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
# Fixed dictionary is primary (identical RF55 features); source-only acquisition of
# additional exact matches is a separate audit/variant, not a change to camera features.
from rf47_italic_lichen_traits import call,align,field,number,as_text
T0=pd.read_csv('rf55/trait_table.csv');assert not T0.species.duplicated().any()
pool=U.groupby('species').agg(grids=('k','nunique'),records=('records','sum')).reset_index()
names=pool[~pool.species.isin(T0.species)].sort_values(['grids','records','species'],ascending=[False,False,True]).head(120).species.tolist()
raw_match={};match={}
def match_one(n):
    d,http=call('match',n.replace('_',' '));a,why=align(n,d) if d is not None else (None,'request_failed')
    return n,d,http,a,why
with ThreadPoolExecutor(4) as ex:
    for n,d,http,a,why in ex.map(match_one,names):raw_match[n]=d;match[n]=(a,why,http)
accepted=sorted({a for a,_,_ in match.values() if a is not None});eco={}
with ThreadPoolExecutor(4) as ex:
    for n,(d,http) in zip(accepted,ex.map(lambda n:call('ecology-traits',n),accepted)):eco[n]=(d,http)
new=[]
for n,(a,why,mhttp) in match.items():
    d,http=eco.get(a,(None,'not_requested'));z=dict(species=n,accepted_name=a,match_decision=why,match_http=mhttp,ecology_http=http)
    for fieldname in ['substrata','photobiont','growth_form','phytoclimatic_range','special_requirements_for_water','reproductive_strategy']:z[fieldname]=as_text(field(d,fieldname)) if d is not None else ''
    for base in ['aridity','solar_irradiation','ph_of_the_substrata','eutrophication']:
        for side in ['min','max']:z[base+'_'+side]=number(d,base,side) if d is not None else None
    new.append(z)
Taug=traits(pd.concat([T0,pd.DataFrame(new)],ignore_index=True))
pd.DataFrame(new).to_csv(O/'new_traits.csv',index=False)
(O/'new_match_responses.json').write_text(json.dumps(raw_match,ensure_ascii=False));(O/'new_ecology_responses.json').write_text(json.dumps(eco,ensure_ascii=False))
def agg(T):
    K=U.merge(T[['species','accepted_name','moisture','cyan']],on='species',validate='m:1').drop_duplicates(['k','accepted_name'])
    return K.groupby('k').agg(matched_species=('accepted_name','size'),lichen_moisture=('moisture','mean'),lichen_cyan=('cyan','mean')).reset_index()
C=C.merge(agg(T).rename(columns={a:a+'_fixed' for a in ['matched_species','lichen_moisture','lichen_cyan']}),on='k',how='left',validate='m:1').merge(agg(Taug).rename(columns={a:a+'_aug' for a in ['matched_species','lichen_moisture','lichen_cyan']}),on='k',how='left',validate='m:1').merge(pd.DataFrame(eff,columns=['k','records','datasets']),on='k',how='left',validate='m:1')
for a,b in [('record_log','records'),('dataset_log','datasets')]:C[a]=np.log1p(C[b].astype(float))
# Calculate predictions with fixed camera selection and correction recipe.
# Reliability affects only the new low-fraction extension, never existing supported locations.
ARMS=['v12','rf57_original','rf63_original','rf57_extended','rf63_extended','rf63_reliability','rf63_augmented','rf63_augmented_reliability','bias_only_extended']
dcols=[a+'_delta' for a in ARMS if a!='v12']
for a in dcols:C[a]=0.
C['supported_fixed']=False;C['supported_aug']=False;C['reason_fixed']='';C['reason_aug']='';C['shrink_fixed']=0.;C['shrink_aug']=0.
fold=[]
for i,r in C.iterrows():
    for panel in ['fixed','aug']:
        why='fixed eligible'
        if not r.eligible_geometry:why='geometry/atlas/method'
        elif pd.isna(r['matched_species_'+panel]) or r['matched_species_'+panel]<3:why='lichen traits <3'
        else:
            target=r.to_dict()
            for a in ['matched_species','lichen_moisture','lichen_cyan']:target[a]=r[a+'_'+panel]
            target.update(matched_log=float(np.log1p(target['matched_species'])),region=r.site,y=np.nan,v12=np.nan)
            if not np.isfinite(np.array([target[x] for x in bio+nu],float)).all():why='missing features'
            else:
                V=pd.concat([B,pd.DataFrame([target])],ignore_index=True)
                tr,te=f57['split'](V,np.ones(len(V),bool),r.site,40)
                D=B[f63['buffer'](B,V[te])];assert np.array_equal(V[tr].k.to_numpy(),D.k.to_numpy())
                if D.region.nunique()<3:why='training regions <3'
                else:
                    d,_=f57['corrections'](V,tr,te);s,_=f57['inner_strength'](V,tr,40)
                    rf57=float(d['direction'][0]*s['direction'])
                    opt,n=f63['tune'](D);v=f63['raw'](D,V[te])
                    al,st,loss=opt['joint_bias'];rf63=float(v['joint_bias',al][0]*st)
                    ia,is_,il=opt['bias_only'];bias=float(v['bias_only',ia][0]*is_)
                    original=bool(r.in_original)
                    # Predetermined, monotonic conservative attenuation; not tuned on archived points.
                    # Abundance support is specimen count, not a measured precision estimate.
                    shrink=1. if original else float(np.sqrt(min(1.,r.mountain_fraction/.3))*(r.abundance/(r.abundance+50))*(target['matched_species']/(target['matched_species']+5)))
                    C.loc[i,'supported_'+panel]=True;C.loc[i,'shrink_'+panel]=shrink
                    if panel=='fixed':
                        C.loc[i,'rf57_original_delta']=rf57 if original else 0.
                        C.loc[i,'rf63_original_delta']=rf63 if original else 0.
                        C.loc[i,'rf57_extended_delta']=rf57;C.loc[i,'rf63_extended_delta']=rf63
                        C.loc[i,'rf63_reliability_delta']=rf63*shrink;C.loc[i,'bias_only_extended_delta']=bias
                    else:
                        # For original domain do not replace existing RF63 result even when new traits exist.
                        C.loc[i,'rf63_augmented_delta']=C.loc[i,'rf63_original_delta'] if original else rf63
                        C.loc[i,'rf63_augmented_reliability_delta']=C.loc[i,'rf63_original_delta'] if original else rf63*shrink
                    fold.append(dict(site=r.site,panel=panel,alpha=al,strength=st,inner_mae=loss,inner_regions=n,train_regions=D.region.nunique(),groups=len(D),rf63=rf63,rf57=rf57,bias=bias,shrink=shrink))
        C.loc[i,'reason_'+panel]=why
    # Preserve original RF63 even if augmented coverage failed.
    if bool(r.in_original) and pd.notna(r.in_original):
        for a in ['rf63_augmented','rf63_augmented_reliability']:C.loc[i,a+'_delta']=C.loc[i,'rf63_original_delta']
C.to_csv(O/'frozen_sites.csv',index=False);pd.DataFrame(fold).to_csv(O/'fold_audit.csv',index=False)
rows=[]
for r in C.itertuples():
    for m in range(1,13):
        p=getattr(r,'m'+str(m));z=dict(site=r.site,month=m,v12=p)
        for a in ARMS[1:]:z[a]=float(f63['rel'](p,getattr(r,a+'_delta')))
        rows.append(z)
P=pd.DataFrame(rows)
assert (C.loc[C.method.ne(1),dcols]==0).all().all()
assert np.allclose(P.loc[P.site.isin(C.loc[C.in_original.eq(True),'site']),'rf63_original'],P.loc[P.site.isin(C.loc[C.in_original.eq(True),'site']),'rf63_extended'],equal_nan=True)
P.to_csv(O/'frozen_months.csv',index=False)
(O/'freeze.json').write_text(json.dumps(dict(rf56_sha256=h57,rf63_sha256=h63,rf60_sha256=h60,training_groups=len(B),training_labels=int(B.n.sum()),original_atlas=len(G),extended_atlas=atlas_n,new_atlas_cells=atlas_ext,targets=len(C),supported_fixed=int(C.supported_fixed.sum()),supported_aug=int(C.supported_aug.sum()),new_traits_queried=len(names),new_exact_matches=sum(x['accepted_name'] is not None for x in new),product_modified=False,freeze_sha256=hashlib.sha256((O/'frozen_months.csv').read_bytes()).hexdigest()),indent=2))

# Freeze seasonal 9 JST predictions before fetching observed weather PDFs.
assert len(C)==1
c=C.iloc[0];H=[]
for season,suffix in [('warm','may-oct'),('cold','nov-apr')]:
    with rio.open(onefile(f'v12/**/*_fog_by_hour_{suffix}.tif')) as f:
        assert f.count==8 and np.allclose(f.scales,1e-4)
        p=float(next(f.sample([(c.lon,c.lat)],indexes=4))[0])/10000.
    if not (c.raster_valid and c.height_ok and 0<=p<=1):p=np.nan
    z=dict(site=c.site,season=season,clock_jst=9,v12=p)
    for a in ARMS[1:]:z[a]=float(f63['rel'](p,c[a+'_delta']))
    H.append(z)
H=pd.DataFrame(H);H.to_csv(O/'frozen_9jst.csv',index=False)
# Only now request publicly posted annual station logs.

def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).replace('．','.')
def cx(w):return (w[0]+w[2])/2
def cy(w):return (w[1]+w[3])/2
def parse_page(pg,year,month):
    # PDF words are positioned in the original table. Isolate only the weather
    # column, never the separate full-day fog/hoarfrost marks or text remarks.
    W=pg.get_text('words',sort=True)
    H=[w for w in W if norm(w[4])=='天気' and w[1]<pg.rect.height*.30]
    if len(H)!=1:return [],'header weather not unique',None
    h=H[0];yh=cy(h)
    headers=sorted([w for w in W if abs(cy(w)-yh)<3],key=cx)
    left=[w for w in headers if cx(w)<cx(h)]
    right=[w for w in headers if cx(w)>cx(h)]
    if not left or not right:return [],'no neighboring headers',None
    l=(cx(left[-1])+cx(h))/2;r=(cx(right[0])+cx(h))/2
    hm=[w for w in headers if norm(w[4])=='月'];hd=[w for w in headers if norm(w[4])=='日']
    if len(hm)!=1 or len(hd)!=1:return [],'month/day headers not unique',None
    mx,dx=cx(hm[0]),cx(hd[0]);gap=abs(dx-mx)
    # fixed row y; table has one line per day. Column center of date numerals.
    days=[w for w in W if abs(cx(w)-dx)<gap*.45 and cy(w)>yh+2 and re.fullmatch(r'\d{1,2}',norm(w[4]))]
    nd=calendar.monthrange(year,month)[1];out=[]
    for d in days:
        dy=cy(d);dd=int(norm(d[4]))
        if not 1<=dd<=nd:continue
        m=[w for w in W if abs(cx(w)-mx)<gap*.45 and abs(cy(w)-dy)<3 and norm(w[4])==str(month)]
        if len(m)!=1:continue
        fields=sorted([w for w in W if l<=cx(w)<r and abs(cy(w)-dy)<3],key=cx)
        weather=''.join(norm(w[4]) for w in fields)
        # common meteorological observation terms; unrecognized/blank is missing.
        valid=bool(re.fullmatch(r'(?:快晴|晴れ?|曇り?|雨|雪|霧|みぞれ|霰|あられ|雹|ひょう|雷|霧雨|吹雪|にわか|砂|煙|薄曇|[0-9・/,+()\-])+',weather)) and bool(re.search('[晴曇雨雪霧雷霰雹れ]',weather))
        fog=bool(re.search('霧',weather.replace('霧雨',''))) if valid else None
        out.append(dict(year=year,month=month,day=dd,weather=weather,valid=valid,fog=fog))
    if len(out)!=nd or len({x['day'] for x in out})!=nd:return out,'date rows not complete',dict(weather_left=l,weather_right=r,dates=len(out),expected=nd)
    return out,'ok',dict(weather_left=l,weather_right=r,dates=len(out),expected=nd)
def fetch_year(y):
    url=f'https://nature2.jp/marsh/weather/{y}.pdf'
    try:
        res=requests.get(url,timeout=30,headers={'User-Agent':'Kiri scientific station data audit (github.com/zuizui0223/kiri)'})
        z=dict(year=y,url=url,http=res.status_code,sha256=hashlib.sha256(res.content).hexdigest(),bytes=len(res.content))
        if res.status_code!=200 or not res.content.startswith(b'%PDF'):return [],[],dict(z,error='not PDF')
        doc=fitz.open(stream=res.content,filetype='pdf')
        z['pages']=len(doc)
        if len(doc)!=12:return [],[],dict(z,error='annual PDF pages !=12')
        text=''.join(norm(pg.get_text()) for pg in doc)
        # Exact coordinates 36°07′08.43″N 138°09′33.76″E observed in modern PDFs.
        # Earlier archive reports different/coarse coords; never silently assume location.
        def canonical(s):return re.sub(r'[\s°º′’\'″”":.,．。、]','',s)
        ct=canonical(text)
        exact=('北緯36070843東経138093376' in ct)
        address=('八島湿原' in text and '10618' in text)
        time9=('午前9時' in text or '午前9:00' in text)
        z.update(exact_geo=bool(exact),same_address=bool(address),time9=bool(time9),coordinate_excerpt=re.findall(r'北緯.{0,55}',text)[:1])
        rows=[];a=[]
        for m,pg in enumerate(doc,1):
            p,why,details=parse_page(pg,y,m)
            a.append(dict(year=y,month=m,status=why,**(details or {})))
            if why=='ok':
                for q in p:q.update(exact_geo=exact,same_address=address,time9=time9)
                rows.extend(p)
        return rows,a,z
    except Exception as ex:return [],[],dict(year=y,url=url,error=str(ex)[:300])
rows=[];audit=[];pageaudit=[]
# 30-year normal and contemporary sensitivity, finite public files only.
with ThreadPoolExecutor(3) as ex:
    for d,a,z in ex.map(fetch_year,range(1991,2026)):
        rows.extend(d);pageaudit.extend(a);audit.append(z)
        print('archive',z['year'],z.get('http'),len(d),z.get('exact_geo'),flush=True)
pd.DataFrame(audit).to_csv(O/'source_audit.csv',index=False)
pd.DataFrame(pageaudit).to_csv(O/'page_audit.csv',index=False)
D=pd.DataFrame(rows,columns=['year','month','day','weather','valid','fog','exact_geo','same_address','time9'])
# Share numerical labels, not whole source archive; weather codes frequency is audit.
D.groupby(['weather','valid'],dropna=False).size().rename('count').reset_index().to_csv(O/'weather_code_audit.csv',index=False)
D['season']=np.where(D.month.between(5,10),'warm','cold')
D['valid_fog']=D.valid&D.fog.eq(True)
# Exact metadata + 9am only primary; all matching address but uncertain geometry separate.
Y=[]
for panel,S in [('exact_1991_2020',D[D.exact_geo&D.time9&D.year.between(1991,2020)]),('same_address_1991_2020_sensitivity',D[D.same_address&D.time9&D.year.between(1991,2020)]),('exact_2021_2025_sensitivity',D[D.exact_geo&D.time9&D.year.between(2021,2025)])]:
    T=S.groupby(['year','season']).agg(n=('valid','sum'),n_fog=('valid_fog','sum'),rows=('valid','size')).reset_index()
    T['expected']=[sum(calendar.monthrange(int(q.year),m)[1] for m in (range(5,11) if q.season=='warm' else [1,2,3,4,11,12])) for q in T.itertuples()]
    T=T[T.n.ge(T.expected*.8)].copy();T['observed']=T.n_fog/T.n;T['panel']=panel
    Y.append(T)
Y=pd.concat(Y,ignore_index=True);Y.to_csv(O/'year_season_9jst.csv',index=False)
V=Y.groupby(['panel','season']).agg(observed=('observed','mean'),years=('year','nunique'),n=('n','sum'),n_fog=('n_fog','sum')).reset_index()
V=V[V.years.ge(np.where(V.panel.str.startswith('exact_2021'),2,5))]
M=V.merge(H,on='season',validate='m:1')
S=[]
for a in ARMS:
    q=M[['panel','season','observed','years','n','n_fog',a]].rename(columns={a:'prediction'}).copy();q['arm']=a;q['ae']=abs(q.prediction-q.observed);q['bias']=q.prediction-q.observed;S.append(q)
S=pd.concat(S,ignore_index=True);S.to_csv(O/'seasons_scored.csv',index=False)
Q=S.groupby(['panel','arm']).agg(mae=('ae','mean'),bias=('bias','mean'),seasons=('season','nunique'),observed_records=('n','sum')).reset_index()
Q.to_csv(O/'macro_scores.csv',index=False)
J=dict(product_modified=False,site=str(c.site),raster_valid=bool(c.raster_valid),height_ok=bool(c.height_ok),method=int(c.method),novel_region=bool(c.novel_region),camera_grid_km=float(c.camera_grid_km),original_atlas=bool(c.in_original),supported_fixed=bool(c.supported_fixed),supported_aug=bool(c.supported_aug),years_downloaded=sum(z.get('http')==200 for z in audit),days_parsed=len(D),valid_weather_days=int(D.valid.sum()),scores=json.loads(Q.to_json(orient='records')),limits='Only 9 JST weather column, separate whole-day fog marker excluded. Exact documented georeference primary, old same-address coarse coordinate separate sensitivity. May-Oct and Nov-Apr within each calendar year, 80% valid days, equal year weight, at least five normal-period years. Prediction is 1991-2020 seasonal 9 JST normal; not an all-hour or event forecast. Location novelty relative to RF55 and RF63 camera sets only. No RF63 tuning on observations.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
