"""RF49: broaden lichen occurrence coverage, audit exact traits, coarse camera neighborhoods.
No precise occurrence coordinates or record keys in artifact. No fog labels used to select traits.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time
import numpy as np,pandas as pd,requests,geopandas as gp
from pyproj import Transformer
from rf47_italic_lichen_traits import call,align,field,number,as_text
O=Path('rf49');O.mkdir(exist_ok=True)
URL='https://api.gbif.org/v1/occurrence/search'
BASE=dict(taxonKey=180,country='JP',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='DETECTED',limit=300)
fields=['key','species','acceptedScientificName','scientificName','taxonRank','decimalLongitude','decimalLatitude','coordinateUncertaintyInMeters','year','datasetKey','occurrenceStatus']
s=requests.Session();s.headers['User-Agent']='Kiri reproducible research contact project zuizui0223/kiri'
audit=[];records=[]
def get(p):
    for i in range(4):
        z=s.get(URL,params=p,timeout=60)
        if z.status_code in (401,403):z.raise_for_status()
        if z.status_code==429 or z.status_code>=500:
            time.sleep(max(2**(i+1),int(z.headers.get('Retry-After','0'))));continue
        z.raise_for_status();return z.json()
    raise RuntimeError('GBIF retry limit')
def fetch(lo,hi):
    p=dict(BASE,year=f'{lo},{hi}',offset=0)
    d=get(p);n=int(d['count'])
    if n>90000:
        if lo==hi:raise RuntimeError('one year above API paging limit')
        mid=(lo+hi)//2;fetch(lo,mid);fetch(mid+1,hi);return
    got=0
    while True:
        batch=d['results'];records.extend({k:r.get(k) for k in fields} for r in batch);got+=len(batch)
        if d['endOfRecords'] or got>=n:break
        if not batch:raise RuntimeError('empty page before complete')
        p['offset']=got;time.sleep(.12);d=get(p)
    audit.append(dict(lo=lo,hi=hi,reported=n,retrieved=got))
    print('GBIF years',lo,hi,n,got,flush=True)
for lo,hi in [(1950,1979),(1980,1999),(2000,2009),(2010,2019),(2020,2026)]:fetch(lo,hi)
A=pd.DataFrame(records).drop_duplicates('key')
for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:A[c]=pd.to_numeric(A[c],errors='coerce')
A=A[A.occurrenceStatus.isin(['PRESENT','DETECTED'])&A.datasetKey.notna()&A.decimalLatitude.between(24,46)&A.decimalLongitude.between(122,146)&A.year.between(1950,2026)].copy()
alias=A.acceptedScientificName.fillna(A.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
A['species']=A.species.fillna(alias.where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))).str.strip().str.replace(' ','_',regex=False)
A=A[A.species.notna()].copy()
A['precision']=np.where(A.coordinateUncertaintyInMeters.between(0,20000),'known_0_20km',np.where(A.coordinateUncertaintyInMeters.isna(),'unknown','excluded'))
S=gp.read_file('source/japan_ferns_shape_full.gpkg');b=S.geometry.bounds
x0,y0=b.minx.min(),b.miny.min();tf=Transformer.from_crs(4326,S.crs,always_xy=True)
x,y=tf.transform(A.decimalLongitude.to_numpy(),A.decimalLatitude.to_numpy())
B=pd.read_csv('rf48/predictions.csv')[['region','k']].drop_duplicates()
pieces=[];eff=[]
# Distances from grid centres, not exact camera locations; known precision disk entirely inside radius.
for row in B.itertuples(index=False):
    k=int(row.k);cx=x0+(k//10000+.5)*20000;cy=y0+(k%10000+.5)*20000
    d=np.hypot(x-cx,y-cy)
    for radius in [20,40,60]:
        known=A.precision.eq('known_0_20km')&(d+A.coordinateUncertaintyInMeters.to_numpy()<=radius*1000)
        unknown=A.precision.eq('unknown')&(d<=radius*1000)
        for tier,mask in [('known',known),('known_plus_unknown',known|unknown)]:
            M=A[mask]
            z=M.groupby('species').size().rename('records').reset_index()
            z=z.assign(region=row.region,k=k,radius_km=radius,tier=tier)
            pieces.append(z)
            eff.append(dict(region=row.region,k=k,radius_km=radius,tier=tier,records=len(M),known_records=int(known.sum()),unknown_records=int((mask&unknown).sum()),species=M.species.nunique(),datasets=M.datasetKey.nunique()))
C=pd.concat(pieces,ignore_index=True);C.to_csv(O/'camera_neighborhood_species.csv',index=False)
pd.DataFrame(eff).to_csv(O/'camera_neighborhood_effort.csv',index=False)
A.groupby(['precision','datasetKey']).size().rename('records').reset_index().to_csv(O/'source_dataset_coverage.csv',index=False)
T=pd.read_csv('traits/italic_species_traits.csv')
# Pre-existing exact matches plus at most 200 new taxa ranked on occurrence coverage, not fog.
pool=C[(C.radius_km.eq(60))&C.tier.eq('known')].groupby('species').agg(regions=('region','nunique'),records=('records','sum')).reset_index()
alt=C[(C.radius_km.eq(60))&C.tier.eq('known_plus_unknown')].groupby('species').agg(alt_regions=('region','nunique'),alt_records=('records','sum')).reset_index()
pool=alt.merge(pool,on='species',how='left').fillna(0)
pool=pool[~pool.species.isin(T.species)].sort_values(['regions','alt_regions','records','alt_records','species'],ascending=[False,False,False,False,True]).head(200)
names=pool.species.tolist();raw={};matches={}
def match(n):
    d,http=call('match',n.replace('_',' '));a,why=align(n,d) if d is not None else (None,'request_failed')
    return n,d,http,a,why
with ThreadPoolExecutor(4) as ex:
    for n,d,http,a,why in ex.map(match,names):raw[n]=d;matches[n]=(a,why,http)
accepted=sorted({a for a,_,_ in matches.values() if a is not None})
eco={}
with ThreadPoolExecutor(4) as ex:
    for n,(d,http) in zip(accepted,ex.map(lambda n:call('ecology-traits',n),accepted)):eco[n]=(d,http)
new=[]
for n,(a,why,mhttp) in matches.items():
    d,http=eco.get(a,(None,'not_requested'))
    z=dict(species=n,accepted_name=a,match_decision=why,match_http=mhttp,ecology_http=http)
    for f in ['substrata','photobiont','growth_form','phytoclimatic_range','special_requirements_for_water','reproductive_strategy']:z[f]=as_text(field(d,f)) if d is not None else ''
    for base in ['aridity','solar_irradiation','ph_of_the_substrata','eutrophication']:
        for side in ['min','max']:z[base+'_'+side]=number(d,base,side) if d is not None else None
    new.append(z)
T=pd.concat([T,pd.DataFrame(new)],ignore_index=True);T.to_csv(O/'italic_augmented_traits.csv',index=False)
(O/'new_match_responses.json').write_text(json.dumps(raw,ensure_ascii=False))
(O/'new_ecology_responses.json').write_text(json.dumps(eco,ensure_ascii=False))
D=C.merge(T,on='species',how='left',validate='m:1')
D['trait_known']=D.aridity_min.notna()&D.aridity_max.notna()&D.accepted_name.notna()
D.groupby(['region','k','radius_km','tier']).agg(known_traits=('trait_known','sum'),records=('records','sum')).reset_index().to_csv(O/'trait_coverage.csv',index=False)
decision=dict(product_modified=False,gbif_query=audit,valid_records=len(A),species=int(A.species.nunique()),precision=A.precision.value_counts().to_dict(),neighborhood_species=int(C.species.nunique()),additional_requested=len(names),additional_exact=int(pd.DataFrame(new).accepted_name.notna().sum()) if new else 0,total_exact=int(T.accepted_name.notna().sum()),limits='Known precision disk entirely within 20/40/60km of coarse camera-grid centre (not site); unknown precision sensitivity only. Occurrence-only, no fog labels in trait selection. Italian habitat proxies, no trait imputation.')
(O/'decision.json').write_text(json.dumps(decision,indent=2))
print(json.dumps(decision,indent=2),flush=True)
