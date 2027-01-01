"""RF52 targeted known-precision GBIF lichen acquisition; immutable comparison neighborhoods.
Only aggregate counts and trait responses published, no occurrence coordinates.
Usage: rf52.py acquire|augment
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,time,sqlite3,threading
import numpy as np,pandas as pd,requests
from pyproj import CRS,Transformer
from rf47_italic_lichen_traits import call,align,field,number,as_text
O=Path('rf49');O.mkdir(exist_ok=True)
URL='https://api.gbif.org/v1/occurrence/search'
BASE=dict(taxonKey=180,country='JP',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='DETECTED',coordinateUncertaintyInMeters='0,20000',limit=300)
FIELDS=['key','species','acceptedScientificName','scientificName','taxonRank','decimalLongitude','decimalLatitude','coordinateUncertaintyInMeters','year','datasetKey','occurrenceStatus']
lock=threading.Lock();last=0.
def get(p):
    global last
    for i in range(4):
        with lock:
            delta=.25-(time.monotonic()-last)
            if delta>0:time.sleep(delta)
            last=time.monotonic()
        r=requests.get(URL,params=p,timeout=45,headers={'User-Agent':'Kiri reproducible research, github.com/zuizui0223/kiri'})
        if r.status_code in (401,403):r.raise_for_status()
        if r.status_code==429 or r.status_code>=500:
            time.sleep(max(2**(i+1),int(r.headers.get('Retry-After','0'))));continue
        r.raise_for_status();return r.json()
    raise RuntimeError('GBIF retry limit')
def pull(box,lo=1950,hi=2026):
    xmin,ymin,xmax,ymax=box
    p=dict(BASE,year=f'{lo},{hi}',decimalLatitude=f'{ymin:.6f},{ymax:.6f}',decimalLongitude=f'{xmin:.6f},{xmax:.6f}',offset=0)
    d=get(p);n=int(d['count'])
    if n>80000:
        if lo==hi:raise RuntimeError('one year above GBIF search limit')
        mid=(lo+hi)//2
        a,b=pull(box,lo,mid),pull(box,mid+1,hi);return a[0]+b[0],a[1]+b[1]
    out=[];got=0
    while True:
        batch=d['results'];out.extend({k:r.get(k) for k in FIELDS} for r in batch);got+=len(batch)
        if d['endOfRecords'] or got>=n:break
        if not batch:raise RuntimeError('empty page before complete')
        p['offset']=got;d=get(p)
    return out,[dict(lo=lo,hi=hi,reported=n,retrieved=got)]
def write_coverage(T):
    C=pd.read_csv(O/'camera_neighborhood_species.csv')
    D=C.merge(T,on='species',how='left',validate='m:1')
    D['trait_known']=D.aridity_min.notna()&D.aridity_max.notna()&D.accepted_name.notna()
    D.groupby(['region','k','radius_km','tier']).agg(known_traits=('trait_known','sum'),records=('records','sum')).reset_index().to_csv(O/'trait_coverage.csv',index=False)
def acquire():
    con=sqlite3.connect('source/japan_ferns_shape_full.gpkg')
    row=con.execute('SELECT s.definition FROM gpkg_contents c JOIN gpkg_spatial_ref_sys s ON c.srs_id=s.srs_id WHERE c.data_type=\'features\'').fetchone()
    con.close();crs=CRS.from_wkt(row[0])
    inv=Transformer.from_crs(crs,4326,always_xy=True);tf=Transformer.from_crs(4326,crs,always_xy=True)
    G=pd.read_csv('prep/grids.csv')[['k','x','y']]
    B=pd.read_csv('rf48/predictions.csv')[['region','k']].drop_duplicates().merge(G,on='k',validate='m:1')
    assert len(B)==10 and B.region.nunique()==9
    def one(r):
        box=inv.transform_bounds(r.x-60000,r.y-60000,r.x+60000,r.y+60000,densify_pts=41)
        box=(box[0]-.02,box[1]-.02,box[2]+.02,box[3]+.02)
        records,audit=pull(box)
        print(r.region,int(r.k),'retrieved',len(records),flush=True)
        return records,[dict(region=r.region,k=int(r.k),**a) for a in audit]
    records=[];audit=[]
    with ThreadPoolExecutor(3) as ex:
        for out,info in ex.map(one,B.itertuples(index=False)):records.extend(out);audit.extend(info)
    A=pd.DataFrame(records,columns=FIELDS).drop_duplicates('key')
    for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:A[c]=pd.to_numeric(A[c],errors='coerce')
    A=A[A.occurrenceStatus.isin(['PRESENT','DETECTED'])&A.datasetKey.notna()&A.decimalLatitude.between(24,46)&A.decimalLongitude.between(122,146)&A.year.between(1950,2026)&A.coordinateUncertaintyInMeters.between(0,20000)].copy()
    alias=A.acceptedScientificName.fillna(A.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
    A['species']=A.species.fillna(alias.where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))).str.strip().str.replace(' ','_',regex=False)
    A=A[A.species.notna()].copy();x,y=tf.transform(A.decimalLongitude.to_numpy(),A.decimalLatitude.to_numpy())
    out=[];eff=[]
    for r in B.itertuples(index=False):
        d=np.hypot(x-r.x,y-r.y)
        for radius in [20,40,60]:
            Q=A[(d+A.coordinateUncertaintyInMeters.to_numpy()<=radius*1000)]
            z=Q.groupby('species').size().rename('records').reset_index().assign(region=r.region,k=r.k,radius_km=radius,tier='known')
            out.append(z);eff.append(dict(region=r.region,k=r.k,radius_km=radius,tier='known',records=len(Q),known_records=len(Q),unknown_records=0,species=Q.species.nunique(),datasets=Q.datasetKey.nunique()))
    C=pd.concat(out,ignore_index=True);C.to_csv(O/'camera_neighborhood_species.csv',index=False)
    pd.DataFrame(eff).to_csv(O/'camera_neighborhood_effort.csv',index=False)
    A.groupby('datasetKey').size().rename('records').reset_index().to_csv(O/'source_dataset_coverage.csv',index=False)
    T=pd.read_csv('traits/italic_species_traits.csv');T.to_csv(O/'italic_augmented_traits.csv',index=False);write_coverage(T)
    D=dict(product_modified=False,source='GBIF occurrence/search, targeted projected 60km bounding boxes; known <=20km uncertainty only',queries=audit,unique_valid_records=len(A),unique_species=int(A.species.nunique()),neighborhood_species=int(C.species.nunique()),additional_requested=0,additional_exact=0,total_exact=int(T.accepted_name.notna().sum()),limits='Known uncertainty disks wholly within 20/40/60km coarse grid-centre neighborhoods. Same camera panel, not new camera sites. Unknown coordinate precision excluded, species occurrence-only.')
    (O/'decision.json').write_text(json.dumps(D,indent=2));print(json.dumps(D,indent=2),flush=True)
def augment():
    C=pd.read_csv(O/'camera_neighborhood_species.csv');T=pd.read_csv(O/'italic_augmented_traits.csv')
    # Presence at 40 km (primary) first, then 60 km. No camera y values used.
    p40=C[C.radius_km.eq(40)].groupby('species').agg(reg40=('region','nunique'),rec40=('records','sum')).reset_index()
    p60=C[C.radius_km.eq(60)].groupby('species').agg(reg60=('region','nunique'),rec60=('records','sum')).reset_index()
    pool=p60.merge(p40,on='species',how='left').fillna(0)
    names=pool[~pool.species.isin(T.species)].sort_values(['reg40','reg60','rec40','rec60','species'],ascending=[False,False,False,False,True]).head(120).species.tolist()
    raw={};matches={}
    def match(n):
        d,http=call('match',n.replace('_',' '));a,why=align(n,d) if d is not None else (None,'request_failed')
        return n,d,http,a,why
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
    T=pd.concat([T,pd.DataFrame(new)],ignore_index=True);T.to_csv(O/'italic_augmented_traits.csv',index=False)
    (O/'new_match_responses.json').write_text(json.dumps(raw,ensure_ascii=False));(O/'new_ecology_responses.json').write_text(json.dumps(eco,ensure_ascii=False))
    write_coverage(T)
    D=json.loads((O/'decision.json').read_text());D.update(additional_requested=len(names),additional_exact=int(pd.DataFrame(new).accepted_name.notna().sum()) if new else 0,total_exact=int(T.accepted_name.notna().sum()))
    (O/'decision.json').write_text(json.dumps(D,indent=2));print(json.dumps(D,indent=2),flush=True)
if __name__=='__main__':
    {'acquire':acquire,'augment':augment}[sys.argv[1]]()
