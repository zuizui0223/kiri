"""RF58: acquire BET bryophyte traits and Japanese GBIF occurrence aggregates.
Exact projected 40km neighborhoods, coordinate uncertainty disks fully contained.
No fog outcomes used for acquisition, no raw occurrence coordinates published.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,sqlite3,time,threading
import numpy as np,pandas as pd,requests
from pyproj import CRS,Transformer
O=Path('rf58');O.mkdir(exist_ok=True)
URL='https://api.gbif.org/v1/occurrence/search'
BET='https://www.envidat.ch/dataset/4865a082-169d-40d1-920b-fc20ad0acad2/resource/d2d2f958-051c-4638-a808-88547cc64d92/download/betdata.txt'
lock=threading.Lock();last=0.
def req(url,p=None):
    global last
    for i in range(4):
        with lock:
            d=.25-(time.monotonic()-last)
            if d>0:time.sleep(d)
            last=time.monotonic()
        try:
            r=requests.get(url,params=p,timeout=55,headers={'User-Agent':'Kiri reproducible research, github.com/zuizui0223/kiri'})
            if r.status_code in (401,403,404):r.raise_for_status()
            if r.status_code==429 or r.status_code>=500:
                time.sleep(max(2**(i+1),int(r.headers.get('Retry-After','0'))));continue
            r.raise_for_status();return r
        except (requests.Timeout,requests.ConnectionError):
            if i==3:raise
            time.sleep(2**i)
    raise RuntimeError('retry limit')
def get_bet():
    r=req(BET)
    b=r.content
    assert len(b)>10000 and b'<html' not in b[:512].lower(), (len(b),b[:100])
    (O/'betdata.txt').write_bytes(b)
    print('BET source',len(b),'header',b[:1500].decode('utf8',errors='replace'),flush=True)
    (O/'bet_source.json').write_text(json.dumps(dict(url=BET,doi='10.16904/envidat.348',license='CC BY-SA 4.0',bytes=len(b),sha256=hashlib.sha256(b).hexdigest()),indent=2))
def phylum(n):
    d=req('https://api.gbif.org/v1/species/match',dict(name=n,rank='PHYLUM',kingdom='Plantae',strict='true')).json()
    assert d.get('matchType')=='EXACT' and d.get('rank')=='PHYLUM' and d.get('kingdom')=='Plantae',d
    return int(d.get('acceptedUsageKey',d['usageKey']))
FIELDS=['key','species','acceptedScientificName','scientificName','taxonRank','decimalLongitude','decimalLatitude','coordinateUncertaintyInMeters','year','datasetKey','occurrenceStatus','phylum']
def pull(box,key,lo=1950,hi=2026):
    x0,y0,x1,y1=box
    p=dict(taxonKey=key,country='JP',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='PRESENT',coordinateUncertaintyInMeters='0,20000',year=f'{lo},{hi}',decimalLatitude=f'{y0:.6f},{y1:.6f}',decimalLongitude=f'{x0:.6f},{x1:.6f}',limit=300,offset=0)
    d=req(URL,p).json();n=int(d['count'])
    if n>80000:
        assert lo<hi
        m=(lo+hi)//2;a,b=pull(box,key,lo,m),pull(box,key,m+1,hi);return a[0]+b[0],a[1]+b[1]
    out=[];got=0
    while True:
        b=d['results'];out.extend({k:r.get(k) for k in FIELDS} for r in b);got+=len(b)
        if d['endOfRecords'] or got>=n:break
        assert b
        p['offset']=got;d=req(URL,p).json()
    return out,[dict(taxon_key=key,lo=lo,hi=hi,reported=n,retrieved=got)]
def acquire():
    G=pd.read_csv('prep/grids.csv')
    B=pd.read_csv('rf48/predictions.csv')[['region','k']].drop_duplicates()
    C=pd.read_csv('rf55/catalog.csv')
    C=C[C.raster_valid&C.height_ok&C.method.eq(1)&C.observed_groups.gt(0)]
    W=pd.concat([B[['k']],C[['k']]],ignore_index=True).drop_duplicates()
    x0=float((G.x-G.k//10000*20000).median());y0=float((G.y-G.k%10000*20000).median())
    assert np.allclose(G.x,x0+G.k//10000*20000) and np.allclose(G.y,y0+G.k%10000*20000)
    W=W.assign(x=x0+W.k//10000*20000,y=y0+W.k%10000*20000)
    con=sqlite3.connect('source/japan_ferns_shape_full.gpkg');wkt=con.execute('select definition from gpkg_spatial_ref_sys where srs_id=100000').fetchone()[0];con.close()
    crs=CRS.from_wkt(wkt);tf=Transformer.from_crs(4326,crs,always_xy=True);inv=Transformer.from_crs(crs,4326,always_xy=True)
    tx,ty=tf.transform(C.lon.to_numpy(),C.lat.to_numpy());cx=x0+C.k//10000*20000;cy=y0+C.k%10000*20000
    assert np.max(abs(tx-cx))<=10000.1 and np.max(abs(ty-cy))<=10000.1
    W.to_csv(O/'neighborhood_centers.csv',index=False)
    names=['Bryophyta','Marchantiophyta','Anthocerotophyta'];keys={n:phylum(n) for n in names};print('phylum keys',keys,flush=True)
    def one(t):
        r,key=t
        bb=inv.transform_bounds(r.x-40000,r.y-40000,r.x+40000,r.y+40000,densify_pts=41)
        bb=(bb[0]-.02,bb[1]-.02,bb[2]+.02,bb[3]+.02)
        rows,aud=pull(bb,key)
        print('grid',r.k,'key',key,'raw',len(rows),flush=True)
        return rows,[dict(k=int(r.k),**a) for a in aud]
    records=[];audit=[]
    with ThreadPoolExecutor(5) as ex:
        for rows,aud in ex.map(one,[(r,key) for r in W.itertuples(index=False) for key in keys.values()]):records+=rows;audit+=aud
    A=pd.DataFrame(records,columns=FIELDS).drop_duplicates('key')
    for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:A[c]=pd.to_numeric(A[c],errors='coerce')
    A=A[A.occurrenceStatus.isin(['PRESENT','DETECTED'])&A.datasetKey.notna()&A.decimalLatitude.between(24,46)&A.decimalLongitude.between(122,146)&A.year.between(1950,2026)&A.coordinateUncertaintyInMeters.between(0,20000)&A.phylum.isin(names)].copy()
    # Exact binomial names only; retain reported and accepted species separately.
    pat=r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b'
    A['species']=A.species.str.extract(pat)[0].fillna(A.acceptedScientificName.str.extract(pat)[0].where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM'])))
    A['reported_species']=A.scientificName.str.extract(pat)[0].where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))
    A=A[A.species.notna()].copy();A['reported_species']=A.reported_species.fillna(A.species)
    xx,yy=tf.transform(A.decimalLongitude.to_numpy(),A.decimalLatitude.to_numpy())
    Z=[];E=[]
    for r in W.itertuples(index=False):
        Q=A[np.hypot(xx-r.x,yy-r.y)+A.coordinateUncertaintyInMeters.to_numpy()<=40000]
        Z.append(Q.groupby(['species','reported_species','phylum']).size().rename('records').reset_index().assign(k=r.k))
        E.append(dict(k=int(r.k),records=len(Q),species=Q.species.nunique(),datasets=Q.datasetKey.nunique(),liverwort_fraction=float(Q.loc[Q.phylum.eq('Marchantiophyta'),'species'].nunique()/max(1,Q.species.nunique()))))
    pd.concat(Z,ignore_index=True).to_csv(O/'bryophyte_counts.csv',index=False)
    pd.DataFrame(E).to_csv(O/'bryophyte_effort.csv',index=False)
    A.groupby('datasetKey').size().rename('records').reset_index().to_csv(O/'dataset_coverage.csv',index=False)
    J=dict(product_modified=False,queries=audit,phylum_keys=keys,grids=len(W),unique_valid_records=len(A),species=int(A.species.nunique()),camera_regions=B.region.nunique(),external_sites=len(C),notes='GBIF PRESENT, 1950-2026, country JP, uncertainty<=20km and full disk within projected 40km. Aggregate only. Original atlas absent grids use exact geometric centre from original atlas grid definition.')
    (O/'acquisition.json').write_text(json.dumps(J,indent=2));print('acquisition', {k:v for k,v in J.items() if k!='queries'},flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='bet':get_bet()
    elif sys.argv[1]=='gbif':acquire()
    else:raise ValueError(sys.argv)
