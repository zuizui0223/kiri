"""RF46: acquire published lichen photobiont/CCM trait data and independent
Japanese occurrence panel; no inferred trait assignments or product change.
"""
from pathlib import Path
from urllib.parse import quote,urljoin
import json
import pandas as pd,numpy as np,requests,geopandas as gp
from pyproj import Transformer
from rf43_national_vegetation_survey import query
from rf41a4_independent_fern_source import get
import rf37_fern_traits as r
O=Path('rf46');O.mkdir(exist_ok=True)
DRYAD='https://datadryad.org'
DOI='10.5061/dryad.5dv41ns8h'
def dryad():
    log=[];files=[]
    def req(u):
        z=requests.get(u,timeout=60,headers={'Accept':'application/json','User-Agent':'Kiri research reproducibility'},allow_redirects=True)
        log.append(dict(url=u,status=z.status_code))
        z.raise_for_status();return z.json()
    try:
        d=req(DRYAD+'/api/v2/datasets/'+quote('doi:'+DOI,safe=''))
        (O/'dryad_metadata.json').write_text(json.dumps(d,indent=2))
        link=d.get('_links',{}).get('stash:version',{}).get('href')
        if not link:raise ValueError('No current version link in Dryad response')
        v=req(urljoin(DRYAD,link))
        link=v.get('_links',{}).get('stash:files',{}).get('href')
        if not link:raise ValueError('No files link in version response')
        f=req(urljoin(DRYAD,link))
        (O/'dryad_files.json').write_text(json.dumps(f,indent=2))
        for s in f.get('_embedded',{}).get('stash:files',[]):
            name=Path(s.get('path','')).name
            if name not in ['CCM.csv','README_DATASET_Koch_et_al.txt']:continue
            link=s.get('_links',{}).get('stash:download',{}).get('href')
            if not link:continue
            u=urljoin(DRYAD,link);z=requests.get(u,timeout=60)
            log.append(dict(url=u,status=z.status_code))
            if z.status_code!=200:continue
            if len(z.content)>10_000_000:raise ValueError('unexpected size of trait file')
            if z.text.lstrip().lower().startswith(('<html','<!doctype html')):continue
            (O/name).write_bytes(z.content);files.append(name)
    except Exception as e:log.append(dict(error=type(e).__name__,message=str(e)[:250]))
    (O/'trait_acquisition.json').write_text(json.dumps(dict(doi=DOI,files=files,log=log),indent=2))
    if 'CCM.csv' in files:
        c=pd.read_csv(O/'CCM.csv');(O/'trait_schema.json').write_text(json.dumps(dict(rows=len(c),columns=c.columns.tolist(),examples=c.head(3).fillna('').astype(str).to_dict('records')),indent=2))
    return files
def main():
    files=dryad()
    m=get('species/match',{'name':'Lecanoromycetes','rank':'CLASS'})
    assert m.get('rank')=='CLASS' and m.get('matchType')=='EXACT',m
    base=dict(taxonKey=m['usageKey'],country='JP',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='DETECTED',coordinateUncertaintyInMeters='0,5000')
    data=[];audit=[]
    for lo,hi in [(1950,1979),(1980,1999),(2000,2009),(2010,2019),(2020,2026)]:
        d,a=query('lichen',dict(base,year=f'{lo},{hi}'));data.append(d);audit.append(a)
    A=pd.concat(data,ignore_index=True).drop_duplicates('key')
    for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:A[c]=pd.to_numeric(A[c],errors='coerce')
    A=A[A.occurrenceStatus.isin(['PRESENT','DETECTED'])&A.datasetKey.notna()&A.decimalLatitude.between(24,46)&A.decimalLongitude.between(122,146)&A.coordinateUncertaintyInMeters.between(0,5000)&A.year.between(1950,2026)].copy()
    alias=A.acceptedScientificName.fillna(A.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
    A['species']=A.species.fillna(alias.where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM']))).str.strip().str.replace(' ','_',regex=False)
    A=A[A.species.notna()]
    A.groupby(['datasetKey','basisOfRecord'],dropna=False).size().rename('records').reset_index().to_csv(O/'dataset_coverage.csv',index=False)
    A.groupby('species').size().rename('records').reset_index().to_csv(O/'species_coverage.csv',index=False)
    G=pd.read_csv('prep/grids.csv');S=gp.read_file('source/japan_ferns_shape_full.gpkg');b=S.geometry.bounds
    x0,y0=b.minx.min(),b.miny.min();tf=Transformer.from_crs(4326,S.crs,always_xy=True)
    x,y=tf.transform(A.decimalLongitude.to_numpy(),A.decimalLatitude.to_numpy())
    A['k']=r.grid_key(x,y,x0,y0)
    dx=(x-x0)%20000;dy=(y-y0)%20000
    A['buffered']=np.minimum.reduce([dx,20000-dx,dy,20000-dy])>1.5*A.coordinateUncertaintyInMeters
    M=A[A.buffered&A.k.isin(G.k)].copy()
    M['block']=M.k.map(G.set_index('k').block)
    # Only coarse grid species counts, no coordinate/record IDs.
    M.groupby(['k','block','species'],as_index=False).size().to_csv(O/'regional_species_counts.csv',index=False)
    M.groupby(['k','block','datasetKey'],as_index=False).size().to_csv(O/'regional_effort.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(product_modified=False,trait_doi=DOI,trait_files=files,occurrence_query=audit,class_match=m,valid_records=len(A),valid_species=A.species.nunique(),atlas_region_records=len(M),atlas_region_species=M.species.nunique(),atlas_grids=M.k.nunique(),atlas_blocks=M.block.nunique(),limits='Lecanoromycetes class covers many but not all lichens (trait overlap required); occurrence-only, explicit positional precision <=5 km and buffer; no exact locations published; no trait inferred from genus or taxonomy. Published species trait table must be semantically reviewed before modeling.'),indent=2))
    print((O/'decision.json').read_text(),flush=True)
if __name__=='__main__':main()
