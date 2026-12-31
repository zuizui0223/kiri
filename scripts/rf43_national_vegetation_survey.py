"""RF43: separate-source historical vegetation survey, post-atlas all evidence,
and earlier human observations. No release changes. Regional test uses full 20-km
atlas cells; local test requires recorded <=500 m precision in mountain raster.
"""
from pathlib import Path
import json,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,geopandas as gp
from pyproj import Transformer
import rf37_fern_traits as r
from rf41a4_independent_fern_source import get,geometry
import rf41a4_independent_fern_score as sc
from rf40a_fog_opportunity import make_features
O=Path('rf43');O.mkdir(exist_ok=True)
SOURCES={
 'vegetation_common': 'd1d4931c-ba3a-4ebe-9e64-0b544d0d3271',
 'vegetation_rare': 'd4cca499-31be-445d-a16a-b927a035767f'
}
FAMILY={'Hymenophyllum','Crepidomanes','Vandenboschia','Didymoglossum','Abrodictyum','Trichomanes','Cephalomanes','Callistopteris'}
def query(tag,params):
    headers=['key','species','speciesKey','scientificName','acceptedScientificName','taxonRank','year','decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','datasetKey','basisOfRecord','occurrenceStatus','eventID','occurrenceID','institutionCode','collectionCode','catalogNumber']
    p=dict(params,limit=300,offset=0)
    f=get('occurrence/search',p);n=f['count']
    if n>=100000:raise RuntimeError(('partition needed',tag,n))
    with ThreadPoolExecutor(5) as pool:
        pages=list(pool.map(lambda i:get('occurrence/search',{**p,'offset':i})['results'],range(300,n,300)))
    rows=f['results']+[r for page in pages for r in page]
    assert len(rows)==len({x['key'] for x in rows}),tag
    assert abs(n-len(rows))<=2,(tag,n,len(rows))
    d=pd.DataFrame([{k:x.get(k) for k in headers} for x in rows],columns=headers)
    d['source']=tag
    print(tag,n,len(d),flush=True)
    return d,dict(source=tag,api_count=n,retrieved=len(d),params=params)
def acquire():
    match=get('species/match',{'name':'Polypodiopsida','rank':'CLASS'})
    assert match['rank']=='CLASS' and match['matchType']=='EXACT'
    base=dict(taxonKey=match['usageKey'],country='JP',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='DETECTED')
    data=[];audit=[];meta={}
    for tag,key in SOURCES.items():
        meta[tag]=get('dataset/'+key,{})
        params=dict(base,datasetKey=key)
        n=get('occurrence/search',{**params,'limit':0})['count']
        if n>=100000:
            for lo in range(1957,1989,4):
                d,a=query(tag,dict(params,year=f'{lo},{min(lo+3,1988)}'));data.append(d);audit.append(a)
        else:
            d,a=query(tag,params);data.append(d);audit.append(a)
    for y in range(2023,2027):
        d,a=query('recent_all',dict(base,year=y,coordinateUncertaintyInMeters='0,5000'));data.append(d);audit.append(a)
    for lo,hi in [(2000,2009),(2010,2016),(2017,2022)]:
        d,a=query('earlier_human',dict(base,year=f'{lo},{hi}',basisOfRecord='HUMAN_OBSERVATION',coordinateUncertaintyInMeters='0,5000'));data.append(d);audit.append(a)
    (O/'source_metadata.json').write_text(json.dumps({k:{a:v.get(a) for a in ['key','title','description','doi','license','pubDate','samplingDescription','geographicCoverages','temporalCoverages','taxonomicCoverages']} for k,v in meta.items()},default=str,indent=2))
    (O/'queries.json').write_text(json.dumps(dict(class_match=match,queries=audit),indent=2))
    A=pd.concat(data,ignore_index=True)
    for c in ['decimalLatitude','decimalLongitude','coordinateUncertaintyInMeters','year']:A[c]=pd.to_numeric(A[c],errors='coerce')
    name=A.acceptedScientificName.fillna(A.scientificName).str.extract(r'^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b')[0]
    A['species']=A.species.fillna(name.where(A.taxonRank.isin(['SPECIES','SUBSPECIES','VARIETY','FORM'])))
    A['taxon']=A.species.str.strip().str.replace(' ','_',regex=False)
    A['genus']=A.taxon.str.split('_').str[0]
    A['filmy_family']=A.genus.isin(FAMILY)
    A['valid']=(A.occurrenceStatus.isin(['DETECTED','PRESENT']) & A.datasetKey.notna() & A.taxon.notna() & A.decimalLatitude.between(24,46) & A.decimalLongitude.between(122,146))
    recent=A.source.eq('recent_all');older=A.source.eq('earlier_human')
    A.loc[recent,'valid'] &= A.loc[recent,'year'].between(2023,2026)&A.loc[recent,'basisOfRecord'].isin(['HUMAN_OBSERVATION','PRESERVED_SPECIMEN','MATERIAL_SAMPLE','MACHINE_OBSERVATION','OBSERVATION','MATERIAL_CITATION'])
    A.loc[older,'valid'] &= A.loc[older,'year'].between(2000,2022)&A.loc[older,'basisOfRecord'].eq('HUMAN_OBSERVATION')
    for tag,key in SOURCES.items():A.loc[A.source.eq(tag),'valid'] &= A.loc[A.source.eq(tag),'datasetKey'].eq(key)
    A['known5000']=A.coordinateUncertaintyInMeters.between(0,5000)
    A['known500']=A.coordinateUncertaintyInMeters.between(0,500)
    d=[]
    for tag,g in A.groupby('source'):
        d.append(dict(source=tag,raw=len(g),valid=int(g.valid.sum()),known5000=int((g.valid&g.known5000).sum()),known500=int((g.valid&g.known500).sum()),family_all=int((g.valid&g.filmy_family).sum()),family_known5000=int((g.valid&g.known5000&g.filmy_family).sum()),hym_all=int((g.valid&g.genus.eq('Hymenophyllum')).sum()),unknown_accuracy=int((g.valid&g.coordinateUncertaintyInMeters.isna()).sum())))
    pd.DataFrame(d).to_csv(O/'source_coverage.csv',index=False)
    # Retain source-level evidence and sample provenance without raw coordinates.
    A.groupby(['source','datasetKey','basisOfRecord'],dropna=False).size().rename('records').reset_index().to_csv(O/'dataset_counts.csv',index=False)
    A[A.valid].groupby(['source','taxon','known5000','known500'],dropna=False).size().rename('records').reset_index().to_csv(O/'taxon_coverage.csv',index=False)
    return A[A.valid].drop_duplicates(['source','key']).copy()
def map_region(A,G):
    shape=gp.read_file('source/japan_ferns_shape_full.gpkg');b=shape.geometry.bounds
    x0,y0=b.minx.min(),b.miny.min();tf=Transformer.from_crs('EPSG:4326',shape.crs,always_xy=True)
    x,y=tf.transform(A.decimalLongitude.to_numpy(),A.decimalLatitude.to_numpy())
    A=A.copy();A['k']=r.grid_key(x,y,x0,y0)
    dx=(x-x0)%20000;dy=(y-y0)%20000
    # Conservative projected buffer; max local scale checked over Japan by 1.5 allowance.
    A['inside_uncertainty']=A.known5000 & (np.minimum.reduce([dx,20000-dx,dy,20000-dy])>1.5*A.coordinateUncertaintyInMeters)
    A['block']=A.k.map(G.set_index('k').block)
    return A[A.k.isin(G.k)].copy()
def regional_choices(A,G,T,J):
    # Same 20km full-community interpretation as atlas. At least 5 distinct
    # taxon/site observations and 2 species per cell, same block effort matched.
    # Deduplicate exact coordinate/event representations first; no pseudo-absence.
    A=A.sort_values('key').drop_duplicates(['taxon','decimalLatitude','decimalLongitude','year'])
    effort=A.groupby('k').agg(records=('key','size'),species=('taxon','nunique'))
    pos=A[['taxon','k']].drop_duplicates()
    good=effort[(effort.records>=5)&(effort.species>=2)].index
    idx={k:i for i,k in enumerate(G.k)};blk=G.set_index('k').block
    rng=np.random.default_rng(43);I=[];K=[]
    for j in np.unique(J):
        t=T.index[j];present=set(pos.loc[pos.taxon.eq(t),'k'])
        for k in sorted(present&set(good)):
            e=effort.loc[k,'records'];p=[x for x in good if x not in present and blk[x]==blk[k] and .25<=effort.loc[x,'records']/e<=4]
            if len(p)>=3:I.append([idx[k],*[idx[x] for x in rng.choice(p,3,replace=False)]]);K.append(j)
    return np.array(I,int).reshape(-1,4),np.array(K,int)
def main():
    F=make_features();G=F['combined'];T=pd.read_csv('prep/traits.csv',index_col=0);q=np.load('prep/choices.npz');I,J=q['I'],q['J']
    A=map_region(acquire(),G);D=geometry();old=set(T.index[np.unique(J)])
    A['matched']=A.taxon.isin(old)
    A['i']=np.floor((46-A.decimalLatitude)/.005).astype(int);A['j']=np.floor((A.decimalLongitude-122)/.005).astype(int)
    M=A[A.known500].merge(D[['i','j','pixel','site','stratum','z']],on=['i','j'],how='inner',validate='m:1')
    M=M.sort_values('key').drop_duplicates(['source','taxon','pixel','year'])
    report=[];results=[];details=[]
    for tag,a in A.groupby('source'):
        # Primary independent historical source is common vegetation survey;
        # rare survey is separately scored, not treated as exhaustive background.
        a=a[a.inside_uncertainty]
        m=M[M.source.eq(tag)&M.year.notna()].copy()
        u,v=regional_choices(a,G,T,J)
        blocks=G.block.to_numpy()[u[:,0]] if len(u) else []
        h=sc.labels(T,v) if len(v) else np.array([],str)
        stat=dict(source=tag,regional_records=len(a),regional_taxa=a.taxon.nunique(),regional_grids=a.k.nunique(),regional_blocks=a.block.nunique(),family_records=int(a.filmy_family.sum()),hym_records=int(a.genus.eq('Hymenophyllum').sum()),regional_sets=len(u),regional_set_blocks=len(set(blocks)),regional_family_sets=int(np.isin(h,list(FAMILY)).sum()),regional_hym_sets=int((h=='Hymenophyllum').sum()),mountain_records_500m=len(m),mountain_family_500m=int(m.filmy_family.sum()),mountain_hym_500m=int(m.genus.eq('Hymenophyllum').sum()))
        if len(set(blocks))>=3:
            scores,detail=sc.transfer(F,T,I,J,u,v)
            results.extend(dict(source=tag,**x) for x in scores);details.extend(dict(source=tag,**x) for x in detail)
        # Survey rare species data not an unbiased target-group background.
        if tag!='vegetation_rare' and len(m):
            P=m[['pixel','taxon','year','key','coordinateUncertaintyInMeters','matched']].rename(columns={'matched':'in_atlas_panel'})
            Ds=D[D.pixel.isin(P.pixel)].drop(columns=['i','j']).copy()
            a1,b1,c1=sc.local(P,Ds,T)
            stat.update(c1);results.extend(dict(source=tag,**x) for x in a1);details.extend(dict(source=tag,**x) for x in b1)
        report.append(stat);print(stat,flush=True)
    pd.DataFrame(report).to_csv(O/'analysis_coverage.csv',index=False)
    R=pd.DataFrame(results)
    if len(R):
        R.loc[R.blocks<3,['lo','hi','shuffle_lo','shuffle_hi']]=np.nan
    R.to_csv(O/'scores.csv',index=False);pd.DataFrame(details).to_csv(O/'hymenophyllum_species_scores.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(product_modified=False,source_doi=['10.15468/nuj587','10.15468/7qtsc9','10.6084/m9.figshare.16655263.v2'],limits='Vegetation survey separate source, 1957–88, regional ecological comparison to long-term climatology, not contemporaneous fog or temporal independence; earlier human observations distinct record type, overlap with atlas not proven absent; recent observations and specimens after atlas date; regional uses full atlas cells with known coordinate uncertainty <=5km and buffered within grid; local center on mountain raster <=500m uncertainty; target-group background not absences; rare survey separately descriptive, no calibration.'),indent=2))
if __name__=='__main__':main()
