"""Systematically spaced GBIF pages from the accessible search window, a sensitivity sample."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts import japan_cached as jc
from scripts import japan_forest as jf

def sample(name):
    m=jf.get('https://api.gbif.org/v1/species/match',params={'name':name,'kingdom':'Plantae'}).json()
    print(name,m.get('scientificName'),m.get('matchType'),m.get('usageKey'),flush=True)
    if m.get('matchType')!='EXACT' or m.get('rank')!='SPECIES': return None,None
    key=m['usageKey']
    url='https://api.gbif.org/v1/occurrence/search'
    def page(off):
        return jf.get(url,params=dict(taxonKey=key,country='JP',hasCoordinate='true',limit=300,offset=int(off))).json()
    a=page(0)
    print(name,'GBIF',a['count'],flush=True)
    offsets=np.unique(np.linspace(0,min(332,max(0,(a['count']-1)//300)),12).round().astype(int))*300
    rows=[]
    for off in offsets:
        data=a if not off else page(off)
        for x in data['results']:
            if key not in (x.get('speciesKey'),x.get('taxonKey'),x.get('acceptedTaxonKey')): continue
            if x.get('occurrenceStatus') not in ('PRESENT','DETECTED') or x.get('basisOfRecord') in ('LIVING_SPECIMEN','FOSSIL_SPECIMEN'): continue
            if jf.sc.BAD_ISSUES.intersection(x.get('issues',[])) or (x.get('establishmentMeans') or '').upper() in ('MANAGED','INTRODUCED','INVASIVE','NATURALISED','CULTIVATED'): continue
            rows.append(dict(key=x['key'],species=name,lat=x['decimalLatitude'],lon=x['decimalLongitude'],unc=x.get('coordinateUncertaintyInMeters'),dataset=x.get('datasetKey')))
        print(name,int(off),len(rows),flush=True)
    return dict(key=key,total=a['count'],offsets=offsets.tolist()),pd.DataFrame(rows)

def records():
    parts=[pd.read_csv('data/points.csv')]
    keys={}
    with ThreadPoolExecutor(3) as pool:
        for name,(meta,d) in zip(jf.CONTROLS,pool.map(sample,jf.CONTROLS)):
            if meta:
                keys[name]=meta
                parts.append(d)
    p=pd.concat(parts,ignore_index=True).drop_duplicates('key')
    p.to_csv('pool.csv',index=False)
    return p,keys

if __name__=='__main__':
    jf.records=records
    jc.main()
