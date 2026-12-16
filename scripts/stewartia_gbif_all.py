"""Python 3.10+, shapely 2, pyproj, curl. Use a private empty working directory."""
import json,subprocess,hashlib,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from shapely.geometry import Point,shape
from pyproj import Transformer
from math import floor
taxa={5528315:'pseudocamellia',5528333:'monadelpha',5528305:'serrata'}
def page(pair):
    k,n=pair
    path=Path(f'global{k}_{n}.json')
    if not path.exists():
        url=f'https://api.gbif.org/v1/occurrence/search?taxon_key={k}&limit=300&offset={n}'
        subprocess.run(['curl','-fsSL','--retry','4','--max-time','90',url,'-o',str(path)+'.tmp'],check=True)
        Path(str(path)+'.tmp').rename(path)
    d=json.loads(path.read_bytes())
    assert d['offset']==n and d['limit']==300
    return d
with ThreadPoolExecutor(6) as pool:
    sizes={k:p['count'] for k,p in zip(taxa,pool.map(page,[(k,0) for k in taxa]))}
    pages=list(pool.map(page,[(k,i) for k in taxa for i in range(0,sizes[k],300)]))
rows=[x for p in pages for x in p['results']]
assert len(rows)==len({x['key'] for x in rows})==sum(sizes.values())
assert Counter(x['speciesKey'] for x in rows)==sizes
print(sizes)
def fetch(name, url, digest=None):
    p = Path(name)
    if not p.exists():
        subprocess.run(['curl','-fsSL','--retry','3',url,'-o',name+'.tmp'],check=True)
        Path(name+'.tmp').rename(p)
    if digest and hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError('Source version changed: '+name)
    return p

coast = fetch('land','https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson',
 '239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255')
jp = shape(next(f['geometry'] for f in json.loads(coast.read_bytes())['features']
                if f['properties']['ADM0_A3']=='JPN'))
islands = {k:next(g for g in jp.geoms if g.contains(Point(x,y)))
           for k,x,y in [('Kyushu',130.9,32.7),('Yakushima',130.51,30.34)]}
def region(x,y):
    return next((k for k,g in islands.items() if g.covers(Point(float(x),float(y)))),'other')
proj=Transformer.from_crs(4326,6933,always_xy=True)
for x in rows:
    if x.get('decimalLongitude') is not None and x.get('decimalLatitude') is not None:
        xy=x['decimalLongitude'],x['decimalLatitude']
        x['area']=region(*xy)
        x['xy']=proj.transform(*xy)
    else: x['area']='unlocated'
jpdata=[x for x in rows if x.get('countryCode')=='JP']
def good(x):
    return (x.get('occurrenceStatus') in {'PRESENT','DETECTED'} and x['basisOfRecord'] not in {'LIVING_SPECIMEN','FOSSIL_SPECIMEN'} and 'xy' in x and
        not set(x.get('issues',[])).intersection({'ZERO_COORDINATE','COUNTRY_COORDINATE_MISMATCH','COORDINATE_INVALID','COORDINATE_OUT_OF_RANGE'}) and
        (x.get('establishmentMeans') or '').upper() not in {'MANAGED','INTRODUCED','INVASIVE','NATURALISED','CULTIVATED'})
def precise(x): return 0<(x.get('coordinateUncertaintyInMeters') or 0)<=1000
def period(x): return 1991<=(x.get('year') or 0)<=2020
def grid(x,k):return tuple(floor(v/(k*1000)) for v in x['xy'])
for area in ['global','Japan',*islands]:
    a=rows if area=='global' else jpdata if area=='Japan' else [x for x in jpdata if x['area']==area]
    for key,sp in taxa.items():
        b=[x for x in a if x['speciesKey']==key]
        c=[x for x in b if good(x)]
        print(area,sp,len(b),sum('xy' in x for x in b),len(c),len(set(x['xy'] for x in c)),sum(map(precise,c)),sum(precise(x) and period(x) for x in c),dict(Counter(x['basisOfRecord'] for x in b)))
    if area=='global':continue
    for mode,fn in [('all',good),('specimen',lambda x:good(x) and x['basisOfRecord']=='PRESERVED_SPECIMEN'),('10km',lambda x:good(x) and 0<(x.get('coordinateUncertaintyInMeters') or 0)<=10000),('1km',lambda x:good(x) and precise(x)),('period1km',lambda x:good(x) and precise(x) and period(x))]:
        for k in (25,50,100):
            s,t,u=[{grid(x,k) for x in a if x['speciesKey']==key and fn(x)} for key in taxa]
            print(area,mode,k,*map(len,[s,t,u,s&t,s&u,t&u,s&t&u]))
print('JP status',Counter(x.get('occurrenceStatus') for x in jpdata),Counter(x.get('establishmentMeans') for x in jpdata))
print('unique GBIF keys SHA256',hashlib.sha256('\n'.join(sorted(str(x['key']) for x in rows)).encode()).hexdigest())
with open('private_stewartia.csv','w',encoding='utf-8-sig') as f:
    fields='key datasetKey eventID license speciesKey species scientificName countryCode area basisOfRecord occurrenceStatus establishmentMeans eventDate year decimalLatitude decimalLongitude coordinateUncertaintyInMeters issues'.split()
    w=csv.DictWriter(f,fields,extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
for key in taxa:
    b=[x for x in jpdata if x['area']=='Kyushu' and x['speciesKey']==key and good(x)]
    print(taxa[key],Counter(x['datasetKey'] for x in b).most_common(3),Counter(x.get('institutionCode') for x in b).most_common(4))
survey='d1d4931c-ba3a-4ebe-9e64-0b544d0d3271'
for area in ['Japan','Kyushu','Yakushima']:
    a=[x for x in jpdata if area=='Japan' or x['area']==area]
    b=[x for x in a if x['datasetKey']==survey and x.get('eventID')]
    events=[{x['eventID'] for x in b if x['speciesKey']==key} for key in taxa]
    s,t,u=events
    print('survey',area,len(b),*map(len,[s,t,u,s&t,s&u,t&u,s&t&u,s|t|u]))
    for key in taxa:
        c=[x for x in a if x['speciesKey']==key and x['datasetKey']==survey]
        print(area,key,'survey rows',len(c),'eventIDs',sum(bool(x.get('eventID')) for x in c),'geo',sum('xy' in x for x in c),'uncertainty',Counter(x.get('coordinateUncertaintyInMeters') for x in c))
for area in ['Japan','Kyushu','Yakushima']:
    a=[x for x in jpdata if area=='Japan' or x['area']==area]
    for key in taxa:
        c=[x for x in a if x['speciesKey']==key and good(x) and 0<(x.get('coordinateUncertaintyInMeters') or 0)<=10000]
        print('10km',area,key,len(c),len({x['xy'] for x in c}),len({x['eventID'] for x in c if x['datasetKey']==survey}))
b=[x for x in jpdata if x['datasetKey']==survey]
print('survey events with inconsistent date or position',sum(len({(x.get('eventDate'),x.get('xy')) for x in b if x['eventID']==i})>1 for i in {x['eventID'] for x in b}))
