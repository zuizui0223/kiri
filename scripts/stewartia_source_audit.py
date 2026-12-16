"""Run in a private empty directory with Python 3.10+, curl and shapely 2.
Cache includes coordinates. Publish only the aggregate output.
"""
import csv, hashlib, io, json, subprocess, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
from shapely.geometry import shape, Point

def fetch(name, url, digest=None):
    p = Path(name)
    if not p.exists():
        subprocess.run(['curl','-fsSL','--retry','3',url,'-o',name+'.tmp'],check=True)
        Path(name+'.tmp').rename(p)
    if digest and hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError('Source version changed: '+name)
    return p

archive = fetch('forest.zip','https://gbif.jp/ipt/archive.do?r=nies_jpforests',
 '87cef9f76901e26b194b619586ac9028495ed11d91abdab55dde687c5b0d7377')
coast = fetch('land','https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson',
 '239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255')
jp = shape(next(f['geometry'] for f in json.loads(coast.read_bytes())['features']
                if f['properties']['ADM0_A3']=='JPN'))
islands = {k:next(g for g in jp.geoms if g.contains(Point(x,y)))
           for k,x,y in [('Kyushu',130.9,32.7),('Yakushima',130.51,30.34)]}
def region(x,y):
    return next((k for k,g in islands.items() if g.covers(Point(float(x),float(y)))),'other')

taxa = {5528315:'pseudocamellia',5528333:'monadelpha',5528305:'serrata'}
z = zipfile.ZipFile(archive)
def table(name):
    return csv.DictReader(io.TextIOWrapper(z.open(name+'.txt'), encoding='utf-8-sig'),delimiter='\t')
events = {e['eventID']:e for e in table('event')}
plots, counts, flagged = defaultdict(set),Counter(),Counter()
areas = {}
for o in table('occurrence'):
    e = events[o['eventID']]
    dates = e['eventDate'].split('/')
    if not (1991 <= int(dates[0][:4]) <= int(dates[-1][:4]) <= 2020): continue
    if o['occurrenceStatus']!='present': continue
    p = e['locationID']
    r = region(e['decimalLongitude'], e['decimalLatitude']) if p not in plots else areas[p]
    areas[p] = r
    plots[p].add(o['scientificName'])
    if o['genus'] in ('Stewartia','Stuartia'):
        sp = o['scientificName'].split()[1]
        assert sp in taxa.values()
        counts[sp]+=1
        if o["occurrenceRemarks"] or not o["organismID"]: flagged[p,sp]+=1
def code(p):
    return ''.join(str(int('Stewartia '+sp in plots[p])) for sp in taxa.values())
print('NIES plots, any detection within period')
for r in ['JP',*islands]:
    c=Counter(code(p) for p in plots if r=='JP' or areas[p]==r)
    print(r,sum(c.values()),{' '.join(b):c[''.join(b)] for b in product('01',repeat=3)})
for p in sorted(plots):
    if code(p)!='000' or areas[p]!='other': print(p,areas[p],code(p))
print("occurrences",dict(counts),"flagged",dict(flagged))
print('GBIF species region rows distinctXY dated1991_2020 knownUncertainty le1km datedAndLe1km')
for key,sp in taxa.items():
    base=f'https://api.gbif.org/v1/occurrence/search?taxon_key={key}&country=JP&basis_of_record=PRESERVED_SPECIMEN&has_coordinate=true&limit=300&offset='
    rows=[]
    while True:
        n=len(rows)
        page=json.loads(fetch(f'{key}-{n}.json',base+str(n)).read_bytes())
        assert n==page['offset']
        rows.extend(page['results'])
        if page['endOfRecords']: break
        assert len(rows)>n
    assert len(rows)==page['count']==len({x['key'] for x in rows})
    groups=defaultdict(list)
    for x in rows:
        assert x['speciesKey']==key and x['basisOfRecord']=='PRESERVED_SPECIMEN'
        xy=x['decimalLongitude'],x['decimalLatitude']
        groups[region(*xy)].append(x)
    for r in ['JP',*islands]:
        a=rows if r=='JP' else groups[r]
        dated={x['key'] for x in a if 1991<=(x.get('year') or 0)<=2020}
        known={x['key'] for x in a if (x.get('coordinateUncertaintyInMeters') or 0)>0}
        good={x['key'] for x in a if x['key'] in known and x['coordinateUncertaintyInMeters']<=1000}
        print(sp,r,len(a),len({(x['decimalLongitude'],x['decimalLatitude']) for x in a}),
              len(dated),len(known),len(good),len(dated&good))
