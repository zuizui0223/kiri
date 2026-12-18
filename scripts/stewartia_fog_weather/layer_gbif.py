from layer_fetch import *
import json
from inputs_weather import fetch
taxa={'pseudocamellia':5528315,'monadelpha':5528333,'serrata':5528305}
def records(k):
 rows=[]
 while True:
    p=Path(f'gbif_{k}_{len(rows)}.json')
    if not p.exists():
        u=f'https://api.gbif.org/v1/occurrence/search?taxon_key={k}&limit=300&offset={len(rows)}'
        subprocess.run(['curl','-fsSL','--retry','2',u,'-o',str(p)],check=True)
    d=json.load(p.open());rows+=d['results']
    if d['endOfRecords']:break
 assert len(rows)==len(set(r['key'] for r in rows))==d['count']
 return rows
def coord(r):
 if r.get('countryCode')!='JP' or 'decimalLatitude' not in r or 'decimalLongitude' not in r:return
 x,y=r['decimalLongitude'],r['decimalLatitude']
 return ((int(x*80)+.5)/80,(int(y*120)+.5)/120)
def tile(x,y):return f'N{int(y):02}_00_E{int(x):03}'
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(records,taxa.values()))
    for t,rr in zip(taxa,rows):print(t,len(rr),sum(r.get('countryCode')=='JP' for r in rr),sum(bool(coord(r)) for r in rr),flush=True)
    xy=set(coord(r) for rr in rows for r in rr if coord(r))
    ts=sorted(set(tile(*k) for k in xy))
    print(len(xy),len(ts),flush=True)
    list(pool.map(fetch,ts))
