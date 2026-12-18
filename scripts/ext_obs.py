import pandas as pd, numpy as np, io, json
from concurrent.futures import ThreadPoolExecutor
from scripts import global_visibility as gv,ground_core as core
h=pd.read_csv(io.BytesIO(gv.get(gv.session(),gv.HISTORY).content),dtype=str)
h['id']=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
for k in ['LAT','LON','BEGIN','END']:h[k]=pd.to_numeric(h[k],errors='coerce')
h=h[(h.CTRY=='US')&(h.BEGIN<=20241231)&(h.END>=20230101)&h.ICAO.fillna('').str.startswith('K')].drop_duplicates('id')
h['rank']=h.id.map(gv.rank)
targets={'Ozark':(35,38,-94.6,-91),'Colorado':(37,41,-108.5,-104.85),'NorthRockies':(44,48.8,-116,-111),'Cascades':(42,48.8,-123.1,-120.35)}
ts=[t.tz_localize('UTC') for t in core.slots([2023,2024]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
sites=[]
for region,(s,n,w,e) in targets.items():
    ids=h[h.LAT.between(s,n)&h.LON.between(w,e)].sort_values('rank').head(36)
    sites.extend([(i,region) for i in ids.id])
    print(region,len(ids),flush=True)
def read(job):
    i,r=job
    try:
        d,_=gv.process((f'{gv.YEAR}/{i}.csv',r))
        d=d[d.slot.isin(ts)]
        if len(d)==0:return
        return d[['STATION','slot','LATITUDE','LONGITUDE','ELEVATION','sampling_stratum','fog','visibility_m']]
    except Exception as ex:print(i,gv.YEAR,repr(ex),flush=True)
parts=[]
for y in [2023,2024]:
    gv.YEAR=y
    with ThreadPoolExecutor(8) as pool:
        parts.extend([x for x in pool.map(read,sites) if x is not None])
d=pd.concat(parts,ignore_index=True)
d['year']=d.slot.dt.year
p=d.groupby(['STATION','year','sampling_stratum'],as_index=False).agg(lat=('LATITUDE','median'),lon=('LONGITUDE','median'),z=('ELEVATION','median')).rename(columns={'sampling_stratum':'region'})
p=p[p.z.between(0,3500)].reset_index(drop=True)
assert not set(p.STATION)&set(json.load(open('docs/external/locked.json'))['stations'])
p.to_csv('sites.csv',index=False)
d.to_csv('observations.csv',index=False)
print(p.groupby('region').STATION.nunique(),flush=True)
