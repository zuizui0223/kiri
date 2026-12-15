import csv,io,os,sys,time,requests,json
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
s=requests.Session()
s.mount("https://",HTTPAdapter(max_retries=Retry(total=2,backoff_factor=.5,status_forcelist=[429,502,503,504])))
out=Path("evidence")
out.mkdir(exist_ok=True)
def get(url,**kw):
 r=s.get(url,timeout=35,params=kw)
 r.raise_for_status()
 return r
tiles=[(130,30),(138,38),(120,23),(9,47),(-85,10),(-17,28),(-157,20),(37,-4)]
def plants(x,y):
 base='https://api.gbif.org/v1/'
 for family in ['Hymenophyllaceae','Dryopteridaceae','Aspleniaceae','Polypodiaceae']:
  try:
   m=get(base+'species/match',name=family,rank='FAMILY').json()
   assert m['matchType']=='EXACT' and m['rank']=='FAMILY'
   for offset in range(0,3000,300):
    r=get(base+'occurrence/search',taxonKey=m['usageKey'],decimalLatitude=f'{y},{y+1}',decimalLongitude=f'{x},{x+1}',year='2011,2020',hasCoordinate='true',hasGeospatialIssue='false',limit=300,offset=offset)
    a=r.json()
    assert all(v.get('family')==family for v in a['results'])
    rows=[{k:v.get(k) for k in 'key datasetKey year decimalLatitude decimalLongitude family species coordinateUncertaintyInMeters basisOfRecord occurrenceStatus license'.split()} for v in a['results']]
    (out/f'{x}_{y}_{family}_{offset}.json').write_text(json.dumps([r.url,a['count'],rows]))
    if a['endOfRecords']: break
    time.sleep(.2)
  except Exception as e: print(family,e,flush=True)
def stations():
 r=get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv')
 for a in csv.DictReader(io.StringIO(r.text)):
  try: x,y=float(a['LON']),float(a['LAT'])
  except: continue
  if not any(i<=x<i+1 and j<=y<j+1 for i,j in tiles): continue
  sid=a['USAF']+a['WBAN']
  if not sid.isalnum(): continue
  (out/f'{sid}.json').write_text(json.dumps(a))
  for yr in [2011,2014,2017,2020]:
   if int(a['BEGIN'][:4])>yr or int(a['END'][:4])<yr: continue
   for url in [f'https://noaa-global-hourly-pds.s3.amazonaws.com/{yr}/{sid}.csv',f'https://www.ncei.noaa.gov/data/global-hourly/access/{yr}/{sid}.csv']:
    try:
     r=get(url)
     rows=csv.DictReader(io.StringIO(r.text))
     assert 'VIS' in rows.fieldnames
     with (out/f'{sid}_{yr}.csv').open('w') as f:
      w=csv.DictWriter(f,'STATION DATE LATITUDE LONGITUDE ELEVATION REPORT_TYPE VIS'.split(),extrasaction='ignore')
      w.writeheader()
      w.writerows(rows)
     print(url,flush=True)
     break
    except Exception as e: print(e,flush=True)
if sys.argv[1]=='stations': stations()
else:
 for x,y in tiles[int(sys.argv[1])::2]: plants(x,y)
