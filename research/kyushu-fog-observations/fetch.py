from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request,urllib.error,time,json,csv,hashlib
ROOT='https://noaa-global-hourly-pds.s3.amazonaws.com'
core=['47818099999','47821099999','47814099999','47824099999','47829099999']
icaos=['RJFF','RJFR','RJFO','RJFT','RJFU','RJFK','RJFM','RJFS','RJFG','RJFC','RJFY','RJFE','RJDT']
ids={k:None for k in icaos}
for row in csv.DictReader(open('stations.csv')):
 if row['ICAO'] in ids and row['CTRY'] in ('JA','JP') and row['END']>='20240101':
  sid=row['USAF']+row['WBAN']
  if ids[row['ICAO']] not in [None,sid]:raise ValueError(row['ICAO'])
  ids[row['ICAO']]=sid
print('missing ICAO', [k for k,v in ids.items() if not v],flush=True)
ids={k:v for k,v in ids.items() if v}
years={sid:[2008,2013,*range(2016,2025)] for sid in core}
for sid in ids.values():years[sid]=[2024]
def get(p):
 sid,yr=p; fn=Path('raw')/f'{yr}-{sid}.csv'; url=f'{ROOT}/{yr}/{sid}.csv'
 for i in range(3):
  try:
   if not fn.exists():
    with urllib.request.urlopen(url,timeout=15) as f:b=f.read()
    if not b.startswith(b'"STATION","DATE"'):raise ValueError('unexpected file')
    fn.write_bytes(b)
   x=fn.read_bytes()
   return dict(station=sid,year=yr,url=url,status='available',sha256=hashlib.sha256(x).hexdigest(),bytes=len(x))
  except urllib.error.HTTPError as e:
   if e.code in (403,404):return dict(station=sid,year=yr,url=url,status='not_available',http=e.code)
   if i==2:return dict(station=sid,year=yr,url=url,status='failed',http=e.code)
  except Exception as e:
   if i==2:return dict(station=sid,year=yr,url=url,status='failed',error=str(e))
  time.sleep(i+1)
with ThreadPoolExecutor(8) as ex: got=list(ex.map(get,[(s,y) for s,yrs in years.items() for y in yrs]))
Path('manifest.json').write_text(json.dumps(dict(airports=ids,core=core,input_files=got),indent=2))
from collections import Counter
print(Counter(m['status'] for m in got))
print([(m['station'],m['year'],m['status']) for m in got if m['status']!='available'])
