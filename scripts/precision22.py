"""Public Japan records only. Archive no identifiers of observers."""
import requests,time,pandas as pd
from pathlib import Path
from fog_taxa import keep,BASE
from collections import Counter
R=[];audit=[]
def get(url,**p):
 for k in range(5):
  time.sleep(1.12 if 'inaturalist' in url else .45)
  try:
   r=requests.get(url,params=p,timeout=50,headers={'User-Agent':'KiriHabitat/2.2 github.com/zuizui0223/kiri'})
   if r.status_code==429:
    time.sleep(int(r.headers.get('Retry-After') or 30));continue
   if r.status_code<500:r.raise_for_status();return r.json()
  except requests.HTTPError:raise
  except requests.RequestException:pass
  time.sleep(3*(k+1))
 raise RuntimeError('retries exhausted')
def gb(key,tax):
 url='https://api.gbif.org/v1/occurrence/search'
 params=dict(**BASE,taxonKey=key,coordinateUncertaintyInMeters='0,100',limit=300,occurrenceStatus='PRESENT')
 offset=0
 while True:
  z=get(url,**params,offset=offset)
  if not offset:print('GBIF',key,z['count'])
  for x in z['results']:
   u=x.get('coordinateUncertaintyInMeters')
   if not u or not 0<u<=100 or not keep(x) or x.get('informationWithheld') or x.get('dataGeneralizations'):continue
   if key==7228684 and not x.get('familyKey') or key==8305 and not x.get('genusKey'):continue
   g=int(key in (2372,2605982) or x.get('familyKey')==2372 or x.get('genusKey')==2605982)
   R.append(dict(key=str(x['key']),pair=tax,g=g,lat=x['decimalLatitude'],lon=x['decimalLongitude'],unc=u,dataset=x.get('datasetKey'),source='GBIF',basis=x.get('basisOfRecord')))
  offset+=len(z['results'])
  if z['endOfRecords'] or not z['results']:break
  if offset>=99900:raise RuntimeError('offset ceiling')
 return z['count']
def ina(name,tax):
 root='https://api.inaturalist.org/v1/'
 taxa=get(root+'taxa',q=name,per_page=30)['results']
 key=next(x['id'] for x in taxa if x['name']==name and x['is_active'])
 par=dict(taxon_id=key,place_id=6737,geo='true',quality_grade='research,needs_id',captive='false',per_page=200,order_by='id',order='asc')
 # Check the country before accepting any results.
 place=get(root+'places/6737')['results'][0]
 print('place',place['name'])
 assert place['name']=='Japan'
 n=0
 while True:
  z=get(root+'observations',**par)
  if not n:print(name,key,z['total_results'])
  for x in z['results']:
   u=x.get('positional_accuracy')
   if not u or not 0<u<=100 or x.get('obscured') or x.get('geoprivacy') in ('obscured','private') or not x.get('location'):continue
   lat,lon=map(float,x['location'].split(','))
   if not (20<lat<46 and 122<lon<154):continue
   R.append(dict(key='i'+str(x['id']),pair=tax,g=1,lat=lat,lon=lon,unc=u,dataset='50c9509d-22c7-4a22-a47d-8c48425ef4a7',source='iNat',basis=x['quality_grade']))
  n+=len(z['results'])
  if len(z['results'])<200:break
  par['id_above']=z['results'][-1]['id']
 return n
for key,tax in [(2372,'fern'),(2605982,'lichen'),(8305,'lichen'),('Hymenophyllaceae','fern'),('Usnea','lichen'),(7228684,'fern')]:
 start=len(R);status='ok';n=None
 try:n=(gb if isinstance(key,int) else ina)(key,tax)
 except Exception as e:
  status=type(e).__name__;print(status,str(e)[:220])
 audit.append(dict(query=key,found=n,kept=len(R)-start,status=status))
 print(audit[-1])
Path('precision').mkdir(exist_ok=True)
pd.DataFrame(audit).to_csv('precision/audit.csv',index=False)
df=pd.DataFrame(R).drop_duplicates('key')
print(df.groupby(['pair','source','g']).size())
df.to_csv('precision/points.csv',index=False)
