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

import numpy as np
D=pd.read_csv('precision/points.csv')
def collect(tax,target,rank):
 root='https://api.inaturalist.org/v1/'
 anc=get(root+'taxa/'+str(target))['results'][0]['ancestors']
 print(tax,[(x['name'],x['rank']) for x in anc])
 key=next(x['id'] for x in anc if x['rank']==rank)
 d=D[(D.pair==tax)&(D.g==1)]
 # Merge nearby parent cells, retrieving just the bounded neighbourhoods of cases.
 d=d.assign(i=np.floor((46-d.lat)*200).astype(int),j=np.floor((d.lon-122)*200).astype(int))
 n=0
 for _,h in d.groupby([d.i//60,d.j//60]):
  par=dict(taxon_id=key,place_id=6737,geo='true',quality_grade='research,needs_id',captive='false',per_page=200,order_by='id',order='asc',
           swlat=46-(int(h.i.max())+1)/200-.00001,nelat=46-int(h.i.min())/200+.00001,
           swlng=122+int(h.j.min())/200-.00001,nelng=122+(int(h.j.max())+1)/200+.00001)
  while True:
   z=get(root+'observations',**par)
   for x in z['results']:
    u=x.get('positional_accuracy')
    if not u or not 0<u<=100 or x.get('obscured') or x.get('geoprivacy') in ('obscured','private') or not x.get('location'):continue
    t=x['taxon']
    if target in t['ancestor_ids']+[t['id']] or t['rank_level']> (30 if tax=='fern' else 20):continue
    lat,lon=map(float,x['location'].split(','))
    R.append(dict(key='i'+str(x['id']),pair=tax,g=0,lat=lat,lon=lon,unc=u,dataset='50c9509d-22c7-4a22-a47d-8c48425ef4a7',source='iNat',basis=x['quality_grade']))
   n+=len(z['results'])
   if len(z['results'])<200:break
   par['id_above']=z['results'][-1]['id']
 return n
for tax,target,rank in [('lichen',67747,'family'),('fern',60444,'class')]:
 start=len(R);status='ok';n=None
 try:n=collect(tax,target,rank)
 except Exception as e:
  status=type(e).__name__;print(status,str(e)[:70])
 audit.append(dict(query='iNat local '+tax,found=n,kept=len(R)-start,status=status))
 print(audit[-1])
pd.concat([pd.read_csv('precision/audit.csv'),pd.DataFrame(audit)]).to_csv('precision/audit.csv',index=False)
pd.concat([D,pd.DataFrame(R)]).drop_duplicates('key').to_csv('precision/points.csv',index=False)
