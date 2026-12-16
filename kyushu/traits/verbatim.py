import requests,time,hashlib,csv,gzip,collections
from concurrent.futures import ThreadPoolExecutor
wanted=set(open('kyushu/traits/focus.sha256').read().split())
with gzip.open('names.csv.gz','rt') as f:
 keys=[r['key'] for r in csv.DictReader(f) if hashlib.sha256(r['key'].encode()).hexdigest() in wanted]
assert len(keys)==len(wanted)
def get(k):
 for i in range(4):
  try:
   r=requests.get('https://api.gbif.org/v1/occurrence/'+k+'/verbatim',timeout=30)
   r.raise_for_status()
   return next((v for p,v in r.json().items() if p.split('/')[-1]=='scientificName'),'no field')
  except Exception:
   time.sleep(2)
 return 'unavailable'
with ThreadPoolExecutor(3) as pool:
 out=collections.Counter(pool.map(get,keys))
with open('verbatim.csv','w') as f:
 w=csv.writer(f);w.writerow(['verbatim_name','count']);w.writerows(out.items())
print(out)
