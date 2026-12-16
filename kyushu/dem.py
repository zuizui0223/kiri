import requests,concurrent.futures,time
def fetch(x):
 n=f'Copernicus_DSM_COG_30_N{x//1000:02d}_00_E{x%1000:03d}_00_DEM'
 for i in range(4):
  r=requests.get(f'https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif',timeout=60)
  if r.ok and r.content[:2] in (b'II',b'MM'):
   open(n+'.tif','wb').write(r.content);print(n,flush=True);return
  if r.status_code==404:print('missing',n);return
  time.sleep(2)
 r.raise_for_status()
with concurrent.futures.ThreadPoolExecutor(3) as p:list(p.map(fetch,[i*1000+j for i in range(30,34) for j in range(129,132)]))
