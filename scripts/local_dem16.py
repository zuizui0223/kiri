import requests,numpy as np,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
d=np.load('lay16/layers.npz')
keys=sorted(set(zip(45-d['i']//200,122+d['j']//200)))
Path('dem').mkdir(exist_ok=True)
def one(t):
 a,b=t
 n=f'Copernicus_DSM_COG_30_N{a:02d}_00_E{b:03d}_00_DEM'
 for i in range(4):
  try:
   r=requests.get(f'https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif',timeout=55)
   r.raise_for_status()
   Path(f'dem/{a}_{b}.tif').write_bytes(r.content)
   return 1
  except Exception as e:print(t,str(e)[:80]);time.sleep(i+1)
 return 0
k=keys[int(sys.argv[1])::4]
with ThreadPoolExecutor(4) as e: print(sum(e.map(one,k)),len(k))
