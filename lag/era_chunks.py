import pandas as pd,numpy as np,sys,fsspec,traceback,time
from omfiles import OmFileReader
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
s=pd.read_csv('lag/inv_features.csv',dtype={'STATION':str})
out=Path('pieces');out.mkdir(exist_ok=True)
var=sys.argv[1]
url='s3://openmeteo/data/copernicus_era5/'+var+'/chunk_'
def reader(n):
 return OmFileReader(fsspec.open(url+str(n)+'.om',mode='rb',anon=True,default_block_size=65536,client_kwargs={'region_name':'us-west-2'}))
with open(out/(var+'.txt'),'w') as log:
 try:
  with reader(940) as r:
   print(r.shape,r.chunks,file=log,flush=True)
   N=r.shape[-1]
  start=int(pd.Timestamp('2023-01-01').timestamp()/3600)
  end=start+8760+8784
  assert start//N>=904 and end//N<=990
  def chunk(n):
   for trial in range(3):
    try:
     with reader(n) as r:
      data={}
      for row in s.itertuples():
       if row.year==2023 and n*N>=start+8760:continue
       if row.year==2024 and (n+1)*N<=start+8760:continue
       i=int(round((row.lat+90)*4));j=int(round((row.lon+180)*4))
       idx=(i,j,slice(None)) if len(r.shape)==3 else (i*1440+j,slice(None))
       data[row.STATION]=np.asarray(r.read_array(idx)).ravel()
      np.savez_compressed(out/f'{var}_{n}.npz',**data)
      print(n,len(data),file=log,flush=True)
      return
    except Exception:
     if trial==2:raise
     time.sleep(2)
  with ThreadPoolExecutor(5) as pool:list(pool.map(chunk,range(start//N,(end-1)//N+1)))
 except Exception:
  traceback.print_exc(file=log);raise
