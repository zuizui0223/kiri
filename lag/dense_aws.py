import pandas as pd,numpy as np,sys,fsspec,traceback
from omfiles import OmFileReader
from pathlib import Path
s=pd.read_csv('lag/inv_features.csv',dtype={'STATION':str})
out=Path('aws');out.mkdir(exist_ok=True)
var=sys.argv[1]
with open(out/(var+'.txt'),'w') as log:
 try:
  for yr,b in s.groupby('year'):
   url=f's3://openmeteo/data/copernicus_era5/{var}/year_{yr}.om'
   backend=fsspec.open(url,mode='rb',anon=True,default_block_size=65536,client_kwargs={'region_name':'us-west-2'})
   with OmFileReader(backend) as r:
    print(url,r.shape,r.chunks,file=log,flush=True)
    data={}
    for row in b.itertuples():
     i=int(round((row.lat+90)*4));j=int(round((row.lon+180)*4))
     idx=(i,j,slice(None)) if len(r.shape)==3 else (i*1440+j,slice(None))
     v=np.asarray(r.read_array(idx)).ravel()
     assert len(v)==(8760 if yr==2023 else 8784)
     data[row.STATION]=v
    print(len(data),np.nanmean(v),file=log)
    np.savez_compressed(out/f'{var}{yr}.npz',**data)
 except Exception:
  traceback.print_exc(file=log);raise
