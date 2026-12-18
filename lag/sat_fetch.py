import numpy as np,pandas as pd,requests,sys,time,concurrent.futures as cf
from pathlib import Path
from numcodecs import blosc
blosc.set_nthreads(1)
names=['skin_temperature','2m_temperature','2m_dewpoint_temperature','mean_surface_net_long_wave_radiation_flux','volumetric_soil_water_layer_1']
url='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
times=sorted(pd.to_datetime(pd.read_csv('lag/wind.csv').utc.unique()))[int(sys.argv[1])::12]
def get(arg):
 t,n=arg;idx=int((t-pd.Timestamp('1900-01-01'))/pd.Timedelta('1h'))
 for i in range(4):
  try:
   if n in names[:3]:idx=int((t-pd.Timestamp('1900-01-01'))/pd.Timedelta('1h'))-3
   r=requests.get(url+f'{n}/{idx}.0.0',timeout=45);r.raise_for_status()
   x=np.frombuffer(blosc.decompress(r.content),'<f4').reshape(721,1440)[258:271,480:490].copy()
   assert np.isfinite(x).any();return x
  except Exception as e:
   if i==3:raise
   time.sleep(2**i)
with cf.ThreadPoolExecutor(7) as ex:
 a=np.stack(list(ex.map(get,[(t,n) for t in times for n in names]))).reshape(len(times),len(names),13,10)
Path('antecedent').mkdir(exist_ok=True)
np.savez_compressed('antecedent/'+sys.argv[1]+'.npz',v=a,names=names,times=[str(t) for t in times])
