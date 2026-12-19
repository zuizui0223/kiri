import pandas as pd,numpy as np,subprocess,concurrent.futures as cf,time
from pathlib import Path
from numcodecs import blosc
blosc.set_nthreads(1)
root='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1/'
times=[pd.Timestamp(2024,m,day,h) for day,h in [(5,6),(19,12),(12,0),(26,18)] for m in range(1,13)]
def fetch(job):
 t,k,v=job
 idx=int((t-pd.Timestamp('1900-01-01'))/pd.Timedelta('1h'))
 f=Path(f'eu/{idx}_{k}_{v}.npy')
 if f.exists():return
 url=root+['geopotential','fraction_of_cloud_cover','temperature','u_component_of_wind','v_component_of_wind','specific_humidity'][v]+f'/{idx}.{k}.0.0'
 for j in range(3):
    try:
        b=subprocess.check_output(['curl','-fsSL','--max-time','110',url])
        a=np.frombuffer(blosc.decompress(b),'<f4').reshape(18,721,1440)
        np.save(f,a[:,144:189,12:97].copy())
        return
    except Exception as e:
        if j==2:print(e,flush=True)
        time.sleep(5)
if __name__=='__main__':
 Path('eu').mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(12) as pool:list(pool.map(fetch,[(t,k,v) for t in times for k in [7,6,5] for v in [2,3,4,5] if k!=5 or v==2]))
