import numpy as np,datetime as dt,sys,requests,concurrent.futures as cf,numcodecs.blosc as bl,os,time

bl.set_nthreads(1)
os.makedirs('matched',exist_ok=True)

ids=np.array([y*1440+x for y in range(450,463) for x in range(481,489)])
def chunk(v):
 t,k,j=v
 idx=(t-dt.datetime(1900,1,1))//dt.timedelta(hours=1)
 url='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1/'+['temperature','specific_humidity','specific_rain_water_content','surface_pressure'][j]+f'/{idx}.{k}.0.0'
 if j==3:url=f'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/surface_pressure/{idx}.0.0'
 for i in range(3):
  try:
   r=requests.get(url,timeout=45);r.raise_for_status()
   return np.frombuffer(bl.decompress(r.content),'<f4').reshape(-1,721,1440)[:,720-ids//1440,ids%1440]
  except Exception:
   if i==2:raise
   time.sleep(1)
def era(t):
 with cf.ThreadPoolExecutor(6) as ex:
  v=np.stack(list(ex.map(chunk,[(t,k,j) for j in range(3) for k in [5,6,7]]))).reshape(3,54,-1)[:,:47]
 np.savez_compressed(t.strftime('matched/E%Y%m%d%H.npz'),ids=ids,v=v,ps=chunk((t,0,3)))
def safe(f,t):
 try:f(t)
 except Exception as e:print('failed',f.__name__,t,repr(e),flush=True)
m=int(sys.argv[1])
dates=[dt.datetime(2025,m,d,h) for d in [3,21,27] for h in [0,1,3,6,9]]
if m<=8:dates += [dt.datetime(2026,m,d,h)-dt.timedelta(hours=8) for d in [3,21,27] for h in [2,5,8,11,14,17,20,23]]
for t in dates:era(t)
