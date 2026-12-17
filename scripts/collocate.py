import numpy as np,datetime as dt,sys,requests,concurrent.futures as cf,numcodecs.blosc as bl,os,time
import ahi
bl.set_nthreads(1)
os.makedirs('matched',exist_ok=True)
ahi.slices=ahi.slices[1:]
def sat(t):
 key=t.strftime('AHI-L2-FLDK-Clouds/%Y/%m/%d/%H00/')
 r=ahi.session().get(ahi.base,params={'list-type':'2','prefix':key},timeout=30);r.raise_for_status()
 for v in ahi.ET.fromstring(r.content).findall('{*}Contents'):
  k=v.findtext('{*}Key')
  if 'AHI-CHGT_' in k:
   p=ahi.product((k,int(v.findtext('{*}Size'))))
   np.savez_compressed(t.strftime('matched/S%Y%m%d%H.npz'),key=k,**p);return
 print('no scene',t,flush=True)
ids=np.array([y*1440+x for y in range(450,463) for x in range(481,489)])
def chunk(v):
 t,k,j=v
 idx=(t-dt.datetime(1900,1,1))//dt.timedelta(hours=1)
 url='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1/'+['geopotential','fraction_of_cloud_cover'][j]+f'/{idx}.{k}.0.0'
 for i in range(3):
  try:
   r=requests.get(url,timeout=45);r.raise_for_status()
   return np.frombuffer(bl.decompress(r.content),'<f4').reshape(18,721,1440)[:,720-ids//1440,ids%1440]
  except Exception:
   if i==2:raise
   time.sleep(1)
def era(t):
 with cf.ThreadPoolExecutor(6) as ex:
  v=np.stack(list(ex.map(chunk,[(t,k,j) for j in range(2) for k in [5,6,7]]))).reshape(2,54,-1)[:,:47]
 np.savez_compressed(t.strftime('matched/E%Y%m%d%H.npz'),ids=ids,v=v)
def safe(f,t):
 try:f(t)
 except Exception as e:print('failed',f.__name__,t,repr(e),flush=True)
m=int(sys.argv[1])
dates=[dt.datetime(2025,m,d,h) for d in [3,21,27] for h in [0,1,3,6,9]]
hist=[dt.datetime(y,m,1+(y*11+m*7)%27,h)-dt.timedelta(hours=8) for y in range(1991,1998) for h in [5,8,11,14,17,20]]
with cf.ThreadPoolExecutor(5) as ex:
 for t in dates:ex.submit(safe,sat,t)
 for t in dates+hist:safe(era,t)
