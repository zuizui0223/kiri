from fusion_fetch import S,R,dt,np,Path,subprocess,concurrent
from numcodecs import blosc
import hashlib
blosc.set_nthreads(1)
root='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1/'
times=[dt.datetime(2016,m,d,h) for d in (3,10,17,27) for m in range(1,13) for h in (3,15)]
folder=Path('columns16')
folder.mkdir(exist_ok=True)
def get(job):
 t,v,l=job
 key=int((t-dt.datetime(1900,1,1)).total_seconds()/3600)
 filename=f'{key}.{l}.0.0'
 p=folder/(v+filename+'.npz')
 if p.exists():return
 tmp=p.with_suffix('.tmp')
 subprocess.run(['curl','-fsSL','--retry','2','--max-time','90',root+v+'/'+filename,'-o',str(tmp)],check=True)
 buf=tmp.read_bytes()
 a=np.frombuffer(blosc.decompress(buf),'<f4').reshape(18,721,1440)
 col=a[:11 if l==7 else 18,198:243,515:572].copy()
 assert np.isfinite(col).all()
 np.savez_compressed(p,x=col,sha=hashlib.sha256(buf).hexdigest())
 tmp.unlink()
 return p
if __name__=='__main__':
 jobs=[(t,v,l) for l in (7,6) for t in times for v in ('fraction_of_cloud_cover','geopotential')]
 with concurrent.futures.ThreadPoolExecutor(7) as pool:
    fs=[pool.submit(get,j) for j in jobs]
    for i,f in enumerate(fs):
        try:f.result()
        except Exception as e:print(jobs[i],e,flush=True)
        if i%12==11:print(i+1,flush=True)
