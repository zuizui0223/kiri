from mtn_pairs import *
from numcodecs import blosc
blosc.set_nthreads(1)
root='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
folder=Path('mtn_era');folder.mkdir(exist_ok=True)
fields=['cloud_base_height','100m_u_component_of_wind','100m_v_component_of_wind','low_cloud_cover','2m_temperature','2m_dewpoint_temperature']
def get(job):
 T,key=job
 k=int((T-dt.datetime(1900,1,1)).total_seconds()/3600)
 p=folder/f'{T:%Y%m%d%H}_{key}.npy'
 if not p.exists():
    raw=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','55',root+key+f'/{k}.0.0'])
    z=np.frombuffer(blosc.decompress(raw),'<f4').reshape(721,1440)
    np.save(p,z[195:246,510:580].copy())
 return np.load(p)
def one(job):
 try:get(job)
 except Exception as e:print(job,e,flush=True)
if __name__=='__main__':
 jobs=[(T,key) for T in sorted(set(map(stamp,N))) for key in fields]
 with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(one,jobs))
