from seq_weather import *
from numcodecs import blosc
blosc.set_nthreads(1)
folder=Path('moe_era');folder.mkdir(exist_ok=True)
root='https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr/'
def first(y):return (dt.date(y,5,27)-dt.date(1959,1,1)).days*4
jobs=[(k,v) for y in years[::-1] for k in range(first(y)//8,(first(y)+387)//8+1) for v in ['temperature','specific_humidity']]
def get(job):
 k,v=job
 p=folder/f'{k}{v[0]}.npy'
 if p.exists():return
 raw=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','60',root+v+f'/{k}.0.0.0'])
 a=np.frombuffer(blosc.decompress(raw),'<f4').reshape(8,13,240,121)
 sub=a[:,9:,84:98,78:90].copy()
 assert np.isfinite(sub).all()
 np.save(p,sub)
def run(job):
 try:get(job)
 except Exception as e:print(job,e,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(run,jobs))
