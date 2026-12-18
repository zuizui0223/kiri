from paired_goes import *
from numcodecs import blosc
import numpy as np,hashlib
blosc.set_nthreads(1)
base='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
def one(slot):
 t=pd.Timestamp(slot)
 f=Path('thermal/skin'+t.strftime('%Y%j%H')+'.npz')
 if f.exists():return
 k=int((t-pd.Timestamp('1900-01-01',tz='UTC')).total_seconds()/3600)
 key=f'skin_temperature/{k}.0.0'
 d=df[df.slot==slot]
 u=(90-d.lat.values)*4;v=(360+d.lon.values)*4
 i=u.astype(int);j=v.astype(int)
 for trial in range(3):
    try:
        b=get(base+key,65)
        z=np.frombuffer(blosc.decompress(b),'<f4').reshape(721,1440)
        val=sum(z[i+a,j+c]*(1-abs(u-i-a))*(1-abs(v-j-c)) for a in [0,1] for c in [0,1])
        assert np.all((val>200)&(val<340)),val
        np.savez(f,s=d.STATION.to_numpy(str),v=val,key=key,sha=hashlib.sha256(b).hexdigest())
        return
    except Exception as e:
        if trial==2:print(slot,e,flush=True)
if __name__=='__main__':
 Path('thermal').mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(3) as pool:list(pool.map(one,df.slot.unique()))
