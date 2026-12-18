from ir_skin import *
base='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1/'
def grab(job):
 slot,field=job
 t=pd.Timestamp(slot)
 f=Path('thermal/'+field+t.strftime('%Y%j%H')+'.npz')
 if f.exists():return
 k=int((t-pd.Timestamp('1900-01-01',tz='UTC')).total_seconds()/3600)
 key=f'{field}/{k}.7.0.0'
 d=df[df.slot==slot]
 u=(90-d.lat.values)*4;v=(360+d.lon.values)*4
 i=u.astype(int);j=v.astype(int)
 b=get(base+key,140)
 z=np.frombuffer(blosc.decompress(b),'<f4').reshape(18,721,1440)[:11]
 val=sum(z[:,i+a,j+c]*(1-abs(u-i-a))*(1-abs(v-j-c)) for a in [0,1] for c in [0,1]).T[:,::-1]
 assert np.isfinite(val).all()
 np.savez(f,s=d.STATION.to_numpy(str),v=val,key=key,sha=hashlib.sha256(b).hexdigest())
 print(slot,field,len(b),flush=True)
def repeat(slot):
 for j in range(2):
    try:grab((slot,'temperature'));return
    except Exception as e:print(slot,e,flush=True);time.sleep(12)
if __name__=='__main__':
 Path('thermal').mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(5) as pool:list(pool.map(repeat,np.random.default_rng(2026).permutation(df.slot.unique())))
