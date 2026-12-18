from summer_obs import years,S,R,np,dt
import json,subprocess,concurrent.futures,time
from pathlib import Path
keys='temperature_2m,dew_point_2m,wind_speed_10m,cloud_cover_low,cloud_cover,shortwave_radiation,soil_temperature_0_to_7cm,soil_moisture_0_to_7cm,precipitation'
def get(job):
 y,i=job
 ss=S[i:i+8]
 p=Path(f'seq{y}_{i}.npz')
 if p.exists():return
 coords=lambda k:','.join(str(R[s][k]) for s in ss)
 url=f'https://archive-api.open-meteo.com/v1/archive?latitude={coords(1)}&longitude={coords(0)}&start_date={y}-05-27&end_date={y}-08-31&hourly={keys}&models=era5_seamless&wind_speed_unit=ms'
 for j in range(5):
    raw=subprocess.run(['curl','-sSL','--max-time','110',url],stdout=subprocess.PIPE).stdout
    try:
        a=json.loads(raw)
        if isinstance(a,dict) and 'limit exceeded' in a.get('reason',''):
            time.sleep(65);continue
        if isinstance(a,dict) and 'hourly' in a:a=[a]
        assert len(a)==len(ss)
        x={}
        for s,b in zip(ss,a):
            h=b['hourly']
            assert h['time'][0]==f'{y}-05-27T00:00' and abs(b['latitude']-R[s][1])<.6
            x[s]=np.array([h[k] for k in keys.split(',')],np.float32).T
        np.savez_compressed(p,**x)
        print(p,np.isnan(list(x.values())).sum(axis=(0,1)),flush=True)
        return
    except Exception as e:
        print(p,repr(e),raw[:120],flush=True);time.sleep(6*(j+1))
 raise RuntimeError(str(p))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(get,[(y,i) for y in years[::-1] for i in range(0,len(S),8)]))
