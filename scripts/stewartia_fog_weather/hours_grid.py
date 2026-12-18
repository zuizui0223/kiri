from hours_fetch import *
keys='temperature_2m,dew_point_2m,cloud_cover_low,wind_speed_100m,wind_direction_100m'
def grid(s):return tuple(round(q*4)/4 for q in R[s][:2])
def pull(job):
 y,i=job
 ss=sites[i:i+8]
 p=Path(f'hr{y}_{i}.npz')
 if p.exists():return
 coords=lambda k:','.join(str(grid(s)[k]) for s in ss)
 elev=",".join(["nan"]*len(ss))
 url=f'https://archive-api.open-meteo.com/v1/archive?latitude={coords(1)}&longitude={coords(0)}&start_date={y}-05-27&end_date={y}-08-31&hourly={keys}&models=era5&cell_selection=nearest&elevation={elev}&wind_speed_unit=ms'
 for j in range(4):
    raw=subprocess.run(['curl','-sSL','--max-time','100',url],stdout=subprocess.PIPE).stdout
    try:
        a=json.loads(raw)
        if isinstance(a,dict) and ('limit' in a.get('reason','') or 'concurrent' in a.get('reason','')):time.sleep(65);continue
        assert len(a)==len(ss)
        x={}
        for s,r in zip(ss,a):
            h=r['hourly']
            assert np.allclose(grid(s),[r['longitude'],r['latitude']],atol=.001)
            assert h['time'][0]==f'{y}-05-27T00:00'
            x[s]=np.array([h[k] for k in keys.split(',')],dtype='f').T
            assert x[s].shape==(2328,5) and np.isfinite(x[s]).all()
        np.savez_compressed(p,**x);print(p,flush=True);return
    except Exception as e:print(p,repr(e),raw[:200],flush=True);time.sleep(8)
 raise RuntimeError(str(p))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(pull,[(y,i) for y in years[::-1]+extra for i in range(0,len(sites),8)]))
