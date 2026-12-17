from foreign_dem import *
import json,subprocess
def batch(sub):
    p=Path(f'ext_era_{sub[0]}.json')
    if p.exists():return
    x,lat=[','.join(str(coords(s)[j]) for s in sub) for j in [0,1]]
    url=f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={x}&start_date=2016-01-01&end_date=2016-12-31&hourly=temperature_2m,dew_point_2m,wind_speed_10m,cloud_cover_low,wind_direction_10m&models=era5'
    r=subprocess.run(['curl','-sSL','--max-time','220',url],capture_output=True,check=True)
    b=json.loads(r.stdout)
    if isinstance(b,dict):raise ValueError(b)
    assert len(b)==len(sub)
    for s,d in zip(sub,b):
        assert abs(d['latitude']-coords(s)[1])<.5 and abs(d['longitude']-coords(s)[0])<.5
        assert d['utc_offset_seconds']==0 and d['hourly_units']['wind_speed_10m']=='km/h' and len(d['hourly']['time'])==8784
    p.write_text(json.dumps(dict(zip(sub,b))))
    print(p,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(batch,[ids[k:k+19] for k in range(0,len(ids),19)]))
