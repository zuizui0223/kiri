from terrain_project import center,gbif,pickle
import json,subprocess,concurrent.futures
from pathlib import Path
def grid():
    keys=set(pickle.load(open('MCI.pkl','rb')))|{k for _,k in gbif() if k}
    return sorted({tuple(round(c*2)/2 for c in center(k)) for k in keys})
def batch(pair):
    start,pts=pair
    p=Path(f'project_era{start:03}.json')
    if p.exists():return
    x,lat=[','.join(str(c[j]) for c in pts) for j in [0,1]]
    u=f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={x}&start_date=2016-01-01&end_date=2016-12-31&hourly=temperature_2m,dew_point_2m,wind_speed_10m,cloud_cover_low,wind_direction_10m&models=era5'
    res=subprocess.run(['curl','-sSL','--max-time','230',u],capture_output=True)
    try:
        a=json.loads(res.stdout)
        assert len(a)==len(pts)
        for (x,y),v in zip(pts,a):
            assert abs(x-v['longitude'])<.5 and abs(y-v['latitude'])<.5
            assert v['utc_offset_seconds']==0 and len(v['hourly']['time'])==8784 and v['hourly_units']['wind_speed_10m']=='km/h'
        p.write_bytes(res.stdout);print(start,len(a),flush=True)
    except Exception:print('failed',start,res.returncode,res.stdout[:130],flush=True)
if __name__=='__main__':
    pts=grid()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(batch,[(i,pts[i:i+20]) for i in range(0,len(pts),20)]))
