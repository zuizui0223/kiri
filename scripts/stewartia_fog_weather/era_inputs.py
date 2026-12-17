from stations import *
import numpy as np,pickle,json,random,calendar
years=[2012,2016,2021]
D={y:pickle.load(open(f'y{y}.pkl','rb')) for y in years}
common=sorted(set.intersection(*(set(a) for a in D.values())))
high=[s for s in common if R[s][2]>=300]
low=[s for s in common if s not in high]
random.Random(371).shuffle(low)
sites=high+low[:18]
def get(pair):
 s,y=pair
 x,lat=R[s][:2]
 p=Path(f'era_{s}_{y}.json')
 if p.exists():return
 url=f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={x}&start_date={y}-01-01&end_date={y}-12-31&hourly=temperature_2m,dew_point_2m,wind_speed_10m,cloud_cover_low&models=era5'
 r=subprocess.run(['curl','-sSL','--max-time','65',url],capture_output=True)
 try:
    a=json.loads(r.stdout)
    assert a['utc_offset_seconds']==0 and a['hourly_units']['wind_speed_10m']=='km/h'
    assert len(a['hourly']['time'])==24*(365+calendar.isleap(y))
    p.write_bytes(r.stdout)
 except Exception:print(s,y,r.returncode,r.stdout[:120],flush=True)
if __name__=='__main__':
 print(len(common),len(sites),[R[s][-1] for s in high],flush=True)
 with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(get,[(s,y) for s in sites for y in years]))
