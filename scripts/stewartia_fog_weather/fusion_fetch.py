import csv,subprocess,json,concurrent.futures,numpy as np
from pathlib import Path
S=sorted(r['station'] for r in csv.DictReader(open('station_influence.csv')))
if not Path('history.csv').exists():subprocess.run(['curl','-fsSL','https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv','-o','history.csv'],check=True)
R={r['USAF']+r['WBAN']:(float(r['LON']),float(r['LAT']),float(r['ELEV(M)'])) for r in csv.DictReader(open('history.csv')) if r['USAF']+r['WBAN'] in S}
assert len(R)==57
def fetch(arg):
 sid,y=arg
 p=Path(f'{sid}_{y}.csv')
 if p.exists():return
 r=subprocess.run(['curl','-fsSL','--max-time','120','--retry','2',f'https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{sid}.csv','-o',str(p)+'.tmp'])
 if not r.returncode and Path(str(p)+'.tmp').read_bytes().startswith(b'"STATION"'):Path(str(p)+'.tmp').rename(p)

def read(s,y):
 p=Path(f'{s}_{y}.csv')
 if not p.is_file():return
 X=np.zeros((24,3),int)
 seen=set()
 for r in csv.DictReader(p.open()):
    assert r['STATION']==s
    if r['REPORT_TYPE'].strip()!='FM-12':continue
    v=r['VIS'].split(',')
    if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5'):continue
    if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
    t=dt.datetime.fromisoformat(r['DATE'])+dt.timedelta(hours=9)
    if t in seen:continue
    seen.add(t)
    i=t.month-1+12*int(not 6<=t.hour<18)
    def code(k,lo,hi):
        a=r.get(k,'').split(',')
        return len(a)>1 and a[1] in ('0','1','4','5') and lo<=int(a[0])<=hi
    fog=code('AW1',30,35) or code('MW1',42,49)
    low=int(v[0])<1000
    X[i]+=[1,low and fog,low]
 if X[:,0].sum()>=6000 and X[:,0].min()>=120:return X

import datetime as dt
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
 with concurrent.futures.ThreadPoolExecutor(8) as pool:
    era=[pool.submit(batch,(i,[R[s][:2] for s in S[i:i+10]])) for i in range(0,len(S),10)]
    list(pool.map(fetch,[(s,y) for y in (2016,2021,2019,2020,2012,2018,2022) for s in S]))
    for fut in era:fut.result()
 for i in range(0,len(S),10):batch((i,[R[s][:2] for s in S[i:i+10]]))
 from inputs_weather import fetch as download
 ts=sorted({f'N{j:02}_00_E{i:03}' for x,y,z in R.values() for i in range(int(x-.073),int(x+.073)+1) for j in range(int(y-.055),int(y+.055)+1)})
 with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(download,ts))
