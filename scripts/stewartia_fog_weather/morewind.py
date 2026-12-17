from era_inputs import *
other=[s for s in common if s not in sites]
def query(y):
    p=Path(f'other_wind{y}.json')
    if p.exists():return
    x,lat=[','.join(str(R[s][j]) for s in other) for j in [0,1]]
    url=f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={x}&start_date={y}-01-01&end_date={y}-12-31&hourly=temperature_2m,dew_point_2m,wind_speed_10m,cloud_cover_low,wind_direction_10m&models=era5'
    r=subprocess.run(['curl','-sSL','--max-time','240',url],capture_output=True,check=True)
    b=json.loads(r.stdout)
    if isinstance(b,dict):raise ValueError(b)
    assert len(b)==len(other)
    for s,d in zip(other,b):
        assert abs(d['latitude']-R[s][1])<.5 and abs(d['longitude']-R[s][0])<.5
        assert d['utc_offset_seconds']==0 and d['hourly_units']['wind_speed_10m']=='km/h' and len(d['hourly']['time'])==8784
    p.write_text(json.dumps(dict(zip(other,b))))
if __name__=='__main__':
 for y in [2012,2016]:query(y);print(y,flush=True)
