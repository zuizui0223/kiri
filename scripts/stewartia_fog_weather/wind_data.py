from era_inputs import *
def directions(y):
    dest=Path(f'direction{y}.json')
    if dest.exists():return
    x,lat=[','.join(str(R[s][j]) for s in sites) for j in [0,1]]
    url=f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={x}&start_date={y}-01-01&end_date={y}-12-31&hourly=wind_direction_10m&models=era5'
    r=subprocess.run(['curl','-sSL','--max-time','200',url],capture_output=True,check=True)
    b=json.loads(r.stdout)
    if isinstance(b,dict):raise ValueError(b)
    assert len(b)==len(sites)
    for s,d in zip(sites,b):
        assert abs(d['latitude']-R[s][1])<.5 and abs(d['longitude']-R[s][0])<.5
        a=json.loads(Path(f'era_{s}_{y}.json').read_text())
        assert d['hourly']['time']==a['hourly']['time'] and (d['latitude'],d['longitude'])==(a['latitude'],a['longitude'])
    dest.write_text(json.dumps(dict(zip(sites,b))))
if __name__=='__main__':
 for y in [2012,2016]:directions(y);print(y,flush=True)
