from era_inputs import *
import reports,join_era
D[2022]={}
targets=[]
for s in sites:
 if Path(f'aligned_{s}_2022.pkl').exists():continue
 fetch((s,2022))
 a=reports.read(s,2022)
 if a is not None:
    D[2022][s]=a
    targets.append(s)
if targets:
    x,lat=[','.join(str(R[s][j]) for s in targets) for j in [0,1]]
    url=f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={x}&start_date=2022-01-01&end_date=2022-12-31&hourly=temperature_2m,dew_point_2m,wind_speed_10m,cloud_cover_low&models=era5'
    r=subprocess.run(['curl','-sSL','--max-time','160',url],capture_output=True,check=True)
    b=json.loads(r.stdout)
    if isinstance(b,dict) and b.get('error'):raise ValueError(b)
    if isinstance(b,dict):b=[b]
    assert len(b)==len(targets)
    for s,d in zip(targets,b):
        assert abs(d['latitude']-R[s][1])<.5 and abs(d['longitude']-R[s][0])<.5
        assert d['utc_offset_seconds']==0 and d['hourly_units']['wind_speed_10m']=='km/h' and len(d['hourly']['time'])==8760
        Path(f'era_{s}_2022.json').write_text(json.dumps(d))
        pickle.dump(join_era.join(s,2022),open(f'aligned_{s}_2022.pkl','wb'))
