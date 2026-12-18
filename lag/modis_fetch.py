from pathlib import Path
import urllib.parse,subprocess,json,time,concurrent.futures as cf,pandas as pd
base='https://modis.ornl.gov/rst/api/v1/MOD11A2/'
p=Path('modis');p.mkdir(exist_ok=True)
d=pd.read_csv('lag/env.csv').drop_duplicates('site')
ts=[f'A{y}{i:03d}' for y in range(2024,2027) for i in range(1,242 if y==2026 else 366,8)]
def fetch(arg):
 g,j=arg
 dates=ts[j:j+10];f=p/f'{g.site}_{j}.json'
 if f.exists():return
 params=dict(latitude=round(g.lat,3),longitude=round(g.lon,3),startDate=dates[0],endDate=dates[-1],kmAboveBelow=1 if g.site=='467650extra' else 20,kmLeftRight=1 if g.site=='467650extra' else 20)
 for i in range(3):
  try:
   r=subprocess.check_output(["curl","-fsSL","--max-time","80","-H","Accept: application/json",base+"subset?"+urllib.parse.urlencode(params)])
   a=json.loads(r);assert len(a['subset'])==len(dates)*12,(len(a['subset']),dates)
   a['subset']=[x for x in a['subset'] if x['band'].startswith(('LST_','QC_'))]
   f.write_text(json.dumps(a));print(f,flush=True);return
  except Exception as e:print(f,str(e)[:160],flush=True);time.sleep(3+i)
 raise RuntimeError(f"Failed to fetch {f}")
if __name__=='__main__':
 from types import SimpleNamespace
 extra=SimpleNamespace(site='467650extra',lat=23.79975128,lon=121.02342224)
 with cf.ThreadPoolExecutor(4) as ex:list(ex.map(fetch,[(g,j) for j in range(0,len(ts),10) for g in [*d.itertuples(),extra]]))
