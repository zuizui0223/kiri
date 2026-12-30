"""Append quality-controlled MLIT visibility samples, retaining censored-range uncertainty."""
from pathlib import Path
import requests,json,csv
out=Path('out')
out.mkdir(exist_ok=True)
url='https://www2.thr.mlit.go.jp/yamagata/road/data/weather.txt'
r=requests.get(url,timeout=35)
r.raise_for_status()
rows={}
def ingest(z):
    n=0
    for x in z.values():
        if str(x['visibilityflag1'])!='0' or x.get('visibilityflag2') not in ('','0',None):continue
        try:v=float(x['visibility'])
        except (ValueError,TypeError):continue
        if v<0:continue
        key=(x['admincode'],x['datadt'])
        rows[key]=[x['admincode'],x['datadt'],x['routename'],x['dispname'],x['kp'],v]
        n+=1
    return n
for path in Path('past').rglob('visibility.csv'):
    for x in list(csv.reader(path.open()))[1:]:rows[tuple(x[:2])]=x
old=ingest(json.loads(Path('initial/road_snapshot.txt').read_text()))
assert old==12
before=len(rows)
assert ingest(json.loads(Path('initial/road_snapshot.txt').read_text()))==12 and len(rows)==before
now=ingest(r.json())
print('REPORT valid initial/current, unique station times, sites, maximum',old,now,len(rows),len({k[0] for k in rows}),max(float(x[-1]) for x in rows.values()))
with (out/'visibility.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['admincode','JST','route','site','kp','reported_m'])
    w.writerows(rows[k] for k in sorted(rows))
