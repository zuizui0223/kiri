from layer_fetch import *
from fusion_fetch import fetch
def read(s,y):
 x,lat,z,country=sites[s]
 f=Path(f'{s}_{y}.csv')
 if not f.exists():return [0]*8
 seen=set();a=np.zeros((12,2,5),int)
 for r in csv.DictReader(f.open()):
    if r['REPORT_TYPE'].strip()!='FM-12' or r['STATION']!=s:continue
    v=r['VIS'].split(',')
    if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5'):continue
    if abs(float(r['LATITUDE'])-lat)>.06 or abs(float(r['LONGITUDE'])-x)>.06:continue
    t=dt.datetime.fromisoformat(r['DATE'])
    if t in seen:continue
    seen.add(t)
    def code(k):
        b=r.get(k,'').split(',')
        return int(b[0]) if len(b)>1 and b[1] in ('0','1','4','5') else -1
    aw,mw=code('AW1'),code('MW1')
    low=int(v[0])<1000
    fog=30<=aw<=35 or 42<=mw<=49
    local=(t.hour+(9 if country=='JA' else 1))%24
    a[t.month-1,int(6<=local<18)]+=[1,low and fog,low,low and (aw>=0 or mw>=0),aw>=0 or mw>=0]
 return [*a.sum((0,1)),a[:,:,0].min(),a[:,:,0].sum(1).min(),a[:,:,0].sum(0).min()]
def work(pair):
 s,y=pair
 fetch(pair)
 return [s,y,*read(s,y)]
if __name__=='__main__':
 ids=sorted(candidates())
 with open('layer_obs.csv','w') as f,concurrent.futures.ThreadPoolExecutor(6) as pool:
    w=csv.writer(f);w.writerow('station year n fog low low_ww ww min_bin min_month min_phase'.split())
    for y in [2018,2022]:
        for row in pool.map(work,[(s,y) for s in ids]):
            w.writerow(row);f.flush()
