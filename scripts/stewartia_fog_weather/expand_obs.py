from expand_jp import *
import summer_obs
from collections import Counter
info={r['USAF']+r['WBAN']:r for r in csv.DictReader(open('history.csv')) if r['CTRY']=='JA'}
for sid in add:
 row=info[sid];R[sid]=tuple(float(row[x]) for x in ['LON','LAT','ELEV(M)'])
def extract(job):
 sid,y=job
 p=Path(f'{sid}_{y}.csv')
 if not p.exists():raise FileNotFoundError(p)
 c=Counter()
 for r in csv.DictReader(p.open()):
    if r['DATE'][5:7] not in ['06','07','08']:continue
    kind=r['REPORT_TYPE'].strip()
    c[kind]+=1
    if kind!='FM-12':continue
    if r['VIS'][:6]!='999999':c['vis']+=1
    for key in ['AW1','MW1']:
        if r.get(key,''):c[key]+=1
    if r.get('AA1','').startswith('12,'):c['rain']+=1
 return [sid,y]+[c[k] for k in ['FM-12','FM-15','vis','AW1','MW1','rain']]
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:
    vals=list(pool.map(extract,[(s,y) for s in sites+add for y in sorted(years+extra)]))
 with open('expand_types.csv','w') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow('sid year synop metar vis auto manual rain'.split());w.writerows(vals)
 for sid in add:
    print(sid,np.array([r[2:] for r in vals if r[0]==sid]).sum(0))
