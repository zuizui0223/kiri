from stations import fetch,concurrent,csv,Path
import numpy as np,datetime as dt,pickle,random
candidates={}
for r in csv.DictReader(open('history.csv')):
 if r['CTRY'] not in ['EZ','AU','PL','RO','LO','FR','KS','SI'] or r['BEGIN']>'20160101' or r['END']<'20161231' or r['WBAN']!='99999' or not r['USAF'].endswith('0') or r['ICAO']:continue
 if not 300<=float(r['ELEV(M)'] or 0)<=1800 or not r['LON'] or not r['LAT']:continue
 candidates[r['USAF']+r['WBAN']]=r
rng=random.Random(872)
ids=[]
for c in ['EZ','RO','AU','PL','KS','LO','FR','SI']:
 a=[s for s,r in candidates.items() if r['CTRY']==c]
 rng.shuffle(a);ids+=a[:12]
def obs(s):
 r0=candidates[s]
 x,y=float(r0['LON']),float(r0['LAT'])
 offset=round(x/15)
 X=np.zeros((24,4),int);seen=set()
 p=Path(s+'_2016.csv')
 if not p.exists():return X
 for r in csv.DictReader(p.open()):
    assert r['STATION']==s
    if r['REPORT_TYPE'].strip()!='FM-12':continue
    v=r['VIS'].split(',')
    if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5'):continue
    if abs(float(r['LATITUDE'])-y)>.06 or abs(float(r['LONGITUDE'])-x)>.06:continue
    t=dt.datetime.fromisoformat(r['DATE'])+dt.timedelta(hours=offset)
    if t in seen:continue
    seen.add(t)
    i=t.month-1+12*int(not 6<=t.hour<18)
    def code(k,lo,hi):
        a=r.get(k,'').split(',')
        return len(a)>1 and a[1] in ('0','1','4','5') and lo<=int(a[0])<=hi
    fog=code('AW1',30,35) or code('MW1',42,49)
    low=int(v[0])<1000
    X[i]+=[1,low and fog,low,code('AW1',0,99) or code('MW1',0,99)]
 return X
if __name__=='__main__':
 print(len(ids),flush=True)
 with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,[(s,2016) for s in ids]))
 d={s:obs(s) for s in ids}
 with open('foreign_coverage.csv','w') as f:
    w=csv.writer(f);w.writerow('id country site elevation n fog low coded min_bin eligible'.split())
    for s,a in d.items():
        r=candidates[s]
        w.writerow([s,r['CTRY'],r['STATION NAME'],r['ELEV(M)'],*a.sum(0),a[:,0].min(),int(a[:,0].sum()>=6000 and a[:,0].min()>=120)])
 good={s:a for s,a in d.items() if a[:,0].sum()>=6000 and a[:,0].min()>=120}
 print(len(good))
 pickle.dump(good,open('foreign.pkl','wb'))
