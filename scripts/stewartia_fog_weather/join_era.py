from era_inputs import *
from learn import F
import datetime as dt

def join(s,y):
 a=json.loads(Path(f'era_{s}_{y}.json').read_text())
 h=a['hourly']
 ts=np.array(h['time'],dtype='datetime64[m]')
 assert ts[0]==np.datetime64(f'{y}-01-01') and (np.diff(ts)==np.timedelta64(60,'m')).all()
 temp,dew,wind,cloud=[np.array(h[c],float) for c in ['temperature_2m','dew_point_2m','wind_speed_10m','cloud_cover_low']]
 v=np.c_[temp,temp-dew,wind/3.6,cloud/100]
 assert np.isfinite(v).all()
 idx=[];label=[];bins=[];seen=set()
 for r in csv.DictReader(open(f'{s}_{y}.csv')):
    if r['REPORT_TYPE'].strip()!='FM-12':continue
    w=r['VIS'].split(',')
    if len(w)<2 or w[0]=='999999' or w[1] not in ('0','1','4','5'):continue
    if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
    utc=dt.datetime.fromisoformat(r['DATE'])
    if utc in seen:continue
    seen.add(utc)
    assert utc.minute==utc.second==0 and utc.year==y
    i=int((utc-dt.datetime(y,1,1)).total_seconds()/3600)
    assert ts[i]==np.datetime64(utc)
    t=utc+dt.timedelta(hours=9)
    b=t.month-1+12*int(not 6<=t.hour<18)
    def code(k,lo,hi):
        u=r.get(k,'').split(',')
        return len(u)>1 and u[1] in ('0','1','4','5') and lo<=int(u[0])<=hi
    fog=code('AW1',30,35) or code('MW1',42,49)
    bins.append(b);idx.append(i);label.append(int(w[0])<1000 and fog)
 b=np.array(bins);i=np.array(idx);k=np.array(label,int)
 assert np.array_equal(D[y][s][:,:2],np.c_[np.bincount(b),np.bincount(b,weights=k)])
 mask=i>=6
 i,b,k=i[mask],b[mask],k[mask]
 x=np.c_[F[s][b][:,[0,1,2,12]],v[i],v[i]-v[i-3],np.mean([v[i-j] for j in range(1,7)],axis=0)]
 return x,b,k
if __name__=='__main__':
 for s in sites:
    for y in years:
        dest=Path(f'aligned_{s}_{y}.pkl')
        if dest.exists() or not Path(f'era_{s}_{y}.json').exists():continue
        pickle.dump(join(s,y),dest.open('wb'))
