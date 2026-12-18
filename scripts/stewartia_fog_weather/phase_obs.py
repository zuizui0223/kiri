from fusion_fetch import *
from collections import defaultdict
def station(s,y):
 times={}; rain={}
 for r in csv.DictReader(open(f'{s}_{y}.csv')):
    if r['REPORT_TYPE'].strip()!='FM-12':continue
    if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
    t=dt.datetime.fromisoformat(r['DATE'])
    aa=r.get('AA1','').split(',')
    if len(aa)==4 and aa[0]=='12' and aa[1]!='9999' and aa[3] in ('0','1','4','5') and t.hour in (0,12):
        rain[t]=int(aa[1])>0
    v=r['VIS'].split(',')
    if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5') or t in times:continue
    def code(k,lo,hi):
        a=r.get(k,'').split(',')
        return len(a)>1 and a[1] in ('0','1','4','5') and lo<=int(a[0])<=hi
    fog=code('AW1',30,35) or code('MW1',42,49)
    times[t]=[1,fog and int(v[0])<1000,int(v[0])<1000]
 a=np.zeros((2,3),int)
 for t,wet in rain.items():
    for j in range(12):a[int(wet)]+=times.get(t-dt.timedelta(hours=j),[0,0,0])
 return a.ravel()
if __name__=='__main__':
 with open('phase_obs.csv','w') as f:
    w=csv.writer(f);w.writerow('station year dry_n dry_fog dry_low wet_n wet_fog wet_low'.split())
    for y in [2021,2022,2018,2020]:
        for s in S:w.writerow([s,y,*station(s,y)])
        f.flush()
