from stations import *
import datetime as dt
import numpy as np,pickle
features=pickle.load(open('stations.pkl','rb'))
def read(s,y):
 p=Path(f'{s}_{y}.csv')
 if not p.is_file():return
 X=np.zeros((24,3),int)
 seen=set()
 for r in csv.DictReader(p.open()):
    assert r['STATION']==s
    if r['REPORT_TYPE'].strip()!='FM-12':continue
    v=r['VIS'].split(',')
    if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5'):continue
    if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
    t=dt.datetime.fromisoformat(r['DATE'])+dt.timedelta(hours=9)
    if t in seen:continue
    seen.add(t)
    i=t.month-1+12*int(not 6<=t.hour<18)
    def code(k,lo,hi):
        a=r.get(k,'').split(',')
        return len(a)>1 and a[1] in ('0','1','4','5') and lo<=int(a[0])<=hi
    fog=code('AW1',30,35) or code('MW1',42,49)
    low=int(v[0])<1000
    X[i]+=[1,low and fog,low]
 if X[:,0].sum()>=6000 and X[:,0].min()>=120:return X
if __name__=='__main__':
 import sys
 yr=int(sys.argv[1])
 A={k:v for k in features if (v:=read(k,yr)) is not None}
 print(yr,len(A),np.sum(list(A.values()),axis=(0,1)),[R[k][-1] for k in A if R[k][2]>300])
 pickle.dump(A,open(f'y{yr}.pkl','wb'))
