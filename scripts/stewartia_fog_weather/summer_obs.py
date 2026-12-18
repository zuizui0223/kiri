from fusion_fetch import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
years=[2012,2015,2016,2017,2018,2019,2020,2021,2022]
hr=dt.timedelta(hours=1)
def read_jja(job):
 s,y=job
 obs={};rain={}
 for r in csv.DictReader(open(f'{s}_{y}.csv')):
    if r['REPORT_TYPE'].strip()!='FM-12' or r['DATE'][5:7] not in ('05','06','07','08','09'):continue
    if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
    t=dt.datetime.fromisoformat(r['DATE'])
    if t.minute or t.second:continue
    aa=r.get('AA1','').split(',')
    if len(aa)==4 and aa[0]=='12' and aa[1]!='9999' and aa[3] in ('0','1','4','5') and t.hour in (0,12):
        rain[t]=int(aa[1])
    v=r['VIS'].split(',')
    if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5') or t in obs:continue
    def val(k):
        a=r.get(k,'').split(',')
        if len(a)>1 and a[1] in ('0','1','4','5'):return int(a[0])
        return 9999
    fog=int(v[0])<1000 and (30<=val('AW1')<=35 or 42<=val('MW1')<=49)
    T,D=val('TMP')/10,val('DEW')/10
    es=lambda x:.6108*math.exp(17.27*x/(237.3+x))
    vpd=max(0,es(T)-es(D)) if -50<T<55 and -60<D<=T+1 else np.nan
    obs[t]=(fog,vpd,int(v[0]))
 out=[]
 for t in sorted(obs):
    local=t+9*hr
    if local.month not in (6,7,8):continue
    end=t+((-t.hour)%12)*hr
    if end not in rain:continue
    # Count complete preceding zero-total blocks. Current interval is tested separately.
    n=0
    while rain.get(end-(n+1)*12*hr)==0:n+=1
    out.append((int((t-dt.datetime(y,1,1))/hr),local.month,local.hour,rain[end],12*n,*obs[t]))
 return s,y,np.array(out,float).reshape(-1,8)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:
    a={s+'_'+str(y):v for s,y,v in pool.map(read_jja,[(s,y) for s in S for y in years])}
 np.savez_compressed('summer_obs.npz',**a)
