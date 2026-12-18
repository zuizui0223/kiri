from hours_grid import *
from mtn_pairs import N,stamp,loc,s
from mtn_era import get,fields
def audit():
 A=[];B=[]
 for n in N:
    x,lat,z=loc(n)
    T=stamp(n)
    i=round((90-lat)*4)-195;j=round(x*4)-510
    key=S[int(s[n])]
    p=Path(f'hr{T.year}_{sites.index(key)//8*8}.npz')
    if not p.exists():continue
    row=np.load(p)[key][int((T-dt.datetime(T.year,5,27)).total_seconds()/3600)]
    _,u,v,low,temp,dew=[float(get((T,k))[i,j]) for k in fields]
    A.append([temp-273.15,dew-273.15,low*100,np.hypot(u,v)])
    B.append(row[:4])
 with open('hours_source.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['field','n','mae','p95','corr'])
    for name,t,r in zip(['temp_C','dew_C','low_pct','wind_ms'],np.array(A).T,np.array(B).T):
        w.writerow([name,len(t),abs(t-r).mean(),np.percentile(abs(t-r),95),np.corrcoef(t,r)[0,1]])
if __name__=='__main__':audit()
