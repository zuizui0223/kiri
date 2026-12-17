from annual_net import *
from pyproj import Geod
geod=Geod(ellps='WGS84')
def km(s,t):return geod.inv(*R[s][:2],*R[t][:2])[2]/1000
def fit_buffer():
    out={}
    for s in S:
        if R[s][2]<300:continue
        tr=[a for a in S if fold(a)!=fold(s) and km(s,a)>150]
        n,k,_=np.vstack([A[a] for a in tr]).T
        x=np.vstack([np.c_[F[a],H[a]] for a in tr])
        u=np.c_[F[s],H[s]]
        m=x.mean(0);sd=x.std(0).clip(.001)
        x=((x-m)/sd).clip(-4,4);u=((u-m)/sd).clip(-4,4)
        p=np.mean([predict(fitnet(x,n,k,i,True),u) for i in range(6)],0)
        et=tree({a:A[a] for a in tr},[s],slice(None))[0]
        out[s]=(len(tr),sum(R[a][2]>=300 for a in tr),np.c_[et,p])
    return out
if __name__=='__main__':
 out=fit_buffer()
 with open('combined_predictions.csv','w') as f,open('combined_scores.csv','w') as ff:
    w=csv.writer(f);q=csv.writer(ff)
    w.writerow('year site training mountain_training observed matched_ET annual_net'.split())
    q.writerow('year model mae_pp rho wins'.split())
    for year in [2018,2020,2021,2022]:
        B=load('y'+str(year));v=[]
        for s,(n,h,p) in out.items():
            vals=np.r_[B[s][:,1].sum()/B[s][:,0].sum(),np.average(p,axis=0,weights=B[s][:,0])]
            v.append(vals)
            w.writerow([year,R[s][-1],n,h,*vals])
        a=np.array(v)
        for j,name in enumerate(['matched_ET','annual_net'],1):
            err=abs(a[:,0]-a[:,j])
            q.writerow([year,name,100*err.mean(),spearmanr(a[:,0],a[:,j]).statistic,(err<abs(a[:,0]-a[:,3-j])).sum()])
