from profile_sampling import *
from scipy.stats import rankdata
def hourly(s,year):
    full=set();out=np.zeros((12,28,8,2),np.int8)
    for r in csv.DictReader(open(f'{s}_{year}.csv')):
        if r['REPORT_TYPE'].strip()!='FM-12':continue
        v=r['VIS'].split(',')
        if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5'):continue
        if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
        t=dt.datetime.fromisoformat(r['DATE'])
        if t in full or t.day>28 or t.hour%3 or t.minute:continue
        full.add(t)
        def code(k,lo,hi):
            a=r.get(k,'').split(',')
            return len(a)>1 and a[1] in ('0','1','4','5') and lo<=int(a[0])<=hi
        out[t.month-1,t.day-1,t.hour//3]=[1,int(v[0])<1000 and (code('AW1',30,35) or code('MW1',42,49))]
    return out
def run():
    years=[2016,2012,2019]
    data=np.array([[hourly(s,y) for s in S] for y in years])
    a=np.array([[np.load(f'{s}_{y}.npy').sum(0) for s in S] for y in [2018,2020,2021,2022]])
    target=np.nanmean(a[:,:,1]/np.where(a[:,:,0]>0,a[:,:,0],np.nan),0)
    rng=np.random.default_rng(251218)
    with open('profile_budget.csv','w') as f:
        w=csv.writer(f);w.writerow('years days_per_month times_daily scheduled median_zeros rho_median rho05 rho95'.split())
        for ny,nd,nh in [(1,4,2),(1,4,8),(1,8,8),(1,16,8),(1,28,8),(3,4,8),(3,8,8),(3,16,8),(3,28,8)]:
            x=data[:ny,:,:, :,([1,5] if nh==2 else list(range(8))),:].sum(4)
            draw=rng.random((300,ny,12,28)).argsort(-1).argsort(-1)<nd
            n,k=np.einsum('rymd,ysmdv->vrs',draw.astype(float),x,optimize=True)
            assert n.min()>0
            q=rankdata(k/n,axis=1);q-=q.mean(1,keepdims=True)
            u=rankdata(target);u-=u.mean()
            rho=(q@u)/(np.linalg.norm(q,axis=1)*np.linalg.norm(u))
            w.writerow([ny,nd,nh,ny*nd*nh*12,np.median((k==0).sum(1)),*np.round(np.percentile(rho,[50,5,95]),5)])
if __name__=='__main__':run()
