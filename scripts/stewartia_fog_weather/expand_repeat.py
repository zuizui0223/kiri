from expand_obs import *
from scipy.stats import rankdata
import pandas as pd
orig=np.load('summer_obs.npz');extraobs=np.load('hours_extra.npz')
def one(s,y):
 if s==add[0]:return read_jja((s,y))[2]
 return (orig if y in years else extraobs)[f'{s}_{y}']
def adj(v,z):
 X=np.c_[np.ones(len(z)),rankdata(z)]
 return rankdata(v)-X@np.linalg.lstsq(X,rankdata(v),rcond=None)[0]
data={s:{y:one(s,y) for y in years+extra} for s in sites+[add[0]]}
rows=[]
for sid,dd in data.items():
 for y,v in dd.items():
    for mo in [6,7,8]:
        w=v[(v[:,1]==mo)&(v[:,3]==0)]
        rows.append([sid,y,mo,len(w),int(w[:,5].sum()),int((w[:,7]<1000).sum())])
df=pd.DataFrame(rows,columns=['sid','year','month','n','fog','low'])
print(df[df.sid==add[0]].groupby('year')[['n','fog','low']].sum())
df[df.sid!=add[0]].groupby(['year','month'])[['n','fog','low']].sum().to_csv('expand_month.csv')
out=[]
for mode in ['all','JA','balanced','low_visibility','complete','with_nagano']:
 for label,train in [('train',[2012,2015,2016,2017,2018,2019]),('prior',[2020,2021,2022])]:
    stats=[]
    for sid in sites+([add[0]] if mode=='with_nagano' else []):
        def rate(ys):
            v=np.vstack([data[sid][y] for y in ys])
            w=v[(v[:,3]==0)&(v[:,1]>=(6 if mode in ['all','with_nagano'] else 7))]
            if len(w)<500*len(ys):return np.nan
            if mode in ['balanced','complete']:
                grp=(w[:,1].astype(int)-7)*4+w[:,2].astype(int)//6
                count=np.bincount(grp,minlength=8)
                if count.min()<10*len(ys):return np.nan
                if mode=='complete' and any((data[sid][y][:,1]>=7).sum()<1000 for y in ys):return np.nan
                return (np.bincount(grp,weights=w[:,5],minlength=8)/count).mean()
            return (w[:,7]<1000).mean() if mode=='low_visibility' else w[:,5].mean()
        stats.append([R[sid][2],rate(train),rate([2023,2024])])
    st=np.array(stats);z,u,v=st[np.isfinite(st).all(1)].T
    def rho(m):return np.corrcoef(adj(u[m],z[m]),adj(v[m],z[m]))[0,1]
    jk=[rho(np.arange(len(z))!=i) for i in range(len(z))]
    out.append([mode,label,len(z),np.corrcoef(rankdata(u),rankdata(v))[0,1],rho(slice(None)),min(jk),max(jk)])
pd.DataFrame(out,columns='mode reference sites rho adjusted_rho min_drop_one max_drop_one'.split()).to_csv('expand_repeat.csv',index=False,float_format='%.6g')
