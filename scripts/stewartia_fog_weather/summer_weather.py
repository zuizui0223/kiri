from summer_obs import *
from phase_fields import fields
from scipy.stats import rankdata,spearmanr
from pyproj import Transformer
proj=Transformer.from_crs(4326,6933,always_xy=True)
blocks=np.floor(np.array([proj.transform(*R[s][:2]) for s in S])/150000)
a=np.loadtxt('summer_counts.csv',delimiter=',',skiprows=1).reshape(57,9,4,-1)
assert np.all(a[:,:,:,0]==np.array(S,int)[:,None,None])
Q=np.load('summer_grid.npz')
P={k:Q[k][-879:-822] for k in Q}
P['annual']=fields()['surface'][-57:]
def rho(x,y):
 x=rankdata(x,axis=1);y=rankdata(y,axis=1)
 x-=x.mean(1)[:,None];y-=y.mean(1)[:,None]
 with np.errstate(invalid='ignore'):return (x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
with open('summer_weather.csv','w') as f:
 w=csv.writer(f);w.writerow('period previous target predictor n positives rho annual diff lo hi'.split())
 for period,years0 in [('all',years),('post',[2021,2022])]:
    for j,t in enumerate([0,24,48,72]):
        count=a[:,np.isin(years,years0),j]
        nyr=(count[:,:,3]>=1500).sum(1)
        arr=(count*(count[:,:,3]>=1500)[:,:,None]).sum(1)
        for name,num,den in [('fog',5,4),('hours3',8,4),('day',11,10)]:
            for k in ['dry','summer','dry_day','dry_night','dry_band']:
                if name=='day' and k!='dry_day':continue
                if name=='hours3' and k!='dry':continue
                h=(nyr>=(5 if period=='all' else 2))&(arr[:,den]>=100)&np.isfinite(P[k])
                q=arr[h,num]/arr[h,den];x=P[k][h];b=P['annual'][h]
                r=spearmanr(q,x).statistic;s=spearmanr(q,b).statistic
                ci=[np.nan,np.nan]
                if k=='dry' and name=='fog':
                    g=np.unique(blocks[h],axis=0,return_inverse=True)[1].ravel()
                    J=g.max()+1;by=defaultdict(list)
                    for draw in np.random.default_rng(298).integers(J,size=(1999,J)):
                        ix=np.repeat(np.arange(len(g)),np.bincount(draw,minlength=J)[g])
                        by[len(ix)].append(ix)
                    d=np.concatenate([rho(q[i],x[i])-rho(q[i],b[i]) for i in map(np.array,by.values())])
                    ci=np.nanpercentile(d,[2.5,97.5])
                w.writerow([period,t,name,k,len(x),sum(q>0),*np.round([r,s,r-s,*ci],5)])
