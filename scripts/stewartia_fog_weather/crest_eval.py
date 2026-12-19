from crest_era import times
import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import spearmanr
train=pd.read_csv('d10/layers.csv.gz',dtype={'STATION':str})
u=train[(train.year==2023)&(train.STATION!='72613014755')].groupby('STATION')[['mci','fog']].mean()
assert len(u)==53
ratio=u.fog.mean()/u.mci.mean()
a=pd.read_csv('crest_terrain.csv',dtype={'id':str})
assert not set(a.id)&set(train.STATION)
a['region']=np.select([a.id.str.startswith('DE'),a.lat>=48.5,a.lon<11],['Germany','CentralEast','AlpsWest'],default='AlpsEast')
def obs(k):
 f=pd.read_csv('vis/'+k+'.csv',parse_dates=['DATE'])
 assert not f.DATE.duplicated().any()
 m=f[f.DATE.isin(times)]
 b=f[~f.DATE.dt.normalize().isin([t.normalize() for t in times])]
 def rates(v):
    return (b.vis<v).groupby([b.DATE.dt.month,b.DATE.dt.hour]).mean()
 return [len(b),len(rates(1000)),rates(1000).mean(),rates(500).mean(),len(m),(m.vis<1000).mean()]
a[['known','bins','observed','dense','shared','same']]=[obs(k) for k in a.id]
a['tpi']=a.z-a.avg3
a['type']=np.select([(a.tpi>=100)&(a.z>=a.p95)&(a.z-a.avg1>=25),a.tpi>=50,a.tpi<=-50],['summit','ridge','valley'],default='middle')
a['diff']=abs(a.dem-a.z)
a['valid']=(a.known>=600)&(a.bins>=36)&(a['diff']<=100)&a.avg3.notna()
a.to_csv('crest_screen.csv',index=False)
print(a.groupby(['valid','type']).size(),flush=True)
a=a[a.avg3.notna()].copy()
v=(90-a.lat.values)*4-144;u=a.lon.values*4-12
i=v.astype(int);j=u.astype(int)
def profile(t):
 idx=int((t-pd.Timestamp('1900-01-01'))/pd.Timedelta('1h'))
 def read(k,l):return np.load(f'eu/{idx}_{k}_{l}.npy')
 h,c=[np.concatenate([read(k,l)[:11 if k==7 else 18] for k in [5,6,7]],axis=0)[::-1] for l in [0,1]]
 h=h/9.80665
 p=np.zeros((len(a),2))
 for dy in [0,1]:
    for dx in [0,1]:
        w=(1-abs(v-i-dy))*(1-abs(u-j-dx))
        H=h[:,i+dy,j+dx].T;C=c[:,i+dy,j+dx].T
        assert (np.diff(H,axis=1)>0).all()
        for k,z in enumerate([a.dem.values,a.z.values]):
            lo=(z//50)*50
            assert (lo+50<=H[:,-1]).all()
            interp=lambda zz:np.array([np.interp(b,L,V) for b,L,V in zip(zz,H,C)])
            p[:,k]+=w*(interp(lo)*(1-(z-lo)/50)+interp(lo+50)*(z-lo)/50)
 return p
p=np.array([profile(t) for t in times])
assert np.isfinite(p).all() and p.min()>=-1e-5 and p.max()<=1.00001
a['raw'],a['station_z']=p.mean(0).T
for m,w in {'uniform':1.,'taper':((100-a.tpi)/150).clip(0,1),'reverse':(-a.tpi/100).clip(-1,1),'reverse200':(-a.tpi/200).clip(-1,1)}.items():
 a[m]=np.minimum(1,a.raw*ratio**w)
a['smooth']=np.minimum(1,a.raw*ratio**(-np.tanh(a.tpi/200)))
a['z_reverse']=np.minimum(1,a.station_z*ratio**((-a.tpi/100).clip(-1,1)))
a.to_csv('crest_sites.csv',index=False,float_format='%.7f')
