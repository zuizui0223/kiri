import io,zipfile
import requests
import numpy as np
import pandas as pd
import rasterio
from pathlib import Path
def download(url):
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    return r.content
lat,lon = 36.52376,138.34762
tile='Copernicus_DSM_COG_30_N36_00_E138_00_DEM'
with rasterio.MemoryFile(download(f'https://copernicus-dem-90m.s3.amazonaws.com/{tile}/{tile}.tif')) as mem,mem.open() as ds:
    z=float(next(ds.sample([(lon,lat)]))[0])
def extract(path):
    with np.load(path) as f:
        y=(lat-f['lat'][0])*4
        x=(lon-f['lon'][0])*4
        j,i=int(y),int(x)
        p=f['data']
        mci=np.zeros(len(p))
        for dy in (0,1):
            for dx in (0,1):
                h=p[:,0,j+dy,i+dx,::-1]
                c=p[:,1,j+dy,i+dx,::-1]
                mci+=(1-abs(y-j-dy))*(1-abs(x-i-dx))*np.array([np.interp(z,hh,cc,right=np.nan) for hh,cc in zip(h,c)])
        return pd.Series(mci,index=pd.DatetimeIndex(f['t']))
mci=pd.concat([extract(p) for p in Path('profiles').glob('JP*.npz')]).sort_index()
assert mci.size==1462 and mci.index.is_unique and mci.notna().all()
print('SUGA DEM MCI',z,mci.mean())
f=next(f for f in requests.get('https://api.figshare.com/v2/articles/28216607').json()['files'] if f['name']=='SRS1.zip')
with zipfile.ZipFile(io.BytesIO(download(f['download_url']))) as archive:
    with archive.open('SRS1-WD20101004-20240808.dat') as stream:
        d=pd.read_csv(stream,skiprows=[0,2,3],encoding='latin-1',low_memory=False)
t=pd.to_datetime(d.TIMESTAMP,errors='coerce')
d=d[t.dt.year.isin([2012,2014]) & t.dt.hour.isin([9,15]) & t.dt.minute.eq(0)].copy()
d.index=pd.DatetimeIndex(t[d.index])-pd.Timedelta(hours=9)
def number(k):
    return pd.to_numeric(d[k],errors='coerce')
v=number('Vis1minAve')
ww=number('InstPresentWtrCode')
valid=v.between(0,50000)&ww.between(0,99)&number('HardAlarm').eq(0)&number('VisAlarm').eq(0)
fog=ww.between(30,35)
sug=pd.Series(np.where(valid&fog&(v<1000),1.,np.where(valid&~fog&(v>=1000),0.,np.nan)),index=d.index)
sug=sug.groupby(level=0).agg(lambda x:x.dropna().iloc[0] if x.nunique()==1 else np.nan)
print('SUGA timed',sug.groupby(sug.index.year).agg(['size','count','sum']))
"""Leave one station out across both years. Frequencies in input are percentages."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from pathlib import Path

out = Path('results/station_count')
out.mkdir(exist_ok=True)
data = pd.read_csv('results/transfer_ht/sites.csv')
data = data[(data['sample']=='all') & data.year.isin([2012,2014]) &
            (((data.reg=='JP') & (data.target=='fog')) | ((data.reg=='TW') & (data.target=='humid')))].copy()
assert len(data)==24
data['observed']=100*np.rint(data.times*data.observed/100)/data.times
def logits(values):
    return logit(np.clip(values/100, 1e-6, 1-1e-6))
data['offset'] = logits(data.raw)

from itertools import combinations
def intercept(train, region):
    stations = list(train.station.unique())
    regions = list(train.reg.unique())
    X = np.column_stack([np.ones(len(train)),np.zeros(len(train)),
                         *[train.reg.eq(r) for r in regions],*[train.station.eq(s) for s in stations]])
    trials=train.times.to_numpy()
    events=np.rint(trials*train.observed/100)
    penalty=np.r_[.01,1.,np.ones(len(regions)+len(stations))]
    def objective(b):
        eta=train.offset.to_numpy()+X@b
        return (sum(trials*np.logaddexp(0,eta)-events*eta)+sum(penalty*b*b)/2,
                X.T@(trials*expit(eta)-events)+penalty*b)
    fit=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-13,'maxiter':1000})
    assert fit.success,fit.message

    return fit.x[0]+(fit.x[2+regions.index(region)] if region in regions else 0.)

features=pd.read_csv('results/station_coverage/features.csv').query("reg=='JP'").set_index('station')[['elev','mci']]
features.loc['Sugadaira']=[1320,mci.mean()]
old=pd.read_csv('paired/paired.csv.gz',parse_dates=['utc'])
obs=old.pivot(index='utc',columns='station',values='fog').join(sug.rename('Sugadaira')).dropna()
raw=old.pivot(index='utc',columns='station',values='mci').join(mci.rename('Sugadaira')).loc[obs.index]
assert raw.notna().all().all()
print('COMMON',obs.groupby(obs.index.to_period('M')).size().to_dict())
assert set(obs.index.year)=={2012,2014}
other=data[(data.reg=='TW')&(data.station!='Yushan')]
jt=[]
for year,g in obs.groupby(obs.index.year):
    rr=raw.loc[g.index].mean()*100
    for s in g.columns:
        jt.append(dict(reg='JP',station=s,year=year,observed=g[s].mean()*100,raw=rr[s],times=len(g)))
jp=pd.DataFrame(jt)
jp['offset']=logits(jp.raw)
coords=(features-features.min())/(features.max()-features.min())
from scipy.spatial.distance import cdist
dist=pd.DataFrame(cdist(coords,coords),index=coords.index,columns=coords.index)
rows=[]
for chosen in combinations(sorted(set(coords.index)-{'Nikko'}),3):
    fit=pd.concat([jp[jp.station.isin(chosen)],other])
    assert not set(fit.station)&{'Nikko','Yushan'}
    target=jp[jp.station=='Nikko']
    corr=intercept(fit,'JP')
    pred=np.average(100*expit(target.offset+corr),weights=target.times)
    actual=np.average(target.observed,weights=target.times)
    nearest=dist[list(chosen)].min(axis=1)
    edge=(coords.loc[list(chosen)].min()**2+(1-coords.loc[list(chosen)].max())**2).sum()
    rows.append(('+'.join(chosen),'Sugadaira' in chosen,nearest.max(),nearest.mean(),edge,actual,pred,abs(pred-actual)))
res=pd.DataFrame(rows,columns='chosen high worst mean edges observed predicted error'.split())
panel=res[res.high].sort_values(['worst','mean','edges','chosen'])
print('EXPANDED',panel.iloc[0].to_dict(),'random',res.error.mean(),'conditional',panel.error.mean(),'sizes',len(res),len(panel))
res.to_csv('expanded_honshu.csv',index=False)
jp.to_csv('common_site_year.csv',index=False)
