"""Taroko camera candidate, fixed Yushan holdout.
When no ground labels are supplied, report explicitly hypothetical event-count sensitivity.
"""
import requests
import rasterio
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


from scipy.spatial.distance import cdist
from pathlib import Path

out=Path('results/taiwan_high')
out.mkdir(parents=True,exist_ok=True)
# Schulz et al. 2014, camera at east slope of Hehuan North Peak.
lat=24+10/60+42.44/3600
lon=121+18/60+14.18/3600
elevation=2682
camera='TarokoCamera'
tile='Copernicus_DSM_COG_30_N24_00_E121_00_DEM'
r=requests.get(f'https://copernicus-dem-90m.s3.amazonaws.com/{tile}/{tile}.tif',timeout=90)
r.raise_for_status()
with rasterio.MemoryFile(r.content) as mem,mem.open() as ds:
    z=float(next(ds.sample([(lon,lat)]))[0])
print('CAMERA DEM',z,elevation)
assert abs(z-elevation)<150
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
mci=pd.concat([extract(p) for p in Path('profiles').glob('TW*.npz')]).sort_index()
assert mci.size==1462 and mci.index.is_unique and mci.notna().all()
features=pd.read_csv('results/station_coverage/features.csv').query("reg=='TW'").set_index('station')[['elev','mci']]
features.loc[camera]=[elevation,mci.mean()]
features.to_csv(out/'camera_features.csv')
coords=(features-features.min())/(features.max()-features.min())
dist=pd.DataFrame(cdist(coords,coords),index=coords.index,columns=coords.index)
candidates=sorted(set(coords.index)-{'Yushan'})
designs=[]
for chosen in combinations(candidates,3):
    nearest=dist[list(chosen)].min(axis=1)
    edge=(coords.loc[list(chosen)].min()**2+(1-coords.loc[list(chosen)].max())**2).sum()
    designs.append((chosen,nearest.max(),nearest.mean(),edge))
selected=min((x for x in designs if camera in x[0]),key=lambda x:(x[1],x[2],x[3],x[0]))[0]
print('SELECTED',selected,'CAMERA_MCI',mci.mean())
old=pd.read_csv('paired/paired.csv.gz',parse_dates=['utc']).query("reg=='TW'")
obs=old.pivot(index='utc',columns='station',values='humid').dropna()
raw=old.pivot(index='utc',columns='station',values='mci').join(mci.rename(camera))
# Camera campaign ended 11 June 2014; only this overlap with frozen meteorology is eligible.
obs=obs.loc['2014-01-01':'2014-06-11']
raw=raw.loc[obs.index]
assert raw.notna().all().all()
actual_file=Path('inputs/taroko_camera_ground.csv')
if actual_file.exists():
    labels=pd.read_csv(actual_file,parse_dates=['utc'])
    assert {'utc','fog','source'}<=set(labels.columns)
    assert labels.utc.is_unique and labels.fog.isin([0,1]).all() and labels.source.notna().all()
    obs=obs.join(labels.set_index('utc').fog.rename(camera)).dropna()
    raw=raw.loc[obs.index]
assert len(obs)>0
n=len(obs)
other=data[(data.reg=='JP')&(data.station!='Nikko')]
rr=raw.mean()*100
print('MATCHED',n,'YUSHAN',obs.Yushan.mean()*100,'MCI',rr.to_dict())
site=pd.DataFrame(dict(reg='TW',station=rr.index,year=2014,times=n,raw=rr.values,observed=obs.mean().reindex(rr.index).values*100))
site['offset']=logits(site.raw)
target=site[site.station=='Yushan']
def fit_panels(events):
    panel=site.copy()
    panel.loc[panel.station==camera,'observed']=events/n*100
    actual=float(target.observed.iloc[0])
    rows=[]
    for chosen,*_ in designs:
        train=pd.concat([panel[panel.station.isin(chosen)],other])
        assert not {'Yushan','Nikko'}&set(train.station)
        pred=float(100*expit(target.offset.iloc[0]+intercept(train,'TW')))
        rows.append(dict(chosen='+'.join(chosen),high=camera in chosen,error=abs(pred-actual),prediction=pred))
    tab=pd.DataFrame(rows)
    best=tab[tab.chosen=='+'.join(selected)].iloc[0]
    return dict(camera_events=events,camera_frequency=events/n*100,selected_error=best.error,random_error=tab.error.mean(),random_high_error=tab[tab.high].error.mean(),selected_prediction=best.prediction,observed=actual)
if actual_file.exists():
    results=pd.DataFrame([fit_panels(int(obs[camera].sum()))])
    results.to_csv(out/'observed_validation.csv',index=False)
    print('OBSERVED',results.to_dict('records'))
else:
    # No fictitious time series is created. Vary the unknown aggregate event count over its entire feasible range.
    results=pd.DataFrame([fit_panels(k) for k in np.unique(np.rint(np.linspace(0,n,101)).astype(int))])
    results.to_csv(out/'hypothetical_event_count_sensitivity.csv',index=False)
    better=results[results.selected_error<results.random_error]
    print('HYPOTHETICAL_ONLY',results.iloc[[0,len(results)//2,-1]].to_dict('records'))
    print('BETTER_COUNTS',len(better),'OF',len(results),'FREQS',better.camera_frequency.tolist())
