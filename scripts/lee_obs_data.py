"""Construct a common observation sample for all models, with prospective lag alignment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASIC=['temp_c','depression','speed','wind_e','wind_n','annual_s','annual_c','diurnal_s','diurnal_c','elevation_m']
STATIC=['relief_m','position_m']
DIRECTIONAL=['gain5','gain1','ray_sd','descent','crest_above']
ORDER=['max_drop','crest_rel','low_rel','start_m','stop_m','span_m']
MODELS={'weather':BASIC,'static':BASIC+STATIC,'profile':BASIC+STATIC+DIRECTIONAL,
        'ordered':BASIC+STATIC+DIRECTIONAL+ORDER,
        'opposite':BASIC+STATIC+['back_'+k for k in DIRECTIONAL+ORDER]}
TARGETS=('current','onset','persistence')


def features(z):
    """Geometry only, for 16 upstream bearings, 51 points per bearing."""
    assert z.shape==(16,51) and np.isfinite(z).all() and np.ptp(z[:,-1])<1e-6
    rel=z-z[:,-1,None]
    loss=np.maximum.accumulate(z,axis=1)-z
    ii=np.arange(16)
    j=loss.argmax(1)
    i=np.argmax(np.where(np.arange(51)<=j[:,None],z,-np.inf),axis=1)
    return dict(gain5=-rel[:,0],gain1=-rel[:,-11],ray_sd=np.std(rel,axis=1),
                descent=np.maximum(0,-np.diff(rel,axis=1)).sum(1),crest_above=rel.max(1),
                max_drop=loss[ii,j],crest_rel=rel[ii,i],low_rel=rel[ii,j],
                start_m=i*100,stop_m=j*100,span_m=(j-i)*100)


def distance_m(lat,lon,lat0,lon0):
    rad=np.deg2rad
    a=np.sin(rad(lat-lat0)/2)**2+np.cos(rad(lat0))*np.cos(rad(lat))*np.sin(rad(lon-lon0)/2)**2
    return 12742000*np.arcsin(np.sqrt(np.clip(a,0,1)))


def align(d):
    """Always shift the complete hourly grid first. No future wind/temperature conditions."""
    y=d.fog.to_numpy(float)
    t=pd.to_datetime(d.time,utc=True,errors='raise')
    minutes=(t.shift(-1)-t).dt.total_seconds().to_numpy()/60
    next_y=np.r_[y[1:],np.nan]
    now=np.isfinite(y)
    meteorology=np.isfinite(d[['t_K','td_K','wind_ms','wind_deg']].to_numpy(float)).all(axis=1)
    eligible=now & meteorology & (d.wind_ms.to_numpy()>=1)
    lag=np.where((minutes>=30)&(minutes<=90),next_y,np.nan)
    return eligible, np.where(y==0,lag,np.nan), np.where(y==1,lag,np.nan)


def station(site,src):
    year,sid=str(site.year),site.station
    stem=src/'reports'/year/f'{sid}_{year}'
    log=json.loads(stem.with_suffix('.json').read_text())
    assert log['station']==sid and log['year']==site.year
    with np.load(src/'terrain'/('2023' if year=='2021' else year)/(sid+'.npz')) as f:
        assert f['station']==sid
        np.testing.assert_allclose([f[k] for k in ['lat','lon','elevation_m']],
                                   [site.lat,site.lon,site.elevation_m],rtol=0,atol=1.e-7)
        np.testing.assert_array_equal(f['bearing'],np.arange(16)*22.5)
        np.testing.assert_array_equal(f['distance_m'],np.arange(5000,-1,-100))
        z=f['z']
        center,relief=float(f['center_m']),float(f['relief_m'])
        support=bool(f['complete'] and f['center_ok'])
    d=pd.read_csv(stem.with_suffix('.csv.gz'),dtype={'station':str},low_memory=False)
    assert len(d)==8760 and d.station.eq(sid).all() and d.fog.dropna().isin([0,1]).all()
    t=pd.to_datetime(d.slot,utc=True)
    assert np.array_equal(t,pd.date_range(year+'-01-01',periods=8760,freq='h',tz='UTC'))
    assert log['known']==int(d.fog.count()) and log['positive']==int(d.fog.sum())
    use,next_y,persist=align(d)
    record=dict(station=sid,year=site.year,lat=site.lat,lon=site.lon,elevation_m=site.elevation_m,
                block=site.block,source=log['status'],sha256=log.get('sha256',''),error=log.get('error',''),
                center_m=center,relief_m=relief,terrain_ok=int(support),known=log['known'],
                fog=log['positive'],geometry_rejected=log.get('geometry_rejected',0),
                weather_ok=int(use.sum()),current_n=0,current_pos=0,onset_n=0,onset_pos=0,persistence_n=0,persistence_pos=0)
    if not support or not use.any():return record,None
    t=t[use]
    a=d.loc[use]
    deg=a.wind_deg.to_numpy()
    assert np.all((deg>=0)&(deg<360))
    sector=np.floor((deg+11.25)/22.5).astype(int)%16
    rad=np.deg2rad(deg)
    year_phase=2*np.pi*(t.dt.dayofyear.to_numpy()-1)/365
    clock=2*np.pi*(t.dt.hour.to_numpy()+site.lon/15)/24
    dist=distance_m(d.LATITUDE,d.LONGITUDE,site.lat,site.lon)
    explicit=d.weather_code_available.eq(1)
    frame=dict(station=sid,year=site.year,slot_index=np.flatnonzero(use),sector=sector,
            temp_c=a.t_K.to_numpy()-273.15,depression=(a.t_K-a.td_K).to_numpy(),speed=a.wind_ms.to_numpy(),
            wind_e=np.sin(rad),wind_n=np.cos(rad),annual_s=np.sin(year_phase),annual_c=np.cos(year_phase),
            diurnal_s=np.sin(clock),diurnal_c=np.cos(clock),elevation_m=site.elevation_m,
            relief_m=relief,position_m=center-np.r_[z[:,:-1].ravel(),center].mean(),
            close_current=(dist<=500).to_numpy()[use],
            close_onset=((dist<=500)&(dist.shift(-1)<=500)).to_numpy()[use],
            explicit_current=explicit.to_numpy()[use],explicit_onset=(explicit&explicit.shift(-1,fill_value=False)).to_numpy()[use],
            current=a.fog.to_numpy(),onset=next_y[use],persistence=persist[use])
    for label in ['close','explicit']:
        frame[label+'_persistence']=frame[label+'_onset']
    for key,vector in features(z).items():
        frame[key]=vector[sector]
        frame['back_'+key]=vector[(sector+8)%16]
    df=pd.DataFrame(frame)
    for target in TARGETS:
        record[target+'_n']=int(df[target].count())
        record[target+'_pos']=int(df[target].sum())
    return record,df


def load(src,dest,test_year=2023):
    src,dest=Path(src),Path(dest)
    plans=[pd.read_csv(dest/f'plan_{year}.csv',dtype={'station':str}) for year in [2019,2023]]
    assert [len(x) for x in plans]==[48,180]
    plan=pd.concat(plans,ignore_index=True)
    assert all(plan[k].is_unique for k in ['station','block','ghcn_id']) and min(plan.elevation_m)>=1500
    assert test_year in (2021,2023)
    if test_year==2021:
        plan.loc[plan.year==2023,'year']=2021
        dest=dest/'repeat2021'
        dest.mkdir(exist_ok=True)
    rows,batches=[],[]
    for r in plan.itertuples(index=False):
        m,f=station(r,src)
        rows.append(m)
        if f is not None:batches.append(f)
    q=pd.DataFrame(rows)
    q.to_csv(dest/'support.csv',index=False,float_format='%.8f')
    print(q.groupby('year')[['known','fog','terrain_ok','current_n','current_pos','onset_n','onset_pos']].sum(),flush=True)
    data=pd.concat(batches,ignore_index=True)
    assert np.isfinite(data[sorted(set(sum(MODELS.values(),[])))].to_numpy()).all()
    return data
