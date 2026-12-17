import sys,io,itertools,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np,xarray as xr
from scripts import global_visibility as gv
from scripts.era5_model_levels import URI
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
def grid(lat,lon):
    return int(np.argmin(abs(ds.latitude.values-lat))),int(np.argmin(abs(ds.longitude.values-lon%360)))

pairs={'Cuntu':(('15316099999',45.3,22.517,1450),('15317099999',45.283,22.533,2186)),
       'Predeal':(('15302099999',45.5,25.583,1093),('15280099999',45.45,25.45,2509))}
def station(r):
    sid,lat,lon,z=r
    key=f'{gv.YEAR}/{sid}.csv'
    d,_=gv.process((key,'repeat'))
    ok=(d.STATION==sid)&(abs(d.ELEVATION-z)<=10)&(abs(d.LATITUDE-lat)<.01)&(abs(d.LONGITUDE-lon)<.01)
    d=d[ok&d.fog.notna()].copy()
    d=d.loc[[grid(a,b)==grid(lat,lon) for a,b in zip(d.LATITUDE,d.LONGITUDE)]]
    raw=pd.read_csv(io.BytesIO(gv.get(gv.session(),gv.BASE+'/'+key).content),dtype=str,low_memory=False)
    raw['time']=pd.to_datetime(raw.DATE,utc=True,errors='coerce')
    def value(s,j):
        a=s.str.split(',',expand=True)
        v=pd.to_numeric(a[j],errors='coerce')
        return v.where(a[j+1].isin(gv.QC)&(v.abs()<9999))/10
    raw['temp']=value(raw.TMP,0)
    raw['wind']=value(raw.WND,3)
    keys=['STATION','time','REPORT_TYPE']
    raw=raw[keys+['temp','wind']].drop_duplicates(keys,keep=False)
    return d.merge(raw,on=keys,how='left',validate='1:1').set_index('slot')[['time','fog','weather_code_available','temp','wind']]
def plan():
    rows=[];events=[]
    for year in [2021,2022,2023]:
        gv.YEAR=year
        with ThreadPoolExecutor(4) as pool:
            obs=dict(zip(sum(pairs.values(),()),pool.map(station,sum(pairs.values(),()))))
        for pair,(a,b) in pairs.items():
            i,j=grid(*a[1:3])
            assert (i,j)==grid(*b[1:3])
            q=obs[a].join(obs[b],lsuffix='_l',rsuffix='_h',how='inner')
            q=q[(q.time_l-q.time_h).abs().dt.total_seconds()<=1200]
            e=q[q.fog_l!=q.fog_h].copy()
            rows.append([year,pair,len(q),len(e),e.fog_h.sum()])
            for t,x in e.iterrows():
                events.append([t.tz_localize(None),year,pair,i,j,a[3],b[3],x.fog_h,x.weather_code_available_l and x.weather_code_available_h,x.temp_l,x.temp_h,x.wind_l,x.wind_h])
    pd.DataFrame(rows,columns='year pair joint discord highfog'.split()).to_csv('counts.csv',index=False)
    ev=pd.DataFrame(events,columns='slot year pair i j zl zh highfog both_codes tl th wl wh'.split())
    ev['rank']=ev.slot.map(lambda t:gv.rank(str(t)))
    selected=ev.sort_values('rank').groupby(['year','pair','highfog']).head(48)
    ev['shard']=-1
    ev.loc[selected.index,'shard']=np.arange(len(selected))%12
    ev.drop(columns='rank').to_csv('events.csv',index=False)
def extract(k):
    ev=pd.read_csv('events.csv')
    ev=ev[ev.shard==k]
    def one(item):
        t,g=item
        for attempt in range(5):
            try:
                z,c=[ds[v].sel(time=pd.Timestamp(t),hybrid=np.arange(85,138)).transpose('hybrid','latitude','longitude').values[:,g.i.values,g.j.values].T[:,::-1].copy() for v in ['geopotential','fraction_of_cloud_cover']]
                z=z/9.80665
                assert np.all(np.diff(z)>0) and np.isfinite(c).all()
                out=g.copy()
                for col in ['zl','zh']:
                    out['c'+col]=[np.interp(h+2,b,f,left=np.nan,right=np.nan) for h,b,f in zip(g[col],z,c)]
                return out
            except Exception:
                if attempt==4:raise
                time.sleep(3)
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(one,ev.groupby('slot')))
    (pd.concat(out) if out else ev.assign(czl=np.nan,czh=np.nan)).to_csv(f'part{k}.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:extract(int(sys.argv[1]))
