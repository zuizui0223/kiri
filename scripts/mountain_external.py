import sys,io,itertools,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np,xarray as xr
from scripts import global_visibility as gv
from scripts.era5_model_levels import URI
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
def grid(lat,lon):
    return int(np.argmin(abs(ds.latitude.values-lat))),int(np.argmin(abs(ds.longitude.values-lon%360)))

pairs={'Alps':(('11265099999',46.6,13.667,2160),('14008099999',46.383,13.85,2515)),
       'Sudetes':(('11643099999',50.7,15.733,820.6),('12510099999',50.733,15.733,1613))}
def station(r):
    try:return read_station(r)
    except Exception as err:
        print(r,gv.YEAR,str(err),flush=True)
        return None
def read_station(r):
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
    for year in [2021,2022,2023,2024]:
        gv.YEAR=year
        with ThreadPoolExecutor(4) as pool:
            obs=dict(zip(sum(pairs.values(),()),pool.map(station,sum(pairs.values(),()))))
        for pair,(a,b) in pairs.items():
            i,j=grid(*a[1:3])
            assert (i,j)==grid(*b[1:3])
            if obs[a] is None or obs[b] is None:
                rows.append([year,pair,-1,-1,-1]);continue
            q=obs[a].join(obs[b],lsuffix='_l',rsuffix='_h',how='inner')
            q=q[(q.time_l-q.time_h).abs().dt.total_seconds()<=1200]
            e=q[q.fog_l!=q.fog_h].copy()
            rows.append([year,pair,len(q),len(e),e.fog_h.sum()])
            for t,x in e.iterrows():
                events.append([t.tz_localize(None),year,pair,i,j,a[3],b[3],x.fog_h,x.weather_code_available_l and x.weather_code_available_h,x.temp_l,x.temp_h,x.wind_l,x.wind_h])
    pd.DataFrame(rows,columns='year pair joint discord highfog'.split()).to_csv('counts.csv',index=False)
    ev=pd.DataFrame(events,columns='slot year pair i j zl zh highfog both_codes tl th wl wh'.split())
    ev['rank']=ev.slot.map(lambda t:gv.rank(str(t)))
    selected=ev.sort_values('rank').groupby(['year','pair','highfog']).head(32)
    ev['shard']=-1
    ev.loc[selected.index,'shard']=np.arange(len(selected))%16
    ev.drop(columns='rank').to_csv('events.csv',index=False)

if sys.argv[1]=='plan':
    plan()
    raise SystemExit
def wind(axis):
    for key in [axis+'_component_of_wind',axis,'wind_'+axis,axis+'_component_of_wind_on_model_levels']:
        if key in ds:return key
    raise ValueError(list(ds.data_vars))
fields=['geopotential','temperature',wind('u'),wind('v'),'fraction_of_cloud_cover']
print(fields,flush=True)
k=int(sys.argv[1])
ev=pd.read_csv('events.csv',parse_dates=['slot'])
ev=ev[ev.shard==k]
def one(item):
    t,g=item
    ix=g.j.values
    iy=g.i.values
    for attempt in range(5):
        try:
            z,T,u,v,c=[ds[n].sel(time=t,hybrid=np.arange(85,138)).transpose('hybrid','latitude','longitude').values[:,iy,ix].T[:,::-1].copy() for n in fields]
            z=z/9.80665
            assert np.all(np.diff(z)>0) and np.isfinite(T+u+v).all()
            out=g.rename(columns={'tl':'obs_l','th':'obs_h'}).copy()
            for col,h in [('l',g.zl+2),('h',g.zh+2)]:
                for name,f in [('t',T),('u',u),('v',v),('cz',c)]:
                    out[name+col]=[np.interp(a,b,c,left=np.nan,right=np.nan) for a,b,c in zip(h,z,f)]
            return out
        except Exception:
            if attempt==4:raise
            time.sleep(3)
with ThreadPoolExecutor(2) as pool:out=list(pool.map(one,ev.groupby('slot')))
pd.concat(out).to_csv(f'met{k}.csv',index=False)
