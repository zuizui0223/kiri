import sys,io,itertools,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np,xarray as xr
from scripts import global_visibility as gv
from scripts.era5_model_levels import URI
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
def grid(lat,lon):
    return int(np.argmin(abs(ds.latitude.values-lat))),int(np.argmin(abs(ds.longitude.values-lon%360)))
def plan():
    ses=gv.session()
    h=pd.read_csv(io.StringIO(gv.get(ses,gv.HISTORY).text),dtype=str)
    h['sid']=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    h=h.rename(columns={'ELEV(M)':'z','LAT':'lat','LON':'lon'})
    for col in ['lat','lon','z','BEGIN','END']:h[col]=pd.to_numeric(h[col],errors='coerce')
    h=h[h.lat.between(-89,89)&h.lon.between(-180,180)&h.z.between(-100,6000)&(h.BEGIN<=20241231)&(h.END>=20240101)].drop_duplicates('sid').copy()
    ids={k[5:-4] for k in gv.inventory(ses)}
    h=h[h.sid.isin(ids)].copy()
    h['cell']=[grid(a,b) for a,b in zip(h.lat,h.lon)]
    floor=ds.geopotential.sel(time='2024-01-01T00:00:00',hybrid=137).transpose('latitude','longitude').values/9.80665
    rows=[]
    for (i,j),g in h.groupby('cell'):
        for a,b in itertools.combinations(g.sort_values(['z','sid']).itertuples(),2):
            if b.z-a.z<100 or b.z<500:continue
            km=111.195*np.hypot(a.lat-b.lat,((a.lon-b.lon+180)%360-180)*np.cos(np.radians((a.lat+b.lat)/2)))
            if km<.5:continue
            rows.append([i,j,a.sid,b.sid,a.z,b.z,km,floor[i,j],a.z+2>=floor[i,j]-2])
    p=pd.DataFrame(rows,columns='i j lo hi zl zh km bottom screen'.split())
    print('pairs',len(p),p.screen.sum(),flush=True)
    p.to_csv('inventory.csv',index=False)
    eligible=p[p.screen]
    wanted=set(eligible.lo)|set(eligible.hi)
    sites=h[h.sid.isin(wanted)].sort_values('sid')
    sites[['sid','STATION NAME','lat','lon','z']].to_csv('stations.csv',index=False)
    def one(r):
        try:
            d,_=gv.process((f"2024/{r.sid}.csv","pair"))
            ok=(d.STATION==r.sid)&(abs(d.ELEVATION-r.z)<=10)&(abs(d.LATITUDE-r.lat)<.01)&(abs(d.LONGITUDE-r.lon)<.01)
            d=d[ok&d.fog.notna()].copy()
            d=d[[grid(a,b)==r.cell for a,b in zip(d.LATITUDE,d.LONGITUDE)]] if len(d) else d
            return d[['slot','time','fog','REPORT_TYPE','weather_code_available']].set_index('slot')
        except Exception as e:
            print(r.sid,str(e)[:120])
            return None
    with ThreadPoolExecutor(5) as pool:obs=dict(zip(sites.sid,pool.map(one,sites.itertuples())))
    counts=[];events=[]
    for r in eligible.itertuples():
        a,b=obs[r.lo],obs[r.hi]
        if a is None or b is None:
            counts.append([r.lo,r.hi,-1,-1,-1]);continue
        q=a.join(b,lsuffix='_l',rsuffix='_h',how='inner')
        q=q[(q.time_l-q.time_h).abs().dt.total_seconds()<=1200]
        e=q[q.fog_l!=q.fog_h].copy()
        counts.append([r.lo,r.hi,len(q),len(e),e.fog_h.sum()])
        for t,x in e.iterrows():
            events.append([t.tz_localize(None),r.i,r.j,r.lo,r.hi,r.zl,r.zh,r.km,x.fog_h,x.REPORT_TYPE_l==x.REPORT_TYPE_h,x.weather_code_available_l and x.weather_code_available_h])
    pd.DataFrame(counts,columns='lo hi joint discord highfog'.split()).to_csv('counts.csv',index=False)
    ev=pd.DataFrame(events,columns='slot i j lo hi zl zh km highfog same_type both_codes'.split())
    times=sorted(ev.slot.unique(),key=lambda t:gv.rank(str(pd.Timestamp(t))))[:480]
    ev['shard']=ev.slot.map({t:i%12 for i,t in enumerate(times)}).fillna(-1).astype(int)
    print('events',len(ev),'hours',len(times))
    ev.to_csv('events.csv',index=False)
def extract(k):
    ev=pd.read_csv('events.csv',dtype={'lo':str,'hi':str})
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
