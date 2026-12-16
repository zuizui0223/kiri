import sys,time
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from kiri.satellite_metrics import solar_elevation

def plan():
    f=pd.read_csv("surface_route_pairs.csv.gz",dtype={"STATION":str})
    f.slot=pd.to_datetime(f.slot,utc=True)
    gv.YEAR=2023
    d,_=gv.process(("2023/60010099999.csv","globaltest"))
    d=d[(d.STATION=="60010099999")&(abs(d.ELEVATION-2368)<=10)&(abs(d.LATITUDE-28.316667)<.001)&(abs(d.LONGITUDE+16.5)<.001)].dropna(subset=['fog']).copy()
    d=d.set_index("slot",verify_integrity=True).sort_index()
    t=d.index
    a=solar_elevation(t,-16.5,28.316667)
    day=d[~t.normalize().isin(f.slot.dt.normalize())&(a>=10)&(t.hour%3==0)]
    print(len(day),day.fog.sum())
    assert len(day)==1001 and day.fog.sum()==33
    slots=pd.to_datetime(open('scripts/izana_slots.txt').read().splitlines(),utc=True)
    assert d.loc[slots].fog.eq(0).all()
    rows=[(s,0,"test",0) for s in slots]
    neg=day.index[day.fog==0]
    for k,t in enumerate(day.index[day.fog==1],1):
        pool=neg[(neg.month==t.month)&(neg.hour==t.hour)]
        near=sorted(pool,key=lambda s:(abs(t-s),s))[:3]
        assert near
        rows.append((t,1,"off",k))
        rows.extend((s,0,"off",k) for s in near)
    pd.DataFrame(rows,columns=['slot','fog','sample','pair']).to_csv('plan.csv',index=False)

def fetch(k):
    import xarray as xr
    from scripts.era5_model_levels import URI
    ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
    slots=pd.to_datetime(pd.read_csv('plan.csv').slot,utc=True).dt.tz_localize(None).drop_duplicates().sort_values().to_numpy(dtype='datetime64[ns]')[k::8]
    levels=np.arange(85,138)
    names=['temperature','geopotential','fraction_of_cloud_cover']
    def one(t):
        for attempt in range(5):
            try:
                x=np.stack([ds[n].sel(time=t,hybrid=levels,latitude=28.25,longitude=343.5).values for n in names])
                assert np.isfinite(x).all()
                return x
            except Exception as e:
                print(str(e)[:200],flush=True)
                if attempt==4:raise
                time.sleep(3)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as p: data=np.stack(list(p.map(one,slots)))
    np.savez_compressed(f'column{k}.npz',slot=slots,level=levels,T=data[:,0],z=data[:,1]/9.80665,cf=data[:,2])
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:fetch(int(sys.argv[1]))
