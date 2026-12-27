"""Extract upstream moist parcel diagnostics at the exact sampled 10:30 JST times.
ERA5 0.25-degree profiles, directional 10-km terrain proxy; not a resolved flow model."""
import sys,time
from pathlib import Path
import numpy as np,pandas as pd,xarray as xr
OUT=Path('upwind');OUT.mkdir(exist_ok=True)
def main(month):
    s=pd.read_csv('pred/grid.csv');m=pd.read_csv('pred/mountain.csv.gz',usecols=['utc'],parse_dates=['utc'])
    times=pd.DatetimeIndex(m.utc.unique()).sort_values()
    times=times[(times.strftime('%Y-%m')==month)&(times.hour==1)]
    assert len(times)>0
    ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1',chunks=None,storage_options={'token':'anon'})
    lat=s.lat.to_numpy();lon=s.lon.to_numpy();e=s.elev.to_numpy();k=np.arange(len(s))
    ii=np.where((ds.latitude.values>=lat.min()-1)&(ds.latitude.values<=lat.max()+1))[0]
    jj=np.where((ds.longitude.values>=lon.min()-1)&(ds.longitude.values<=lon.max()+1))[0]
    ds=ds.isel(latitude=slice(ii.min(),ii.max()+1),longitude=slice(jj.min(),jj.max()+1))
    yy=ds.latitude.values;xx=ds.longitude.values
    def nearest(y,x):
        return np.abs(yy[:,None]-y).argmin(0),np.abs(xx[:,None]-x).argmin(0)
    i,j=nearest(lat,lon)
    edge=s[[f'edge{b}' for b in range(16)]].to_numpy();top=s[[f'top{b}' for b in range(16)]].to_numpy()
    rows=[]
    for t in times:
        def get(v):
            for attempt in range(5):
                try:
                    return ds[v].sel(time=t.floor('h').to_datetime64(),hybrid=np.arange(88,138)).transpose('hybrid','latitude','longitude').values[::-1].astype(np.float64)
                except Exception:
                    if attempt==4:raise
                    time.sleep(2+attempt)
        Z=get('geopotential')/9.80665;T=get('temperature');Q=get('specific_humidity')
        U=get('u_component_of_wind');V=get('v_component_of_wind')
        zl=Z[:,i,j];assert np.all(np.diff(zl,axis=0)>0)
        # Wind at a level at/above the terrain, or 200 m above the model surface.
        level=np.abs(zl-np.maximum(e,zl[0]+200)).argmin(0)
        u=U[level,i,j];v=V[level,i,j];spd=np.hypot(u,v);den=np.maximum(spd,.5)
        direction=(np.around(np.arctan2(-u,-v)*8/np.pi).astype(int)%16)
        h0=edge[k,direction];ht=top[k,direction]
        # 25 km upstream sample: resolvable by ERA5, with an independent local DEM rise.
        yi,xi=nearest(lat-25*v/den/111,lon-25*u/den/(111*np.cos(np.deg2rad(lat))))
        zu=Z[:,yi,xi];tu=T[:,yi,xi];qu=Q[:,yi,xi]
        zref=np.maximum(zu[0]+100,h0+100)
        a=np.abs(zu-zref).argmin(0);z0=zu[a,k];temp=tu[a,k];q=qu[a,k]
        # Standard-atmosphere pressure approximation; LCL via dewpoint depression.
        pr=1013.25*np.maximum(1-z0/44330,.01)**5.255
        vapor=np.maximum(q*pr/(.622+.378*q),.01)
        log=np.log(vapor/6.112);td=243.5*log/(17.67-log)+273.15
        lcl=z0+125*np.maximum(temp-td,0)
        invdt=np.diff(tu,axis=0)
        # First temperature-increasing interval above the sampled parcel, within 3 km.
        eligible=(zu[:-1]>=z0)&(zu[:-1]-z0<3000)&(invdt>=.2)
        cap=np.where(eligible,zu[:-1],np.inf).min(0)
        cap=np.minimum(cap,z0+5000)
        rise=np.maximum(e-h0,0);w=spd*rise/10000
        # Exposure and moisture flux are proxies, not resolved mass transport.
        out=pd.DataFrame(dict(station=s.station,utc=t,up_q=q*1000,up_flux=q*spd*1000,
           up_speed=spd,up_rise=rise,up_w=w,up_lcl_gap=e-lcl,up_cap_gap=cap-e,
           up_barrier=ht-e,up_saturated=(e>=lcl).astype(int),
           up_lift_moist=w*q*1000,up_blocked=(ht>cap).astype(int),
           up_cell_changed=((yi!=i)|(xi!=j)).astype(int)))
        assert np.isfinite(out.select_dtypes('number')).all().all()
        rows.append(out);print(month,t,len(out),flush=True)
    d=pd.concat(rows,ignore_index=True);d.to_csv(OUT/f'parcel_{month}.csv.gz',index=False)
    print('UPSTREAM COVERAGE',month,len(d),d.up_cell_changed.mean(),flush=True)
if __name__=='__main__':main(sys.argv[1])
