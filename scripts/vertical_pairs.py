import h5py,glob,numpy as np,pandas as pd
def labels(path):
 with h5py.File(path) as f:
    get=lambda k:f[k][...]
    z=get("Obs/height")*1000
    e=get("Obs/elevation")
    land=e!=-9999
    e=np.maximum(e,0)
    rel=z-e[:,None]
    q=get("Retrieved/liquid_water_content")
    ice=get("Retrieved/ice_water_content")
    rain=get("Retrieved/rain_water_content")
    low=(rel>=500)&(rel<=2000)
    upper=(z>=4000)&(rel>=3000)
    valid=(get("Retrieved/convergence_status")==0)&(np.abs(get("Obs/Latitude"))<=65)&(get("Obs/CLOUDSAT_CALIOP_Colocation_Distance")>=0)
    valid&=(ice<1).all(1)&(rain<1).all(1)&(rain.max(1)<1e-6)
    valid&=(upper&(ice>1e-7)).sum(1)>=4
    print("with upper",valid.sum(),land[valid].sum(),"bad low",((q>=1)&low).any(1)[valid].sum())
    valid&=~(low&((q<0)|(q>=1)|~np.isfinite(q))).any(1)
    y=(low&(q>1e-6)).sum(1)>=2
    print("ok",valid.sum(),"positive",y[valid].sum(),"land",land[valid].sum(),"landpos",y[valid&land].sum())
    time=pd.to_datetime(get("Obs/time"),unit="s",origin=f["Obs/time"].attrs["units"].split("since ")[1])
    return pd.DataFrame(dict(utc=time,lat=get("Obs/Latitude"),lon=get("Obs/Longitude"),elev=e,land=land,low=y,station=np.arange(len(e))))[valid].reset_index(drop=True)

from pathlib import Path
import xarray as xr,time,sys
def collocate(s):
    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
    ii=np.rint((90-s.lat.to_numpy())*4).astype(int)
    jj=np.rint((s.lon.to_numpy()%360)*4).astype(int)%1440
    if ds.latitude.values[0]<0:ii=720-ii
    assert np.max(abs(ds.latitude.values[ii]-s.lat))<=.126
    assert np.max(abs((ds.longitude.values[jj]-s.lon+180)%360-180))<=.126
    e=s.elev.to_numpy()
    def one(t):
        def get(v):
            for a in range(4):
                try:return ds[v].sel(time=t.to_datetime64(),hybrid=np.arange(88,138)).transpose("hybrid","latitude","longitude").values[:,ii,jj].astype(float)[::-1]
                except Exception:
                    if a==3:raise
                    time.sleep(3)
        z=get("geopotential")/9.80665
        temp=get("temperature")-273.15
        q=get("specific_humidity")
        liquid=get("specific_cloud_liquid_water_content")*1e3
        omega=get("vertical_velocity")
        pressure=1013.25*(1-z/44330)**5.255
        rh=np.clip(q*pressure/(.622+.378*q)/(6.112*np.exp(17.67*temp/(temp+243.5))),0,1.1)
        data=dict(hour=t,station=s.station)
        for name,mask in [("low",(z>=e)&(z<e+2000)),("abs",z<3250),("free",(z>=e+500)&(z<e+2500))]:
            masked=lambda x:np.where(mask,x,np.nan)
            data[name+"_lwc"]=np.nanmax(masked(liquid),axis=0)
            data[name+"_rh"]=np.nanmax(masked(rh),axis=0)
            data[name+"_omega"]=np.nanmean(masked(omega),axis=0)
        return pd.DataFrame(data)

    return one(s.utc.iloc[0].floor("h")).merge(s,on="station",validate="1:1")
if __name__=="__main__":
    index=sys.argv[1]
    path=glob.glob("orbit/*.h5")[0]
    with h5py.File(path) as f:
        if "Retrieved/convergence_status" not in f:
            print("Excluded orbit without convergence flags or elevation",path)
            Path("colloc").mkdir(exist_ok=True)
            Path("colloc/excluded.txt").write_text(path)
            sys.exit(0)
    s=labels(path)
    s=s[~(s.lat.between(23,47)&s.lon.between(122,149))].copy()
    s["orbit"]=Path(path).name.split("_")[1]
    x=pd.concat([collocate(t) for _,t in s.groupby(s.utc.dt.floor("h"))])
    print(x.groupby("land").low.agg(["size","mean"]))
    Path("colloc").mkdir(exist_ok=True)
    x.to_csv(f"colloc/ccm_{index}.csv.gz",index=False)
