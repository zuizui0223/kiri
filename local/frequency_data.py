from pathlib import Path
import sys,time,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
out=Path("out")
out.mkdir(exist_ok=True)
part=int(sys.argv[1])
years=[2008,2013]
if part==8:
    def fetch(item):
        y,station=item
        f=f"{station}099999.csv"
        url=f"https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{f}"
        dest=out/f"{y}_{station}.csv"
        ret=subprocess.run(["curl","-fsL","--retry","2","--max-time","40",url,"-o",dest])
        if ret.returncode:
            dest.unlink(missing_ok=True)
            return
        a=pd.read_csv(dest,low_memory=False)
        if "AW1" not in a or "VIS" not in a:
            dest.unlink()
            return
        a=a[a.REPORT_TYPE.eq("FM-12") & a.DATE.str[11:].isin(["00:00:00","06:00:00"])]
        if len(a)<500:
            dest.unlink()
            return
        print(station,y,a.NAME.iloc[0],a.ELEVATION.median(),len(a))
        a[["DATE","VIS","AW1","LATITUDE","LONGITUDE","ELEVATION","NAME"]].to_csv(dest,index=False)
    stations=[47520,47570,47574,47575,47576,47582,47584,47585,47587,47588,47590,47592,47595,47597,47598,47600,47602,47604,47605,47606,47607,47610,47612,47615,47616,47617,47618,47620,47622,47624,47626,47629,47631,47636,47637,47638,47640,47646,47648,47649,47651,47653,47656,47684,47690]
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,[(y,s) for y in years for s in stations]))
    assert len(list(out.glob("*.csv")))>=8
else:
    import xarray as xr
    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={'token':'anon'})
    lat=np.arange(31,42.01,.25)
    lon=np.arange(129,143.01,.25)
    iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
    ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
    def get(t):
        for attempt in range(6):
            try:
                return np.stack([ds[k].sel(time=t).transpose("latitude","longitude").values[np.ix_(iy,ix)] for k in ["2m_temperature","2m_dewpoint_temperature"]])
            except Exception:
                if attempt==5:raise
                time.sleep(3*(attempt+1))
    for year in years:
        times=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",inclusive="left",freq="6h")
        times=times[times.hour.isin([0,6])].to_numpy("datetime64[h]")[part::8]
        with ThreadPoolExecutor(3) as pool:arr=np.stack(list(pool.map(get,times)))
        assert np.isfinite(arr).all()
        np.savez_compressed(out/f"rh{year}_{part}.npz",t=times,arr=arr,lat=lat,lon=lon)
        print(year,part,arr.shape)
