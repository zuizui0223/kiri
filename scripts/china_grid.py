from pathlib import Path
import sys,os,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
def area():
    import slope_japan as sj
    sj.W,sj.N,sj.NR,sj.NC=101.,39.,3000,2400
    return sj
if __name__=='__main__' and sys.argv[1]=='grid':
    sj=area()
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='3')
    a=pd.read_csv('inv/inventory.csv',dtype={'id':str})
    a=a[(a.CTRY.isin(['CH','CN']))&a.lon.between(101,113)&a.lat.between(24,39)&(a.elev>=200)].copy()
    z=np.zeros((3000,2400),np.float32)
    with ThreadPoolExecutor(5) as pool:
        for (n,w),v in pool.map(sj.demtile,sorted(set((int(r.lat+dy),int(r.lon+dx)) for r in a.itertuples() for dy in [-.45,0,.45] for dx in [-.45,0,.45]))):
            if v is not None:z[(38-n)*200:(39-n)*200,(w-101)*200:(w-100)*200]=v

    from scipy.spatial import cKDTree
    i,j=np.where(z>0)
    dist,ix=cKDTree(np.c_[sj.latc(i),sj.lonc(j)*.81]).query(np.c_[a.lat,a.lon*.81])
    a['km']=dist*111;a['i']=i[ix];a['j']=j[ix];a['ground']=z[i[ix],j[ix]]
    a['box']=(a.lat//2).astype(int).astype(str)+'_'+(a.lon//2).astype(int).astype(str)
    a=a[(a.km<=2)&a.elev.notna()].reset_index(drop=True)
    a['cell']=a.index
    mask=np.zeros_like(z,bool)
    for r in a.itertuples():
        mask[max(0,r.i-85):r.i+86,max(0,r.j-85):r.j+86]=True
    i,j=np.where((z>0)&mask)
    print(a[['station','elev','km','ground','box']].to_string(index=False),len(i))
    assert len(i)>50000
    Path('out').mkdir(exist_ok=True)
    a.to_csv('out/grid.csv',index=False)
    np.savez_compressed('out/px.npz',i=i,j=j,z=z[i,j])
    sys.exit()
def era(month,part):
    import xarray as xr,time
    from concurrent.futures import ThreadPoolExecutor
    s=pd.read_csv("p/grid.csv").groupby("cell",as_index=False).agg(dict(lat="mean",lon="mean",elev="mean"))
    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
    ii=np.abs(ds.latitude.values[:,None]-s.lat.to_numpy()).argmin(0)
    jj=np.abs(ds.longitude.values[:,None]-s.lon.to_numpy()).argmin(0)
    k=np.arange(len(s));e=s.elev.to_numpy()
    def one(t):
        def get(v):
            for a in range(5):
                try:return ds[v].sel(time=t.floor("h").to_datetime64(),hybrid=np.arange(88,138)).transpose("hybrid","latitude","longitude").values[:,ii,jj].astype(float)[::-1]
                except Exception:
                    if a==4:raise
                    time.sleep(2+a)
        z=get("geopotential")/9.80665
        temp=get("temperature")-273.15
        q=get("specific_humidity")
        liquid=get("specific_cloud_liquid_water_content")*1e3
        omega=get("vertical_velocity")
        pressure=1013.25*(1-z/44330)**5.255
        rh=np.clip(q*pressure/(.622+.378*q)/(6.112*np.exp(17.67*temp/(temp+243.5))),0,1.1)
        cc=get("fraction_of_cloud_cover")
        data=dict(utc=t,cell=s.cell,upper=np.nanmax(np.where((z>=4000)&(z>=e+3000),cc,np.nan),axis=0))
        for name,mask in [("low",(z>=e)&(z<e+2000))]:
            masked=lambda x:np.where(mask,x,np.nan)
            data[name+"_lwc"]=np.nanmax(masked(liquid),axis=0)
            data[name+"_rh"]=np.nanmax(masked(rh),axis=0)
            data[name+"_omega"]=np.nanmean(masked(omega),axis=0)
        return pd.DataFrame(data)
    times=[pd.Timestamp(y,m,day)+pd.Timedelta(hours=[0,2,4,7][(u+m+y)%4]) for y in (2024,2025) for m in range(5,11) for u,day in enumerate([3,7,11,15,19,23,26,28])][part::12]
    with ThreadPoolExecutor(2) as ex:
        d=pd.concat(ex.map(one,times),ignore_index=True)
    print(d.describe())
    Path('out').mkdir(exist_ok=True)
    d.to_csv(f"out/part_{part}.csv.gz",index=False)
if __name__=='__main__':era(None,int(sys.argv[1]))
