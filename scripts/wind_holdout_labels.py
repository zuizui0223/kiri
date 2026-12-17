"""Native GOES East CONUS cloud mask and ERA5 collocation."""
import sys,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Proj
from scripts.goes_station_top import list_scan,BASE,get,session
from scripts.era5_physical_field import SURFACE

boxes=[(34,36,-84,-82),(37,39,-81,-79),(40,42,-79,-77),(43,45,-73,-71)]
ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
names=["total_cloud_cover","low_cloud_cover","2m_temperature","2m_dewpoint_temperature","10m_u_component_of_wind","10m_v_component_of_wind"]
print("FIELDS",[k for k in names if k not in ds],flush=True)
assert all(k in ds for k in names)
s=session()
Path("data").mkdir(exist_ok=True)
def acquire(ts):
    rec=list_scan(s,"ABI-L2-ACMC",ts)
    assert rec
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"mask.nc"
        path.write_bytes(get(s,BASE+"/"+rec["key"]).content)
        with xr.open_dataset(path,decode_times=False) as d:
            print(rec["key"],list(d.data_vars)[:14],d.BCM.attrs,d.DQF.attrs,flush=True)
            a=d.goes_imager_projection.attrs
            h=a["perspective_point_height"]
            proj=Proj(proj="geos",h=h,lon_0=a["longitude_of_projection_origin"],sweep="x",a=a["semi_major_axis"],b=a["semi_minor_axis"])
            x,y=d.x.values*h,d.y.values*h
            bcm=d.BCM.values
            dq=d.DQF.values
            parts=[]
            for i,(south,north,west,east) in enumerate(boxes):
                cx,cy=proj((west+east)/2,(south+north)/2)
                ix,iy=np.meshgrid(np.where(abs(x-cx)<210000)[0],np.where(abs(y-cy)<210000)[0])
                lon,lat=proj(x[ix],y[iy],inverse=True)
                good=(lon>=west)&(lon<east)&(lat>=south)&(lat<north)
                row,col=iy[good],ix[good]
                parts.append(pd.DataFrame(dict(box=i,row=row,col=col,lat=lat[good],lon=lon[good],mask_value=bcm[row,col],dq=dq[row,col])))
    f=pd.concat(parts,ignore_index=True)
    f["ilat"]=np.rint(f.lat*4).astype(int)
    f["ilon"]=np.rint(f.lon*4).astype(int)
    iy=np.rint((90-f.ilat/4)*4).to_numpy(int)
    ix=f.ilon.to_numpy(int)%1440
    np.testing.assert_allclose(ds.latitude.values[iy],f.ilat/4)
    np.testing.assert_allclose(ds.longitude.values[ix],360+f.ilon/4)
    for k in names:
        f[k]=ds[k].sel(time=ts.tz_localize(None).to_datetime64()).transpose("latitude","longitude").values[iy,ix]
    f["slot"]=ts.strftime("%Y%m%d")
    f["scan"]=rec["key"]
    f.to_csv("data/"+ts.strftime("%Y%m%d")+".csv.gz",index=False)
    print("OK",ts,len(f),f.dq.value_counts().to_dict(),flush=True)

dates=[pd.Timestamp(year=y,month=m,day=j,hour=18,tz="UTC") for y,days in [(2024,[3,21,27])] for m in range(1,13) for j in days]
for t in dates[int(sys.argv[1])::6]:
    acquire(t)

from scripts.goes_station_top import list_scan,session,parse_stamp,get,BASE
import pandas as pd,numpy as np,xarray as xr,re,tempfile
from pathlib import Path
from pyproj import Proj
s=session()
Path("out").mkdir(exist_ok=True)
files=sorted(Path("data").glob("*.csv.gz"))
assert len(files)==6
for file in files:
    q=pd.read_csv(file)
    anchor=parse_stamp(re.search(r"_s(\d+)",q.scan.iloc[0])[1])
    slot=pd.to_datetime(file.name[:8],utc=True)+pd.Timedelta(hours=18)
    for product,var in [("ABI-L2-ACTPC","Phase"),("ABI-L2-ACHAC","HT")]:
        rec=list_scan(s,product,slot,anchor)
        if not rec and var=="HT":rec=list_scan(s,"ABI-L2-ACHAF",anchor+pd.Timedelta(seconds=75))
        assert rec,(product,slot)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"scan.nc"
            path.write_bytes(get(s,BASE+"/"+rec["key"]).content)
            with xr.open_dataset(path,decode_times=False) as d:
                a=d.goes_imager_projection.attrs
                h=a["perspective_point_height"]
                proj=Proj(proj="geos",h=h,lon_0=a["longitude_of_projection_origin"],sweep="x",a=a["semi_major_axis"],b=a["semi_minor_axis"])
                r,c=q.row.to_numpy(),q.col.to_numpy()
                if var=="HT":
                    x,y=proj(q.lon.to_numpy(),q.lat.to_numpy())
                    c=np.rint((x/h-d.x.values[0])/np.median(np.diff(d.x.values))).astype(int)
                    r=np.rint((y/h-d.y.values[0])/np.median(np.diff(d.y.values))).astype(int)
                    q["delta_s"]=(pd.Timestamp(rec["mid"])-anchor).total_seconds()-75
                lon,lat=proj(d.x.values[c]*h,d.y.values[r]*h,inverse=True)
                err=np.hypot((lon-q.lon)*np.cos(np.deg2rad(lat)),lat-q.lat)*111
                print("MATCH",var,err.max(),flush=True)
                assert err.max()<(15 if var=="HT" else .1)
                q[var+"distance"]=err
                print(rec["key"],d[var].attrs.get("flag_meanings"),d.DQF.attrs.get("flag_meanings"),flush=True)
                if var=="HT":assert d.HT.attrs["units"] in ["m","meter","meters"]
                q[var]=d[var].values[r,c]
                q[var+"q"]=d.DQF.values[r,c]
                q[var+"scan"]=rec["key"]
    q.to_csv(Path("out")/file.name,index=False)
