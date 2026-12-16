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
