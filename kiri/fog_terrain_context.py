"""Static physical terrain context, with explicit source support.

A DEM-sampled native-cell mean is NOT ERA5 model orography.
"""
import numpy as np
from kiri.local_relief import offsets,summarize

LOCAL=("tpi_1000m","tpi_3000m","tpi_5000m","relief_1000m","relief_3000m","relief_5000m","percentile_1000m","percentile_3000m","percentile_5000m")
CELL=("station_minus_dsm_cell_m","dsm_cell_relief_m")
NATIVE=("station_minus_era5_ground_m",)
MIN_COVERAGE=.9

def native_center(lon,lat):
    return (float((np.floor(lon*4+.5)/4+180)%360-180),float(np.clip(np.floor(lat*4+.5)/4,-90,90)))

def sample_points(lon,lat):
    from pyproj import Geod
    x,y,r=offsets()
    a,b,_=Geod(ellps="WGS84").fwd(np.full(len(r),lon),np.full(len(r),lat),np.rad2deg(np.arctan2(x,y)),r)
    cx,cy=native_center(lon,lat)
    t=(np.arange(13)+.5)/13*.25-.125
    u,v=np.meshgrid(t,t)
    ca=(cx+u.ravel()+180)%360-180;cb=cy+v.ravel()
    return np.r_[a,ca],np.r_[b,cb],r

def context(z,r,lat,elevation):
    z=np.asarray(z,float);r=np.asarray(r,float);lat=np.asarray(lat,float)
    if len(z)!=len(r)+169 or len(lat)!=len(z):raise ValueError("point plan")
    local=z[:len(r)]
    center=float(local[r==0][0])
    q=summarize(local,r,center)
    q.update(dsm_center_m=center,dsm_minus_station_m=center-elevation,
             center_agreement=bool(np.isfinite(center) and abs(center-elevation)<=100))
    v=z[len(r):];ok=np.isfinite(v)
    q["cell_coverage"]=float(ok.mean())
    q["dsm_cell_mean_m"]=q["station_minus_dsm_cell_m"]=q["dsm_cell_relief_m"]=np.nan
    if ok.mean()>=MIN_COVERAGE:
        a=np.cos(np.deg2rad(lat[len(r):][ok]))
        if (a>0).all():
            mu=float(np.average(v[ok],weights=a))
            q.update(dsm_cell_mean_m=mu,station_minus_dsm_cell_m=float(elevation-mu),
                     dsm_cell_relief_m=float(np.quantile(v[ok],.9)-np.quantile(v[ok],.1)))
    q["local_gate"]=bool(q["center_agreement"] and all(np.isfinite(q[k]) for k in LOCAL))
    q["cell_gate"]=bool(all(np.isfinite(q[k]) for k in CELL))
    return q
