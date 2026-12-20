"""GOES fixed-grid ground-projected matching; no cloud parallax correction."""
import numpy as np
from pyproj import Proj

def ground_scan(lon,lat,attrs,max_zenith_deg=65.):
    lon,lat=np.broadcast_arrays(np.asarray(lon,float),np.asarray(lat,float))
    H=float(attrs["perspective_point_height"]);a=float(attrs["semi_major_axis"]);b=float(attrs["semi_minor_axis"])
    origin=float(attrs["longitude_of_projection_origin"])
    sweep=str(attrs["sweep_angle_axis"])
    if sweep not in ("x","y") or H<3e7 or not 6e6<a<7e6 or not 6e6<b<7e6:
        raise ValueError("unexpected satellite projection")
    p=Proj(proj="geos",h=H,lon_0=origin,a=a,b=b,sweep=sweep,units="m")
    x,y=p(lon,lat)
    # Approximate spherical viewing zenith; conservative limit below 70-degree
    # cloud-height algorithm domain. Not an exact ellipsoidal LZA.
    cospsi=np.cos(np.deg2rad(lat))*np.cos(np.deg2rad(lon-origin))
    r=(H+a)/a
    zen=np.rad2deg(np.arctan2(r*np.sqrt(np.maximum(0,1-cospsi*cospsi)),r*cospsi-1))
    ok=np.isfinite(x)&np.isfinite(y)&np.isfinite(zen)&(zen<=max_zenith_deg)
    return np.asarray(x)/H,np.asarray(y)/H,zen,ok

def nearest_axis(axis,target):
    a=np.asarray(axis,float);v=np.asarray(target,float)
    if a.ndim!=1 or len(a)<2 or not np.isfinite(a).all():raise ValueError("axis")
    delta=np.diff(a)
    if not (np.all(delta>0) or np.all(delta<0)):raise ValueError("nonmonotone axis")
    step=float(np.median(abs(delta)))
    if not np.allclose(abs(delta),step,rtol=.005,atol=1e-9):raise ValueError("irregular scan grid")
    idx=np.rint((v-a[0])/np.median(delta))
    idx=np.where(np.isfinite(idx),idx,0).astype(int)
    j=np.clip(idx,0,len(a)-1)
    ok=np.isfinite(v)&(idx==j)&(abs(a[j]-v)<=step*.501)
    return j,ok,step
