"""Station-height features from model full levels, not fog labels."""
import numpy as np
from kiri.vertical import adjacent_interpolate
THERMO=["era5_lowest_temperature_K","era5_lowest_rh_water","era5_lowest_height_offset_m","era5_max_rh_near","era5_rh_at_2m"]
COVER=["era5_lowest_cloud_fraction","era5_cloud_fraction_near","era5_cloud_fraction_at_2m"]
LIQUID=["era5_lowest_lwc","era5_max_lwc_near","era5_lwc_at_2m","era5_nearest_liquid_level_offset_m","era5_max_iwc_near"]

def relative_humidity_water(p,t,q):
    p,t,q=np.broadcast_arrays(np.asarray(p,float),np.asarray(t,float),np.asarray(q,float))
    tc=t-273.15
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        rh=(p*q/(.622+.378*q))/(611.2*np.exp(17.67*tc/(tc+243.5)))
    return np.where((p>0)&(t>=200)&(t<=330)&(q>=0)&(q<.1)&np.isfinite(rh)&(rh<=2),rh,np.nan)

def feature_row(h,t,rh,lwc,iwc,cover,elev,max_gap=250):
    """Top to bottom; nearest model full level, actual 0-300m above station level
    centers, and interpolated height+2m where bracketed. Never extrapolate.
    Signed nearest-liquid offset retains below-station cases. No liquid level
    above the declared .01 g/m3 threshold gives NaN, not a fabricated height.
    """
    h,t,rh,lwc,iwc,cover=[np.asarray(x,float) for x in (h,t,rh,lwc,iwc,cover)]
    out={k:np.nan for k in THERMO+COVER+LIQUID}
    if any(x.shape!=h.shape for x in (t,rh,lwc,iwc,cover)) or h.ndim!=1 or len(h)<2:raise ValueError("profile shape")
    if not np.isfinite(elev) or not np.isfinite(h).all() or not np.all(np.diff(h)<0):return out
    near=(h>=elev)&(h<=elev+300)
    def mx(a):
        x=a[near&np.isfinite(a)]
        return float(x.max()) if x.size else np.nan
    def at(a):
        return float(adjacent_interpolate(h[::-1],a[::-1],np.array([elev+2]),max_gap_m=max_gap)[0])
    out.update(era5_lowest_temperature_K=t[-1],era5_lowest_rh_water=rh[-1],era5_lowest_height_offset_m=h[-1]-elev,
      era5_max_rh_near=mx(rh),era5_rh_at_2m=at(rh),era5_lowest_cloud_fraction=cover[-1],era5_cloud_fraction_near=mx(cover),
      era5_cloud_fraction_at_2m=at(cover),era5_lowest_lwc=lwc[-1],era5_max_lwc_near=mx(lwc),
      era5_lwc_at_2m=at(lwc),era5_max_iwc_near=mx(iwc))
    idx=np.flatnonzero(np.isfinite(lwc)&(lwc>=.01))
    if idx.size:
        j=idx[np.argmin(abs(h[idx]-elev))]
        out["era5_nearest_liquid_level_offset_m"]=h[j]-elev
    return out
