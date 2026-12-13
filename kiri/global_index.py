"""Stable native ERA5 quarter-degree column IDs, independent of source array order."""
import re
import numpy as np
DEM_PATTERN=r"Copernicus_DSM_COG_30_([NS])(\d{2})_00_([EW])(\d{3})_00_DEM"
WC_PATTERN=r"ESA_WorldCover_10m_2021_v200_([NS])(\d{2})([EW])(\d{3})_Map\.tif"
def decode(groups):
    a,b,c,d=groups
    return int(d)*(1 if c=="E" else -1),int(b)*(1 if a=="N" else -1)
def tile_keys(txt,pattern):
    return sorted({(w,s) for g in re.findall(pattern,txt) for w,s in [decode(g)] if -180<=w<180 and -90<=s<90})
def native_ids(lon,lat):
    lon,lat=np.broadcast_arrays(np.asarray(lon,float),np.asarray(lat,float))
    if np.any(~np.isfinite(lon+lat)|(lat<-90)|(lat>90)):raise ValueError("invalid geography")
    y=np.floor((lat+90)*4+.5).astype(np.int64)
    x=np.floor(lon*4+.5).astype(np.int64)%1440
    return y*1440+x
def native_coords(ids):
    ids=np.asarray(ids,dtype=np.int64)
    if np.any((ids<0)|(ids>=721*1440)):raise ValueError("invalid column ID")
    y,x=np.divmod(ids,1440)
    return x/4,y/4-90
def tile_native_ids(w,s):
    if not -180<=w<180 or not -90<=s<90:raise ValueError("invalid tile")
    x,y=np.meshgrid(w+np.arange(5)/4,s+np.arange(5)/4)
    return np.unique(native_ids(x,y))
def wc_origin(w,s):
    return w//3*3,s//3*3
