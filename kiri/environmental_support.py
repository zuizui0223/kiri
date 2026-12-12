"""Training-only environmental support diagnostic, not a probabilistic model.

Distances use physically scaled model features and explicit missing indicators.
Nearest distinct spatial blocks, excluding the query's block, avoid counting
many measurements at one station as independent environmental support.
"""
import numpy as np
from scipy.spatial import cKDTree

GROUPS={
    "surface": {"surface_t_K":5., "surface_depression_K":2., "wind10_ms":2.,
                "solar_hour_sin":1., "solar_hour_cos":1.},
    "vertical_geometry": {"era5_lowest_height_offset_m":100., "stability_proxy_K":2.},
    "thermodynamics": {"era5_lowest_temperature_K":5., "era5_lowest_rh_water":.2,
                       "era5_max_rh_near":.2, "era5_rh_at_2m":.2},
    "cloud_fraction": {"era5_lowest_cloud_fraction":.2, "era5_cloud_fraction_near":.2,
                       "era5_cloud_fraction_at_2m":.2},
    "condensate": {"era5_lowest_lwc":1., "era5_max_lwc_near":1.,
                  "era5_lwc_at_2m":1., "era5_nearest_liquid_level_offset_m":100.,
                  "era5_max_iwc_near":1.}
}
MASS={"era5_lowest_lwc","era5_max_lwc_near","era5_lwc_at_2m","era5_max_iwc_near"}
FEATURES=[f for g in GROUPS.values() for f in g]

def transform_column(x,name):
    x=np.asarray(x,float).copy()
    x[~np.isfinite(x)]=np.nan
    if name in MASS:
        x[x<0]=np.nan
        x=np.log1p(x/.01)
    return x

def fit_scaler(d):
    params={}
    for group,fs in GROUPS.items():
        for f,floor in fs.items():
            a=transform_column(d[f],f);a=a[np.isfinite(a)]
            if len(a):
                lo,med,hi=np.quantile(a,[.05,.5,.95])
            else:lo=med=hi=0.
            params[f]=dict(group=group,n_finite=len(a),median=float(med),scale=float(max(hi-lo,floor)),
                           q05=float(lo),q95=float(hi),floor=floor)
    return params

def embed(d,params):
    columns=[]
    for group,fs in GROUPS.items():
        weight=1./np.sqrt(len(GROUPS)*len(fs))
        for f in fs:
            r=params[f];a=transform_column(d[f],f);ok=np.isfinite(a)
            z=np.where(ok,(a-r["median"])/r["scale"],0.)
            columns.extend([z*weight,(~ok).astype(float)*weight])
    out=np.column_stack(columns)
    if not np.isfinite(out).all():raise ValueError("nonfinite support embedding")
    return out

def block_distances(train,train_blocks,query,query_blocks,k=3):
    a=np.asarray(train,float);b=np.asarray(query,float)
    x=np.asarray(train_blocks,str);y=np.asarray(query_blocks,str)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(x)!=len(a) or len(y)!=len(b):
        raise ValueError("support array shape")
    blocks=np.unique(x)
    if len(blocks)<k+1:raise ValueError("too few distinct training blocks")
    # One minimum distance per distinct training block, not per observation.
    # Keep only k best as we stream over blocks to bound memory.
    best=np.full((len(b),k),np.inf)
    for key in blocks:
        q=cKDTree(a[x==key]).query(b,k=1,workers=1)[0]
        q[y==key]=np.inf
        best=np.partition(np.column_stack([best,q]),k-1,axis=1)[:,:k]
    out=np.max(best,axis=1)
    if not np.isfinite(out).all():raise ValueError("insufficient other-block support")
    return out

def thresholds(calibration_distances):
    d=np.asarray(calibration_distances,float)
    if not len(d) or not np.isfinite(d).all() or (d<0).any():raise ValueError("invalid calibration support")
    return {"q90":float(np.quantile(d,.90)),"q95":float(np.quantile(d,.95)),"q99":float(np.quantile(d,.99))}
