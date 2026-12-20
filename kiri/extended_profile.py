"""ERA5 L102--137 physical model prior and explicit vertical support diagnostics.
L137 half-level coefficients: ECMWF official table, rows 101--137.
"""
import numpy as np
from kiri.era5_physics import A,B,G,RD
from kiri.tile_query import query

LEVELS36=np.arange(102,138)
A36=np.r_[[
14898.453125,14173.324219,13427.769531,12668.257813,11901.339844,11133.304688,
10370.175781,9617.515625,8880.453125,8163.375,7470.34375,6804.421875,
6168.53125,5564.382813,4993.796875,4457.375,3955.960938,3489.234375],A]
B36=np.r_[[
.466003,.493800,.521619,.549301,.576692,.603648,.630036,.655736,.680643,
.704669,.727739,.749797,.770798,.790717,.809536,.827256,.843881,.859432],B]

def physics36(sp,t,q,l,i,geo):
    sp=np.asarray(sp,float);t,q,l,i,geo=map(lambda a:np.asarray(a,float),(t,q,l,i,geo))
    shape=(36,)+sp.shape
    if any(a.shape!=shape for a in (t,q,l,i,geo)):raise ValueError("expected 36 levels")
    shp=(37,)+(1,)*sp.ndim
    ph=A36.reshape(shp)+B36.reshape(shp)*sp
    dp=np.diff(ph,axis=0);p=(ph[1:]+ph[:-1])/2
    ok=(np.isfinite(sp)&(sp>20000)&(sp<110000))[None,...]&np.isfinite(dp)&(dp>0)
    tv=t*(1+.6077*q)
    rho=np.where(ok&(t>150)&(t<350)&(q>=0)&(q<.1),p/(RD*tv),np.nan)
    l=np.where(np.isfinite(l)&(l>=0)&(l<.1),l,np.nan)
    i=np.where(np.isfinite(i)&(i>=0)&(i<.1),i,np.nan)
    h=geo/G
    valid=np.isfinite(h).all(axis=0)&(np.diff(h,axis=0)<0).all(axis=0)
    h=np.where(valid[None,...],h,np.nan)
    # Approximate coarse model-ground height using hydrostatic thickness from
    # lowest full-level pressure to surface pressure; not a fine terrain model.
    with np.errstate(invalid="ignore",divide="ignore"):
        surface=h[-1]-RD*tv[-1]/G*np.log(sp/p[-1])
    surface=np.where(valid&ok[-1]&(surface<h[-1])&(h[-1]-surface<100),surface,np.nan)
    return dict(height_gpm=h,gridmean_lwc_g_m3=1000*l*rho,gridmean_iwc_g_m3=1000*i*rho,
        partial_lwp_g_m2=np.sum(np.where(ok,1000*l*dp/G,np.nan),axis=0),
        approx_model_ground_gpm=surface,valid_height_column=valid)

# Mutually exclusive reasons for direct full-level point query.
REASONS={0:"direct_bracket",1:"below_model_ground",2:"above_ground_below_lowest_full_level",
         3:"above_highest_full_level",4:"gap_or_missing_value",5:"invalid_profile"}

def query_with_reason(h,v,surface,z,max_gap=250.):
    """h ascending, v same shape. Direct values only on bracketed levels.
    Optional lowest-layer representative is separate from the direct query;
    never produce it below model ground. Not a validated point value."""
    h=np.asarray(h,float);v=np.asarray(v,float);z=np.asarray(z,float)
    if h.ndim!=1 or len(h)<2 or h.shape!=v.shape:raise ValueError("profile shape")
    direct=np.full(z.shape,np.nan,dtype="float32")
    reason=np.full(z.shape,5,dtype="uint8")
    if not np.isfinite(h).all() or np.any(np.diff(h)<=0) or not np.isfinite(surface) or surface>=h[0]:
        return direct,reason,direct.copy()
    ok=np.isfinite(z);reason[ok]=4
    reason[ok&(z<surface)]=1
    reason[ok&(z>=surface)&(z<h[0])]=2
    reason[ok&(z>h[-1])]=3
    direct=query(h,v,z,max_gap=max_gap)
    reason[np.isfinite(direct)]=0
    proxy=direct.copy()
    if np.isfinite(v[0]):proxy[reason==2]=v[0]
    return direct,reason,proxy
