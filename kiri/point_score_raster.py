"""Streaming point-height model score diagnostics; not an ecology-ready probability."""
import numpy as np
import pandas as pd
from kiri.extended_contact import POINT
from kiri.tile_query import query
from scripts.weather_only_transfer import predict

def point_fields(h,rh,c,lwc,ground,target):
    target=np.asarray(target,float)
    h=np.asarray(h,float)
    if not np.isfinite(ground) or not np.isfinite(h).all() or ground>=h[0] or not np.all(np.diff(h)>0):
        return np.full((len(target),3),np.nan)
    v=np.column_stack([query(h,x,target,max_gap=250.) for x in (rh,c,lwc)]).astype(float)
    good=np.isfinite(v).all(axis=1)&(target>=ground)&(v[:,0]>=0)&(v[:,0]<=2)&(v[:,1]>=0)&(v[:,1]<=1)&(v[:,2]>=0)
    v[~good]=np.nan
    return v

def score_cached(obj,v):
    """Exact HGB bin-equivalence acceleration, with deterministic direct check.

    No height rounding. A tree split uses a numeric threshold of its fitted
    bin mapper; same bins imply same terminal leaves. Pinned sklearn version.
    Verify every call on up to 257 exact input rows, fail on disagreement.
    """
    v=np.asarray(v,float)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or obj["features"]!=POINT:
        raise ValueError("invalid point features")
    if not len(v):return np.array([],float),0,0.
    mapper=obj["model"]._bin_mapper
    # Noncategorical finite input only, same thresholds as unbinned HGB splits.
    if len(mapper.bin_thresholds_)!=3 or np.any(mapper.is_categorical_):
        raise ValueError("unexpected HGB feature bins")
    code=np.zeros(len(v),np.int64)
    for i,t in enumerate(mapper.bin_thresholds_):
        code=code*256+np.searchsorted(t,v[:,i],side="left")
    _,first,inv=np.unique(code,return_index=True,return_inverse=True)
    p=predict(obj,pd.DataFrame(v[first],columns=POINT))[inv]
    check=np.unique(np.linspace(0,len(v)-1,min(len(v),257),dtype=int))
    exact=predict(obj,pd.DataFrame(v[check],columns=POINT))
    err=float(np.max(np.abs(exact-p[check])))
    if err>1e-12:raise ValueError("HGB cache disagrees with exact prediction")
    return p,len(first),err

class Accumulator:
    def __init__(self,n):
        self.n=np.zeros(n,np.uint16);self.sum=np.zeros(n,float)
        self.cloud=np.zeros(n,float);self.lwc=np.zeros(n,float);self.wet=np.zeros(n,np.uint16);self.slots=0
    def update(self,v,p):
        v=np.asarray(v,float);p=np.asarray(p,float)
        if v.shape!=(len(self.n),3) or p.shape!=self.n.shape:raise ValueError("accumulator shape")
        good=np.isfinite(v).all(axis=1)
        if not np.array_equal(good,np.isfinite(p)) or np.any((p[good]<0)|(p[good]>1)):raise ValueError("support mismatch")
        self.slots+=1;self.n+=good
        self.sum+=np.where(good,p,0.);self.cloud+=np.where(good,v[:,1],0.)
        self.lwc+=np.where(good,v[:,2],0.);self.wet+=good&(v[:,2]>=.01)
    def bands(self):
        div=lambda x:np.divide(x,self.n,out=np.full(self.n.shape,np.nan,float),where=self.n>0)
        if self.slots==0:
            return {k:np.full(self.n.shape,np.nan) for k in ("scheduled_night_slots","supported_night_slots","direct_coverage","mean_supported_score","score_lower","score_upper","mean_model_cloud_fraction","mean_gridmean_lwc_g_m3","lwc_ge001_fraction_supported")}
        return dict(scheduled_night_slots=np.full(self.n.shape,self.slots),supported_night_slots=self.n,
            direct_coverage=self.n/self.slots,mean_supported_score=div(self.sum),score_lower=self.sum/self.slots,
            score_upper=(self.sum+self.slots-self.n)/self.slots,mean_model_cloud_fraction=div(self.cloud),
            mean_gridmean_lwc_g_m3=div(self.lwc),lwc_ge001_fraction_supported=div(self.wet))
