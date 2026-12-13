"""Fixed physical sensitivity to native surface elevation mismatch.

No local weather observations in predictors. Moisture closures are
hypothetical and capped at saturation, not a fog or deposition model.
"""
import numpy as np
from kiri.terrain_thermo import es_water,candidates

MODES=("raw","lapse_const_rh","lapse_dewpoint","lapse_mixing_ratio")
MAX_DZ=500.

def corrected_weather(t,td,dz):
    t,td,dz=np.broadcast_arrays(np.asarray(t,float),np.asarray(td,float),np.asarray(dz,float))
    good=np.isfinite(t)&np.isfinite(td)&np.isfinite(dz)&(abs(dz)<=MAX_DZ)&(t>=200)&(t<=330)&(td>=200)&(td<=330)&(td<=t+.5)
    with np.errstate(invalid="ignore",divide="ignore"):
        rh=es_water(td)/es_water(t)
    z=candidates(t,rh,dz,max_abs_dz=MAX_DZ)
    out={"raw":dict(t_K=np.where(good,t,np.nan),td_K=np.where(good,td,np.nan),depression_K=np.where(good,t-td,np.nan))}
    for name in MODES[1:]:
        x=z[name]["t_K"];y=z[name]["td_K"]
        # Identity at zero correction, including a small positive reported
        # supersaturation. For nonzero dz cap hypothetical dewpoint at T.
        y=np.where(dz==0,td,np.minimum(y,x))
        x=np.where(dz==0,t,x)
        ok=good&np.isfinite(x)&np.isfinite(y)&(x>=200)&(x<=330)&(y>=200)&(y<=330)
        out[name]=dict(t_K=np.where(ok,x,np.nan),td_K=np.where(ok,y,np.nan),depression_K=np.where(ok,x-y,np.nan))
    return out

def common_complete(table,n=1152):
    """Site-wide complete support across every fixed closure."""
    import pandas as pd
    keys=[k+"_"+v for k in MODES for v in ("t_K","td_K","depression_K")]
    if table.duplicated(["STATION","slot"]).any():raise ValueError("duplicate weather")
    ok=np.isfinite(table[keys+["wind_ms"]].to_numpy(float)).all(axis=1)
    counts=pd.DataFrame({"STATION":table.STATION,"ok":ok}).groupby("STATION").ok.agg(["sum","size"])
    return set(counts.index[(counts["sum"]==n)&(counts["size"]==n)])
