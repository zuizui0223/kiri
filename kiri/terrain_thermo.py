"""Explicit near-surface terrain sensitivity models; NOT liquid or fog retrieval."""
import numpy as np
from kiri.era5_physics import G,RD

def es_water(t):
    t=np.asarray(t,float);c=t-273.15
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        e=611.2*np.exp(17.67*c/(c+243.5))
    return np.where((t>=200)&(t<=330),e,np.nan)

def dewpoint(e):
    e=np.asarray(e,float)
    with np.errstate(divide="ignore",invalid="ignore"):
        x=np.log(e/611.2);t=273.15+243.5*x/(17.67-x)
    return np.where((e>0)&(t>=200)&(t<=330),t,np.nan)

def candidates(t,rh,dz,max_abs_dz=500):
    """t/RH at lowest model-level center, dz = target minus center (m).
    Baseline, fixed environmental lapse, fixed dewpoint lapse, hydrostatic
    constant mixing ratio. Last two are hypothetical local moisture closures.
    No condensation adjustment or claim of valley cold-air pooling."""
    t,rh,dz=np.broadcast_arrays(np.asarray(t,float),np.asarray(rh,float),np.asarray(dz,float))
    ok=np.isfinite(t)&np.isfinite(rh)&(rh>0)&(rh<=2)&np.isfinite(dz)&(abs(dz)<=max_abs_dz)
    e=rh*es_water(t);td=dewpoint(e)
    corrected_t=t-.0065*dz
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        e_h=e*np.exp(-G*dz/(RD*(t+corrected_t)/2))
    pairs={"raw":(t,td),"lapse_const_rh":(corrected_t,dewpoint(rh*es_water(corrected_t))),
           "lapse_dewpoint":(corrected_t,td-.0018*dz),
           "lapse_mixing_ratio":(corrected_t,dewpoint(e_h))}
    return {name:{"t_K":np.where(ok,x,np.nan),"td_K":np.where(ok,y,np.nan),
        "rh_water":np.where(ok,es_water(y)/es_water(x),np.nan),
        "depression_K":np.where(ok,x-y,np.nan)} for name,(x,y) in pairs.items()}
