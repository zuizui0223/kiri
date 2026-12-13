"""Pure numerical helpers for satellite diagnostics; no optional I/O imports."""
import numpy as np
from sklearn.metrics import roc_auc_score

def solar_elevation(slot,lon,lat):
    # Approximate astronomical illumination, not measured radiation.
    g=2*np.pi/365*(slot.dayofyear-1+(slot.hour+slot.minute/60-12)/24)
    eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
    ha=np.deg2rad((slot.hour*60+slot.minute+slot.second/60+eq+4*np.asarray(lon))/4-180)
    p=np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(ha),-1,1)))
def concordance(d,features):
    # Each mixed-label native ERA5 column/time contributes one equally weighted AUC.
    out=[]
    for _,g in d.groupby(["slot","era5_native_lat","era5_native_lon"]):
        if g.fog.nunique()!=2:continue
        out.append({f:float(roc_auc_score(g.fog,g[f])) for f in features})
    return dict(mixed_column_times=len(out),mean_auc={f:float(np.mean([r[f] for r in out])) for f in features} if out else {})
