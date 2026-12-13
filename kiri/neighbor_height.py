"""Adjacent-column support candidates, not terrain-downscaled local weather."""
import numpy as np

def stencil(i,j,ny,nx):
    if not (0<=i<ny and 0<=j<nx and nx>=3):raise ValueError("grid index")
    return [(a,b%nx) for a in range(max(0,i-1),min(ny,i+2))
            for b in (j-1,j,j+1)]

def distance_km(lat,lon,ys,xs):
    p=np.deg2rad(float(lat));q=np.deg2rad(np.asarray(ys,float))
    d=np.deg2rad((np.asarray(xs,float)-lon+180)%360-180)
    u=np.sin((p-q)/2)**2+np.cos(p)*np.cos(q)*np.sin(d/2)**2
    return 6371.*2*np.arcsin(np.sqrt(np.clip(u,0,1)))

def candidates(rows,target,max_km=50.):
    """Three predetermined neighbor-only summaries on identical support.

    Nearest in horizontal distance, closest modeled ground to target,
    and inverse-distance weighted mixture of point-height fields. None
    uses the observed fog label or extrapolates below a model surface.
    """
    ok=[r for r in rows if not r["center"] and r["reason"]=="direct_bracket"
        and np.isfinite(r["ground_gpm"]) and r["ground_gpm"]<=target
        and np.isfinite(r["distance_km"]) and 0<=r["distance_km"]<=max_km
        and np.isfinite([r[k] for k in ("rh","cover","lwc")]).all()]
    out=dict(neighbor_count=len(ok))
    for key in ("nearest","ground_match","idw"):
        for k in ("rh","cover","lwc","distance_km","ground_gpm"):out[key+"_"+k]=np.nan
    out["neighbor_lwc_min"]=out["neighbor_lwc_max"]=np.nan
    if not ok:return out
    a=min(ok,key=lambda r:(r["distance_km"],r["native_i"],r["native_j"]))
    b=min(ok,key=lambda r:(abs(target-r["ground_gpm"]),r["distance_km"],r["native_i"],r["native_j"]))
    for name,r in (("nearest",a),("ground_match",b)):
        for k in ("rh","cover","lwc","distance_km","ground_gpm"):out[name+"_"+k]=float(r[k])
    w=np.array([1/max(r["distance_km"],1.)**2 for r in ok]);w/=w.sum()
    for k in ("rh","cover","lwc","distance_km","ground_gpm"):out["idw_"+k]=float(np.dot(w,[r[k] for r in ok]))
    out["neighbor_lwc_min"]=float(min(r["lwc"] for r in ok))
    out["neighbor_lwc_max"]=float(max(r["lwc"] for r in ok))
    return out
