"""Exact calendar-weighted partition of recurring observed fog contrasts.

Solar regimes describe astronomical illumination, not radiation or activity.
Partition contributions preserve the full common-report denominator.
"""
import numpy as np
from kiri.synchronous_fog_contrasts import HOURS,DAYS,MONTH,WEIGHTS

REGIMES=("day","night","other")
QUARTERS=("DJF","MAM","JJA","SON")
MIN_HOURS=100
MIN_DAYS=30
MIN_BLOCKS=10

def weights(m,minimum=10):
    m=np.asarray(m,bool)
    if m.shape!=(HOURS,):raise ValueError("hour mask")
    n=m.reshape(DAYS,4,6).sum(axis=2)
    c=np.array([np.sum(n[MONTH==j]>0,axis=0) for j in range(12)])
    gate=bool((c>=minimum).all())
    if not gate:return None,int(c.min())
    d=np.divide(WEIGHTS.reshape(12,4)[MONTH],c[MONTH]*n,
                out=np.zeros((DAYS,4),float),where=n>0)
    w=np.repeat(d.reshape(-1),6)*m
    if not np.isclose(w.sum(),1.,atol=1e-12,rtol=0):raise ValueError("calendar weight sum")
    return w,int(c.min())

def partitions(sun_a,sun_b):
    a,b=np.asarray(sun_a,float),np.asarray(sun_b,float)
    if a.shape!=(HOURS,) or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("solar lattice")
    day=(a>=10)&(b>=10);night=(a<=-5)&(b<=-5)
    reg={"day":day,"night":night,"other":~(day|night)}
    month=np.repeat(MONTH,24)+1
    quarters={k:np.isin(month,v) for k,v in zip(QUARTERS,((12,1,2),(3,4,5),(6,7,8),(9,10,11)))}
    out={"annual":{"all":np.ones(HOURS,bool)},"solar":reg,"season":quarters,
         "joint":{f"{q}_{r}":x&y for q,x in quarters.items() for r,y in reg.items()}}
    for v in out.values():
        if not np.equal(np.stack(list(v.values())).sum(axis=0),1).all():raise ValueError("partition")
    return out

def evaluate(a,b,sun_a,sun_b):
    for q in (a,b):
        if any(np.asarray(q[k]).shape!=(HOURS,) for k in ("fog","time","visibility")):raise ValueError("report lattice")
        y,v=q["fog"],q["visibility"]
        if not np.isin(y[np.isfinite(y)],[0,1]).all() or np.any((y==1)&(~np.isfinite(v)|(v>=1000))):
            raise ValueError("fog label definition")
    ta,tb=a["time"],b["time"];ya,yb=a["fog"],b["fog"];va,vb=a["visibility"],b["visibility"]
    sync=np.isfinite(ta)&np.isfinite(tb)&(abs(ta-tb)<=20)
    m=sync&np.isfinite(ya)&np.isfinite(yb)
    v=sync&np.isfinite(va)&np.isfinite(vb)
    fa,fb=(ya==1).astype(float),(yb==1).astype(float)
    la,lb=(va<1000).astype(float),(vb<1000).astype(float)
    supports={
      "known_fog":(m,{"fog":np.where(m,ya-yb,0.)}),
      "valid_visibility":(v,{"confirmed":fa-fb,"low_visibility":la-lb,"lower":fa-lb,"upper":la-fb})}
    parts=partitions(sun_a,sun_b);rows=[]
    for basis,(ok,metrics) in supports.items():
        w,min_days=weights(ok)
        total={k:float(np.dot(w,x)) for k,x in metrics.items()} if w is not None else {}
        for family,p in parts.items():
            group=[]
            for name,mask in p.items():
                h=np.flatnonzero(ok&mask);n=len(h);nd=len(np.unique(h//24));nb=len(np.unique(h//240))
                mass=float(w[mask].sum()) if w is not None else None
                gate=bool(w is not None and mass>0 and n>=MIN_HOURS and nd>=MIN_DAYS and nb>=MIN_BLOCKS)
                r=dict(basis=basis,partition=family,category=name,annual_gate=w is not None,observed_min_days=min_days,
                       hours=n,days=nd,blocks=nb,mass=mass,conditional_gate=gate)
                for k,x in metrics.items():
                    z=float(np.dot(w[mask],x[mask])) if w is not None else None
                    r[k+"_contribution"]=z
                    r[k+"_conditional"]=z/mass if gate else None
                group.append(r)
            if w is not None:
                for k,value in total.items():
                    if not np.isclose(sum(r[k+"_contribution"] for r in group),value,atol=1e-12,rtol=0):
                        raise ValueError("exact contribution identity")
            rows.extend(group)
    return rows
