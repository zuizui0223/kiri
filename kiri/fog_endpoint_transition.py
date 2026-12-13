"""Marginal endpoint transitions on synchronized observation edges.

The endpoints share start/end timestamps, not necessarily previous fog
states. Three-hour transitions are net changes, not uninterrupted spells.
"""
import numpy as np
from kiri.synchronous_fog_contrasts import HOURS

LAGS=(1,3)
TOL=1e-12
METRICS=("current","onset_flow","retained_flow","q01","q11","formation_component","retention_component","prior_state_component")
GATES={"all":(100,30,10),"q01":(100,30,10),"q11":(20,10,5)}

def valid_edges(a,b,lag):
    if lag not in LAGS:raise ValueError("lag")
    ya,yb,ta,tb=[np.asarray(v,float) for v in (a["fog"],b["fog"],a["time"],b["time"])]
    if any(v.shape!=(HOURS,) for v in (ya,yb,ta,tb)) or not np.isin(ya[np.isfinite(ya)],[0,1]).all() or not np.isin(yb[np.isfinite(yb)],[0,1]).all():
        raise ValueError("hour lattice")
    known=np.isfinite(ya)&np.isfinite(yb)&np.isfinite(ta)&np.isfinite(tb)&(abs(ta-tb)<=20)
    da=ta[lag:]-ta[:-lag];db=tb[lag:]-tb[:-lag]
    ok=known[lag:]&known[:-lag]&(abs(da-60*lag)<=20)&(abs(db-60*lag)<=20)
    return np.r_[np.zeros(lag,bool),ok]

def support(m,h,kind):
    n,d,b=GATES[kind]
    return bool(m.sum()>=n and len(np.unique(h[m]//24))>=d and len(np.unique(h[m]//240))>=b)

def counts(p,y,h):
    n=len(y);c=p==0;f=p==1
    result=dict(n=n,prior_clear=int(c.sum()),prior_fog=int(f.sum()),
        onset=int((c&(y==1)).sum()),retained=int((f&(y==1)).sum()),loss=int((f&(y==0)).sum()),
        q01_gate=support(c,h,"q01"),q11_gate=support(f,h,"q11"))
    return result

def vector(c):
    n,c0,c1,k0,k1=[c[k] for k in ("n","prior_clear","prior_fog","onset","retained")]
    return np.array([(k0+k1)/n,k0/n,k1/n,k0/c0 if c0 else np.nan,k1/c1 if c1 else np.nan,c1/n]) if n else np.full(6,np.nan)

def decomposition(a,b):
    """Symmetric algebraic decomposition on the SAME observed edge set."""
    x,y=vector(a),vector(b);d=x-y
    out=dict(zip(METRICS[:5],d[:5]))
    if np.isfinite(x).all() and np.isfinite(y).all():
        p=(x[5]+y[5])/2;q01=(x[3]+y[3])/2;q11=(x[4]+y[4])/2
        out.update(formation_component=(1-p)*d[3],retention_component=p*d[4],
                   prior_state_component=d[5]*(q11-q01))
        if not np.isclose(sum(out[k] for k in METRICS[5:]),d[0],atol=TOL,rtol=0):raise ValueError("state decomposition")
    else:out.update({k:np.nan for k in METRICS[5:]})
    if np.isfinite(d[0]) and not np.isclose(d[0],d[1]+d[2],atol=TOL,rtol=0):raise ValueError("flow decomposition")
    return out

def measure(a,b,lag,m):
    if m.shape!=(HOURS,) or (m&~valid_edges(a,b,lag)).any():raise ValueError("edge support")
    h=np.flatnonzero(m);pa,ya=a["fog"][h-lag],a["fog"][h];pb,yb=b["fog"][h-lag],b["fog"][h]
    x,y=counts(pa,ya,h),counts(pb,yb,h)
    d=decomposition(x,y)
    base=support(np.ones(len(h),bool),h,"all")
    q01=base and x["q01_gate"] and y["q01_gate"]
    q11=base and x["q11_gate"] and y["q11_gate"]
    onset_days=len(np.unique(h[((pa==0)&(ya==1))|((pb==0)&(yb==1))]//24))
    loss_days=len(np.unique(h[((pa==1)&(ya==0))|((pb==1)&(yb==0))]//24))
    gates={k:base for k in METRICS[:3]}|{"q01":q01,"q11":q11,**{k:q01 and q11 for k in METRICS[5:]}}
    # Resample ten-day blocks of common edges, preserving paired endpoints.
    # Raw counts per block are sufficient for all exact decompositions.
    cis={}
    if base:
        ids,ix=np.unique(h//240,return_inverse=True)
        def block_counts(p,v):
            return np.array([np.bincount(ix,weights=z,minlength=len(ids)) for z in (np.ones(len(h)),p==0,p==1,(p==0)&(v==1),(p==1)&(v==1))]).T
        A,B=block_counts(pa,ya),block_counts(pb,yb)
        rng=np.random.default_rng(76);j=rng.integers(0,len(ids),size=(1000,len(ids)))
        def vectors(C):
            n,c,f,on,ret=C[j].sum(axis=1).T
            return np.column_stack([(on+ret)/n,on/n,ret/n,
              np.divide(on,c,out=np.full(len(n),np.nan),where=c>0),
              np.divide(ret,f,out=np.full(len(n),np.nan),where=f>0),f/n])
        u,v=vectors(A),vectors(B);z=u-v
        p=(u[:,5]+v[:,5])/2
        vals=np.column_stack([z[:,:5],(1-p)*z[:,3],p*z[:,4],z[:,5]*((u[:,4]+v[:,4]-u[:,3]-v[:,3])/2)])
        for k,col in zip(METRICS,vals.T):
            q=col[np.isfinite(col)]
            if gates[k] and len(q)>=900:cis[k]=np.quantile(q,[.025,.975]).tolist()
    return dict(edges=len(h),days=len(np.unique(h//24)),blocks=len(np.unique(h//240)),onset_days=onset_days,loss_days=loss_days,
        **{"a_"+k:v for k,v in x.items()},**{"b_"+k:v for k,v in y.items()},metrics={k:dict(delta=float(d[k]) if np.isfinite(d[k]) else None,
        gate=bool(gates[k]),event_gate=bool(onset_days>=5 if k=="q01" else loss_days>=5 if k=="q11" else True),
        block95=cis.get(k)) for k in METRICS})
