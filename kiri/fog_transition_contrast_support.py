"""Synchronous transition contrasts on common prior weather support.

Unlike the annual estimand in V0.74, these are conditional differences
per observed eligible transition. No extrapolation to unobserved strata.
"""
import numpy as np
from kiri.fog_local_weather_balance import weather_masks,HOURS

MIN_EDGES=100
MIN_DAYS=30
MIN_BLOCKS=10
MIN_DISCORDANT_DAYS=5
STATES=("both_clear","both_fog","mixed","all")
MODES=("all_valid","weather_complete","weather_primary","weather_strict")

def masks(a,b):
    ya,yb=np.asarray(a["fog"],float),np.asarray(b["fog"],float)
    ta,tb=np.asarray(a["time"],float),np.asarray(b["time"],float)
    for y,t in ((ya,ta),(yb,tb)):
        if y.shape!=(HOURS,) or t.shape!=y.shape or not np.isin(y[np.isfinite(y)],[0,1]).all():
            raise ValueError("invalid report lattice")
    known=np.isin(ya,[0,1])&np.isin(yb,[0,1])&np.isfinite(ta)&np.isfinite(tb)&(abs(ta-tb)<=20)
    valid=known&np.r_[False,known[:-1]&(np.diff(ta)>=40)&(np.diff(ta)<=80)&(np.diff(tb)>=40)&(np.diff(tb)<=80)]
    pa,pb=np.r_[np.nan,ya[:-1]],np.r_[np.nan,yb[:-1]]
    state={"both_clear":(pa==0)&(pb==0),"both_fog":(pa==1)&(pb==1),"mixed":pa!=pb,"all":np.ones(HOURS,bool)}
    complete,w=weather_masks(a,b,1)
    mode={"all_valid":valid,"weather_complete":valid&complete,"weather_primary":valid&w["primary"],"weather_strict":valid&w["strict"]}
    if not np.array_equal(valid,(valid&state["both_clear"])|(valid&state["both_fog"])|(valid&state["mixed"])):
        raise ValueError("state partition")
    return state,mode

def measure(ya,yb,m):
    a,b=np.asarray(ya,float)[m],np.asarray(yb,float)[m]
    h=np.flatnonzero(m);days=h//24;blocks=days//10
    n=len(h);nd=len(np.unique(days));nb=len(np.unique(blocks))
    da=(a==1)&(b==0);db=(a==0)&(b==1);discord=da|db
    pos=int(da.sum());neg=int(db.sum());ed=len(np.unique(days[discord]))
    r=dict(edges=n,days=nd,blocks=nb,discordant_days=ed,a_only=pos,b_only=neg,
        both_positive=int(((a==1)&(b==1)).sum()),both_negative=int(((a==0)&(b==0)).sum()),
        support_gate=bool(n>=MIN_EDGES and nd>=MIN_DAYS and nb>=MIN_BLOCKS),
        event_gate=bool(ed>=MIN_DISCORDANT_DAYS),
        delta=float((pos-neg)/n) if n else None,block95=None)
    if r["support_gate"]:
        ids,idx=np.unique(blocks,return_inverse=True)
        counts=np.bincount(idx,minlength=len(ids));sums=np.bincount(idx,weights=a-b,minlength=len(ids))
        rng=np.random.default_rng(75)
        j=rng.integers(0,len(ids),size=(1000,len(ids)))
        x=sums[j].sum(axis=1)/counts[j].sum(axis=1)
        r["block95"]=np.quantile(x,[.025,.975]).tolist()
    return r

def evaluate(a,b):
    states,modes=masks(a,b);rows=[]
    for mode,m in modes.items():
        for state,s in states.items():
            r=measure(a["fog"],b["fog"],m&s)
            rows.append(dict(prior_state=state,weather_mode=mode,**r))
        z=rows[-4:]
        if sum(v["edges"] for v in z[:3])!=z[3]["edges"] or sum(v["a_only"]-v["b_only"] for v in z[:3])!=z[3]["a_only"]-z[3]["b_only"]:
            raise ValueError("transition decomposition")
    for state in STATES:
        v=[r["edges"] for r in rows if r["prior_state"]==state]
        if any(a<b for a,b in zip(v,v[1:])):raise ValueError("nested weather support")
    return rows
