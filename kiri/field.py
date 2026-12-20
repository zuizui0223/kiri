"""Evaluate a compact joint liquid-layer ensemble at requested heights.

Inputs are posterior draws supplied by an external retrieval, NOT generated here.
Column_id maps each fine cell to an atmospheric column. Within-column horizontal
cloud occurrence must be modeled upstream (e.g. a validated subcolumn assignment).
A shared column is NOT independent fine-resolution evidence. All active layers
in each draw must have known geometry and liquid/coverage state.
"""
import numpy as np

def query_liquid(base_m,top_m,active,known,column_id,z_m,weights=None,chunk=8192):
    """Weighted union occupancy of any liquid layer at height z.
    Arrays shape (draw, column, layer); active and known boolean. A known inactive
    layer means no liquid in that layer (not a missing retrieval). Unknown layers
    invalidate the draw only if no other known active layer already covers z.
    Returns probability conditional on resolved posterior mass AND bounds over
    unresolved draws. Bounds are missingness bounds, NOT credible intervals.
    The compact representation assumes horizontal layer state for the selected
    column/subcolumn; does not reconstruct unresolved horizontal boundaries.
    """
    b,t=np.asarray(base_m,float),np.asarray(top_m,float)
    a,k=np.asarray(active),np.asarray(known)
    if b.ndim!=3 or not all(x.shape==b.shape for x in (t,a,k)) or 0 in b.shape:
        raise ValueError("layer arrays must share nonempty draw,column,layer shape")
    if a.dtype!=bool or k.dtype!=bool:raise ValueError("boolean active and known required")
    if np.any(a&k&(~np.isfinite(b)|~np.isfinite(t)|(t<b))):
        raise ValueError("invalid known active layer geometry")
    c,z=np.broadcast_arrays(np.asarray(column_id),np.asarray(z_m,float))
    if not np.issubdtype(c.dtype,np.integer) or np.any((c<-1)|(c>=b.shape[1])):
        raise ValueError("invalid column id; -1 means outside support")
    if not isinstance(chunk,int) or chunk<1:raise ValueError("invalid chunk size")
    w=np.ones(b.shape[0],float) if weights is None else np.asarray(weights,float)
    if w.shape!=(b.shape[0],) or np.any(~np.isfinite(w)|(w<0)) or w.sum()<=0:
        raise ValueError("invalid posterior weights")
    w=(w/w.sum())[:,None];shape=z.shape;c=c.ravel();z=z.ravel()
    lo=np.full(z.shape,np.nan);hi=lo.copy();resolved=lo.copy();p=lo.copy()
    ids=np.flatnonzero((c>=0)&np.isfinite(z))
    for start in range(0,len(ids),chunk):
        ii=ids[start:start+chunk];cc=c[ii];zz=z[ii][None,:,None]
        covered=np.any(a[:,cc,:]&k[:,cc,:]&(b[:,cc,:]<=zz)&(zz<=t[:,cc,:]),axis=-1)
        unknown=np.any(~k[:,cc,:],axis=-1)&~covered
        mass=(w*covered).sum(axis=0);unresolved=(w*unknown).sum(axis=0)
        known_mass=(w*~unknown).sum(axis=0)
        lo[ii]=mass;hi[ii]=mass+unresolved;resolved[ii]=known_mass
        p[ii]=np.divide(mass,known_mass,out=np.full_like(mass,np.nan),where=known_mass>0)
    return {name:np.clip(x.reshape(shape),0,1) for name,x in
            {"probability_conditional":p,"lower":lo,"upper":hi,"resolved_mass":resolved}.items()}

class ExposureAccumulator:
    """Stream regular nonoverlapping scheduled slots; no 4-D dense raster.
    Supply already validated, calibrated probability at queried height. Raw
    geometry scores must not enter a released product. Missing stays unresolved.
    Optional posterior draw bounds are not a substitute for calibration.
    """
    def __init__(self,shape):
        self.shape=tuple(shape)
        self.expected=np.zeros(self.shape,float);self.valid=self.expected.copy()
        self.weather_only=self.expected.copy();self.fused=self.expected.copy()
        self.total=0.;self.last_end=None
    def update(self,p,source,start_hour,end_hour):
        p=np.asarray(p,float);s=np.asarray(source)
        if p.shape!=self.shape or s.shape!=self.shape:raise ValueError("shape mismatch")
        if not np.isfinite(start_hour+end_hour) or end_hour<=start_hour:raise ValueError("invalid interval")
        if self.last_end is not None and abs(start_hour-self.last_end)>1e-7:
            raise ValueError("gap/overlap: explicitly insert missing slots")
        if not np.isin(s,["fused","weather_only","unresolved"]).all():raise ValueError("invalid source")
        ok=np.isfinite(p)
        if np.any(np.isinf(p)|(ok&((p<0)|(p>1)))) or np.any(ok!=(s!="unresolved")):
            raise ValueError("invalid probability or support")
        h=end_hour-start_hour
        self.expected+=np.where(ok,p,0)*h;self.valid+=ok*h
        self.weather_only+=(s=="weather_only")*h;self.fused+=(s=="fused")*h
        self.total+=h;self.last_end=end_hour
    def finish(self):
        if self.total<=0:raise ValueError("no slots")
        ratio=lambda a,b:np.divide(a,b,out=np.full(self.shape,np.nan),where=np.broadcast_to(b,self.shape)>0)
        return {"frequency_conditional":ratio(self.expected,self.valid),
                "expected_contact_hours_resolved":self.expected.copy(),
                "valid_hours":self.valid.copy(),"scheduled_hours":np.full(self.shape,self.total),
                "coverage":self.valid/self.total,
                "weather_only_share_of_resolved":ratio(self.weather_only,self.valid),
                "fused_share_of_resolved":ratio(self.fused,self.valid),
                "lower_frequency":self.expected/self.total,
                "upper_frequency":(self.expected+self.total-self.valid)/self.total}
