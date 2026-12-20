"""Streaming model-liquid diagnostics. Sample exceedance is not fog probability."""
import numpy as np
class LiquidSummary:
    def __init__(self,shape,thresholds=(.001,.01,.05)):
        self.shape=tuple(shape);self.thresholds=np.asarray(thresholds,float)
        if self.thresholds.ndim!=1 or not len(self.thresholds) or np.any(~np.isfinite(self.thresholds)|(self.thresholds<0)) or np.any(np.diff(self.thresholds)<=0):
            raise ValueError("ordered positive thresholds required")
        self.n=np.zeros(self.shape,dtype="uint32")
        self.sum=np.zeros(self.shape,dtype="float64")
        self.hit=np.zeros((len(self.thresholds),)+self.shape,dtype="uint32")
        self.slots=0
    def update(self,x):
        x=np.asarray(x,float)
        if x.shape!=self.shape or np.any(np.isinf(x)|(np.isfinite(x)&(x<0))):raise ValueError("invalid liquid field")
        ok=np.isfinite(x)
        self.n+=ok;self.sum+=np.where(ok,x,0)
        for i,t in enumerate(self.thresholds):self.hit[i]+=ok&(x>=t)
        self.slots+=1
    def finish(self):
        if self.slots<=0:raise ValueError("no scheduled slots")
        frac=lambda a,b:np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)
        return {"valid_slots":self.n.copy(),"scheduled_slots":self.slots,
            "coverage":self.n/self.slots,"mean_lwc":frac(self.sum,self.n),
            "exceedance_fraction_valid":frac(self.hit,self.n),
            "exceedance_lower":self.hit/self.slots,
            "exceedance_upper":(self.hit+self.slots-self.n)/self.slots}
