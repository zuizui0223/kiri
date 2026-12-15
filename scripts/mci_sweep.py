"""Opt-in vertical sweep. Build with cc -shared -fPIC -O3 -ffp-contract=off scripts/mci_sweep.c -o scripts/mci_sweep_native.so"""
import ctypes
from pathlib import Path
import numpy as np
from kiri import mci

def arg(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
fn=ctypes.CDLL(str(Path(__file__).resolve().with_name('mci_sweep_native.so'))).sweep
fn.restype=None
fn.argtypes=[ctypes.c_int64]*2+[arg(np.float32)]*2+[arg(np.int64),arg(np.float32)]+[arg(np.uint8)]*3+[arg(np.float64)]*2+[arg(np.int32)]*2

class Sweep(mci.Accumulator):
    def __init__(self,cols):
        super().__init__(cols)
        self.zz=np.ascontiguousarray(cols.z,np.float32)
        if not np.isfinite(self.zz).all(): raise ValueError('nonfinite heights')

    def add(self,t,h,c,precip_mm_h):
        n=len(self.cols)
        h,c,p=[np.ascontiguousarray(a,np.float32) for a in (h,c,precip_mm_h)]
        if h.ndim!=2 or h.shape!=c.shape or h.shape[1]!=n or h.shape[0]<2 or p.shape!=(n,):
            raise ValueError('column shape')
        off=self.cols.offset
        if off.shape!=(n+1,) or off[0]!=0 or off[-1]!=len(self.zz) or np.any(np.diff(off)<=0):
            raise ValueError('column offsets')
        for a in (self.s_all,self.s_dry,self.n_below,self.n_above):
            if a.shape!=(2,len(self.zz)) or not a.flags.writeable: raise ValueError('target shape')
        ok=np.isfinite(h).all(0)&np.isfinite(c).all(0)&(np.diff(h,axis=0)<0).all(0)&np.isfinite(p)
        d=(mci.solar_elevation(t,self.lon,self.lat)<=0).astype(np.int64)
        if d.shape!=(n,): raise ValueError('solar mask')
        dry=p<mci.WET_MM_H
        fn(n,h.shape[0],h,np.clip(c,0,1),off,self.zz,ok.astype('u1'),d.astype('u1'),dry.astype('u1'),
           self.s_all,self.s_dry,self.n_below,self.n_above)
        for target,mask in [(self.n_all,ok),(self.n_dry,ok&dry)]:
            k=np.flatnonzero(mask)
            target[d[k],k]+=1
        self.n_missing[~ok]+=1
