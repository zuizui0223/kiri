"""Small compiled parcel kernel. Runs without network access, using C++17."""
import ctypes as ct
from pathlib import Path
import subprocess, tempfile
from functools import lru_cache
import numpy as np

NAMES='D_exact episodes deficit_m peak_excess_m after_m min_dry_K max_gkg end_gkg cross_gkg extra_m formation_count min_K deficit_s critical_um failed maxgap_m'.split()

@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'lee.so'
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_name('lee_kernel.cpp')),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
    fn=lib.run_lee
    i,p,d=ct.c_int,ct.c_void_p,ct.c_double
    fn.argtypes=[i,i,p,p,d,d,d,i,p,p]
    fn.restype=None
    return fn

def integrate(terrain,T,p,q,speed,D,N=1e8,G=100.,dt=.25,onlyridge=False,trace=False):
    z=np.ascontiguousarray(terrain,dtype=float)
    a=np.ascontiguousarray(np.column_stack([T,p,q,speed,D]),dtype=float)
    assert z.ndim==2 and z.shape[1]>1 and a.shape==(len(z),5)
    assert np.isfinite(a).all() and np.isfinite(z).all()
    assert (a>0).all() and (a[:,2]<.1).all() and min(N,G,dt)>0
    out=np.zeros((len(z),len(NAMES)))
    series=np.zeros_like(z) if trace else None
    kernel()(len(z),z.shape[1],z.ctypes.data,a.ctypes.data,N,G,dt,onlyridge,out.ctypes.data,
             series.ctypes.data if trace else None)
    d=dict(zip(NAMES,out.T))
    assert np.isfinite(out).all() and not d.pop('failed').any() and (d['D_exact']>0).all()
    r=(d['episodes']>0)&(d['deficit_m']>0)
    d['ridge_exact']=r
    d['net_exact']=d['deficit_m']<=0
    assert (d['extra_m']<=d['after_m']+1e-5).all()
    assert (d['end_gkg']<=d['max_gkg']+1e-10).all()
    assert (d['end_gkg'][r]<=d['cross_gkg'][r]+1e-7).all()
    if trace:d['series']=series
    return d

def cases(a,mask,wind=1.,**kw):
    return integrate(a['terrain'][mask],a['T'][mask],a['p'][mask],a['q'][mask],a['speed'][mask]*wind,a['D'][mask],**kw)
