"""Numerical check for liquid saturation of an unentraining dry-lifted parcel.
Usage from the Kiri data directory: python -m scripts.parcel_lcl
Distances are in metres above the source, pressure in Pa, temperature in K,
specific humidity in kg/kg. The calculation uses fixed dry cp and kappa.
References: Bolton (1980), DOI 10.1175/1520-0493(1980)108<1046:TCOEPT>2.0.CO;2
Murphy & Koop (2005), DOI 10.1256/qj.04.94, Eq. 10 (liquid, including supercooled).
"""
from pathlib import Path
import numpy as np

RD=287.05
CP=1004.0
EPS=0.622
G=9.80665

def bolton_logsat(T):
    return np.log(611.2)+17.67*(T-273.15)/(T-29.65)

def mk_logsat(T):
    logT=np.log(T)
    return (54.842763 - 6763.22/T - 4.210*logT + 0.000367*T
            + np.tanh(0.0415*(T-218.8))*(53.878 - 1331.22/T -9.44523*logT+0.014025*T))

def vapour_pressure(p,T,q):
    p,T,q=np.broadcast_arrays(*[np.asarray(x,float) for x in (p,T,q)])
    if not np.all((p>0)&(T>150)&(T<332)&(q>0)&(q<.1)&np.isfinite(p)):
        raise ValueError("Require dry ascent inputs within supported range")
    return p*q/(EPS+(1-EPS)*q),T

def numerical(p,T,q,log_sat=mk_logsat):
    """Solve e(T')=es(T') where p'/p=(T'/T)^(cp/Rd) and q stays fixed."""
    e,T=vapour_pressure(p,T,q)
    def residual(t):
        return np.log(e)+(CP/RD)*np.log(t/T)-log_sat(t)
    lo=np.full_like(T,150.)
    hi=T.copy()
    if np.any(residual(lo)<0):
        raise ValueError("Liquid saturation root outside lower bound")
    for i in range(42):
        mid=(lo+hi)/2
        wet=residual(mid)>=0
        lo=np.where(wet,mid,lo)
        hi=np.where(wet,hi,mid)
    return np.where(residual(T)>=0,0.,(T-(lo+hi)/2)*CP/G)

def bolton(p,T,q):
    e,T=vapour_pressure(p,T,q)
    x=np.log(e/611.2)
    td=273.15+243.5*x/(17.67-x)
    t_lcl=56.+1./(1./(td-56.)+np.log(T/td)/800.)
    return np.maximum(0.,(T-t_lcl)*CP/G)

def compare(name,p,T,q):
    ref=numerical(p,T,q)
    est=bolton(p,T,q)
    same=numerical(p,T,q,bolton_logsat)
    print(name,ref.size,'MK saturated',int((ref==0).sum()),'Bolton saturated',int((est==0).sum()))
    def stats(kind,d):
        print(kind,'mean signed, MAE, median/95/99/max absolute (m):',
              np.round([np.mean(d),np.mean(abs(d)),*np.percentile(abs(d),[50,95,99,100])],4))
    stats('Bolton vs MK',est-ref)
    stats('Bolton vs same saturation law',est-same)
    if np.any(ref<=2000):
        stats('Bolton vs MK, MK<=2km',(est-ref)[ref<=2000])
    print('Class disagreement counts at 0, 100, 300, 500, 1000 m:',
          [int(np.sum((est<=h)!=(ref<=h))) for h in (0,100,300,500,1000)])
    return est,ref

def main():
    T,p,rh=np.meshgrid(np.arange(253.15,308.16,1.),np.arange(70000.,105001.,5000.),np.arange(10,101)*.01)
    e=rh*np.exp(mk_logsat(T))
    q=EPS*e/(p-(1-EPS)*e)
    compare('grid 253.15–308.15 K, 70–105 kPa, 10–100% liquid RH',p,T,q)
    arrays=[]
    for fn in sorted(Path('thermo').glob('*.npz')):
        with np.load(fn) as a,np.load(Path('raw')/fn.name) as b:
            A,B=a['pv']
            pressure=(A[:-1]+A[1:]+(B[:-1]+B[1:])*a['sp'][...,None])/2
            arrays.append([pressure,a['T'].astype(float),a['q'].astype(float),b['height_gpm']])
    p,T,q,z=[np.concatenate(c) for c in zip(*arrays)]
    compare('ERA5 all model levels',p,T,q)
    for lim in [2000,500]:
        ok=z<=lim
        compare(f'ERA5 z<={lim}',p[ok],T[ok],q[ok])
    compare('ERA5 lowest level',p[...,-1],T[...,-1],q[...,-1])
if __name__=='__main__':main()
