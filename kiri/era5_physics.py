"""Physical conversion of actual ERA5 lower hybrid levels, not fog retrieval.
ECMWF L137 half-level coefficients 119..137 (A Pa, B dimensionless).
Source: https://confluence.ecmwf.int/display/UDOC/L137+model+level+definitions
"""
import numpy as np
G=9.80665
RD=287.05
A=np.array([3057.265625,2659.140625,2294.242188,1961.5,1659.476563,1387.546875,
 1143.25,926.507813,734.992188,568.0625,424.414063,302.476563,202.484375,
 122.101563,62.78125,22.835938,3.757813,0.,0.])
B=np.array([.873929,.887408,.899900,.911448,.922096,.931881,.940860,.949064,
 .956550,.963352,.969513,.975078,.980072,.984542,.988500,.991984,.995003,.997630,1.])
LEVELS=np.arange(120,138)
def physics(sp,temperature,vapor,liquid,ice,geopotential):
    """Same-grid/time inputs. Full-level pressure is midpoint of half pressures.
    Density uses virtual temperature (water-vapor correction), excludes condensate
    loading; LWC is grid-mean mass, not conditional in-cloud LWC.
    Partial LWP includes only model levels 120–137. Missing column => missing LWP.
    """
    sp=np.asarray(sp,float)
    t,q,l,i,z=map(lambda a:np.asarray(a,float),(temperature,vapor,liquid,ice,geopotential))
    shape=(18,)+sp.shape
    if any(a.shape!=shape for a in (t,q,l,i,z)):raise ValueError("expected 18 levels + matching surface grid")
    abshape=(19,)+(1,)*sp.ndim
    ph=A.reshape(abshape)+B.reshape(abshape)*sp
    valid_sp=np.isfinite(sp)&(sp>20000)&(sp<110000)
    dp=np.diff(ph,axis=0);p=(ph[:-1]+ph[1:])/2
    pressure_ok=valid_sp[None,...]&np.isfinite(dp)&(dp>0)
    tv=t*(1+.6077*q)
    rho=np.where(pressure_ok&(t>150)&(t<350)&(q>=0)&(q<.1),p/(RD*tv),np.nan)
    l=np.where(np.isfinite(l)&(l>=0)&(l<.1),l,np.nan)
    i=np.where(np.isfinite(i)&(i>=0)&(i<.1),i,np.nan)
    h=z/G
    monotone=np.all(np.isfinite(h),axis=0)&np.all(np.diff(h,axis=0)<0,axis=0)
    h=np.where(monotone[None,...],h,np.nan)
    liquid_mass=np.where(pressure_ok,1000*l*dp/G,np.nan)
    ice_mass=np.where(pressure_ok,1000*i*dp/G,np.nan)
    return {"height_gpm":h,"pressure_pa":np.where(pressure_ok,p,np.nan),
            "gridmean_lwc_g_m3":1000*l*rho,"gridmean_iwc_g_m3":1000*i*rho,
            "partial_lwp_g_m2":np.sum(liquid_mass,axis=0),
            "partial_iwp_g_m2":np.sum(ice_mass,axis=0),
            "valid_height_column":monotone}
def fixed_height(h,v,targets,max_gap_m=250):
    """Height interpolation at common absolute geopotential heights.
    No extrapolation above/below full levels or across missing levels."""
    h=np.asarray(h,float);v=np.asarray(v,float);targets=np.asarray(targets,float)
    if h.shape!=v.shape or h.ndim<1 or targets.ndim!=1:raise ValueError("invalid input shape")
    out=np.full((len(targets),)+h.shape[1:],np.nan,dtype="float32")
    for j,z in enumerate(targets):
        for i in range(len(h)):
            ok=np.isfinite(h[i])&np.isfinite(v[i])&(h[i]==z)
            out[j]=np.where(ok,v[i],out[j])
        for i in range(len(h)-1):
            hi,lo=h[i],h[i+1];d=hi-lo
            ok=np.isfinite(v[i])&np.isfinite(v[i+1])&np.isfinite(d)&(d>0)&(d<=max_gap_m)&(z>lo)&(z<hi)
            with np.errstate(divide="ignore",invalid="ignore"):
                x=v[i+1]+(v[i]-v[i+1])*(z-lo)/d
            out[j]=np.where(ok,x,out[j])
    return out
