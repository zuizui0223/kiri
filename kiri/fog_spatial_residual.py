"""Source-only residual spatial interpolation of site fog frequency.

A ridge climate mean is followed by a fixed-penalty kernel smoother of
sqrt-rate residuals. This is a diagnostic, not a calibrated GP posterior.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from kiri.climate_fog_pair_capacity import GROUPS,fit_scales

EARTH_KM=6371.0088
SCALES=(100.,300.,1000.,3000.)
PENALTY=1.
CANDIDATES=("rich","climate_kernel",*(f"spatial_{int(s)}" for s in SCALES),*(f"joint_{int(s)}" for s in SCALES))
SPATIAL=("rich",*(f"spatial_{int(s)}" for s in SCALES))
JOINT=("rich","climate_kernel",*(f"joint_{int(s)}" for s in SCALES))

def xyz(q):
    lat=np.deg2rad(q.LATITUDE.to_numpy(float));lon=np.deg2rad(q.LONGITUDE.to_numpy(float))
    if not np.isfinite(np.c_[lat,lon]).all() or not q.LATITUDE.between(-90,90).all() or not q.LONGITUDE.between(-180,180).all():
        raise ValueError("coordinates")
    return EARTH_KM*np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])

def chord(a,b):
    return np.linalg.norm(xyz(a)[:,None,:]-xyz(b)[None,:,:],axis=2)

def climate_distance(a,b,scales):
    v=np.zeros((len(a),len(b)))
    for fields in GROUPS.values():
        x=a[fields].to_numpy(float)/np.array([scales[k] for k in fields])
        y=b[fields].to_numpy(float)/np.array([scales[k] for k in fields])
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("climate values")
        v+=np.mean((x[:,None,:]-y[None,:,:])**2,axis=2)
    return np.sqrt(v/len(GROUPS))

def predict(train,test,fields):
    if len(train)<20 or not len(test) or train.STATION.duplicated().any() or test.STATION.duplicated().any() or set(train.STATION)&set(test.STATION) or set(train.block)&set(test.block):
        raise ValueError("training test identity")
    x=train[fields].to_numpy(float);t=test[fields].to_numpy(float)
    y=train.observed_frequency.to_numpy(float)
    if not all(np.isfinite(z).all() for z in (x,t,y)) or np.any((y<0)|(y>1)):
        raise ValueError("rate/features")
    scale=StandardScaler().fit(x);a=scale.transform(x);b=scale.transform(t)
    model=Ridge(alpha=10.).fit(a,np.sqrt(y))
    mean=model.predict(b);res=np.sqrt(y)-model.predict(a)
    result={"rich":np.clip(mean,0,1)**2}
    sd=chord(train,train);st=chord(test,train)
    cs=fit_scales(train)
    cd=climate_distance(train,train,cs);ct=climate_distance(test,train,cs)
    kc=np.exp(-.5*(cd/.5)**2);kt=np.exp(-.5*(ct/.5)**2)
    def add(name,K,T):
        coef=np.linalg.solve(K+PENALTY*np.eye(len(train)),res)
        result[name]=np.clip(mean+T@coef,0,1)**2
    add("climate_kernel",kc,kt)
    for s in SCALES:
        A=np.exp(-sd/s);B=np.exp(-st/s)
        add(f"spatial_{int(s)}",A,B)
        add(f"joint_{int(s)}",A*kc,B*kt)
    if tuple(result)!=("rich","climate_kernel",*(v for s in SCALES for v in (f"spatial_{int(s)}",f"joint_{int(s)}"))):
        raise ValueError("candidate identity")
    # Great-circle nearest-distance diagnostic; kernels use chord distance
    # so Euclidean exponential covariance stays positive semidefinite.
    diag={"nearest_km":2*EARTH_KM*np.arcsin(np.clip(st.min(axis=1)/(2*EARTH_KM),0,1)),
          "nearest_climate":ct.min(axis=1),"neighbors_300km":(st<=2*EARTH_KM*np.sin(300/(2*EARTH_KM))).sum(axis=1)}
    return result,diag

def select(metrics,names):
    # Baseline listed first; exact ties prefer simpler fixed candidate.
    return min(names,key=lambda k:metrics[k]["rmse"])
