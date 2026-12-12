"""Cloudnet signal-source-conditioned reference.
Definitions: https://cloudnet.fmi.fi/product/classification
Separate lidar availability from radar attenuation, and exclude unknown values.
Neither definition yields all-weather liquid occupancy or exact phase truth.
"""
import numpy as np
def signal_reference(target,detection,signal,strict=False):
    c,d,s=np.broadcast_arrays(np.asarray(target,float),np.asarray(detection,float),np.asarray(signal,float))
    result=np.full(c.shape,np.nan)
    # Signal 1: radar AND lidar; 3: lidar only. Detection 2/4/6/7 can describe
    # radar attenuation without negating a valid lidar signal at this gate.
    known=np.isin(c,np.arange(11))&np.isin(d,np.arange(10))&np.isin(s,np.arange(4))
    clear=(c==0)&((d==9)&np.isin(s,[0,1,3]) | ((d==0)&(s==0)&(not strict)))
    ice=(c==4)&(s==1)&np.isin(d,[3,7])
    aerosol=np.isin(c,[8,10])&np.isin(s,[1,3])&np.isin(d,[1,3,7])
    pos=np.isin(c,[1,3,5,7])&np.isin(s,[1,3])&np.isin(d,[1,2,3,4,5,6,7])
    if strict:
        # More conservative signal support: both instruments, plus no
        # explicitly uncorrected radar attenuation. Retain molecular clear.
        pos &= (s==1)&np.isin(d,[3,7])
        aerosol &= (s==1)&np.isin(d,[3,7])
    result[known&(clear|ice|aerosol)]=0.
    result[known&pos]=1.
    return result
