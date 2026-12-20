"""Reference from source categorize bitfields, with explicit missingness.
https://cloudnet.fmi.fi/product/categorize
"""
import numpy as np
def reference(category,quality,strict=False):
    c,q=np.broadcast_arrays(np.asarray(category,float),np.asarray(quality,float))
    valid=np.isfinite(c)&np.isfinite(q)&(c>=0)&(c<64)&(q>=0)&(q<1024)&(c==np.floor(c))&(q==np.floor(q))
    c=np.where(valid,c,0).astype("int32");q=np.where(valid,q,0).astype("int32")
    bit=lambda x,k:(x&(1<<k))!=0
    liquid=bit(c,0);fall=bit(c,1);melt=bit(c,3);aerosol=bit(c,4)
    radar=bit(q,0);lidar=bit(q,1);clutter=bit(q,2);molecular=bit(q,3)
    atten=bit(q,4)|bit(q,6)|bit(q,8)
    radar_uncorrected=(bit(q,4)&~bit(q,5))|(bit(q,6)&~bit(q,7))|(bit(q,8)&~bit(q,9))
    pos=liquid&lidar&~clutter&~molecular
    # Clear/aerosol negatives require explicit lidar support. In primary only,
    # no echo and no flagged attenuation is a weaker clear reference.
    neg=~liquid&~fall&~melt&~clutter&((molecular)|(aerosol&lidar))
    if strict:pos &= radar&~radar_uncorrected
    else:neg |= (c==0)&~radar&~lidar&~atten&~clutter
    out=np.full(c.shape,np.nan);out[valid&neg]=0;out[valid&pos]=1
    return out
