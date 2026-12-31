from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.spatial.distance import cdist
from pathlib import Path
import numpy as np
import pandas as pd

def kernels(p,valid,u):
    z=p['h']
    def smooth(sd):
        return gaussian_filter(np.nan_to_num(z),sd)/np.maximum(gaussian_filter(np.isfinite(z).astype(float),sd),1e-6)
    gy,gx=np.gradient(smooth(1),100)

    Z=smooth(1)


    ok=valid.reshape(z.shape)
    i0,j0=np.nonzero(ok)
    h=(z[ok]//50)*50+25
    ms=np.load('m3/msm3.npz')
    dates=pd.DatetimeIndex(ms['t'])+pd.Timedelta(hours=9)
    k=list(ms['name']).index('九重山')
    times=pd.DatetimeIndex(pd.read_csv('docs/kyumarine27/layers.csv',parse_dates=['jst']).query('cam==101').jst.unique()).sort_values()
    assert len(times)==552 and dates.get_indexer(times).min()>=0
    met=ms['x'][dates.get_indexer(times),k].astype(float)
    print('MSM',times.min(),times.max())
    weights=np.zeros((len(h),16,3))
    for level in np.unique(h):
        rh,ue,vn=[np.array([np.interp(level,t[2]*10,t[l]) for t in met]) for l in [0,4,5]]
        assert np.isfinite([rh,ue,vn]).all()
        speed=np.hypot(ue,vn)
        sector=np.rint(np.arctan2(vn,ue)*8/np.pi).astype(int)%16
        for j,w in enumerate([speed,speed*np.clip((rh-80)/20,0,1),speed*np.clip((90-rh)/40,0,1)]):
            weights[h==level,:,j]=np.bincount(sector,weights=w,minlength=16)/len(times)
    sums=np.zeros((len(h),7))
    edges=np.zeros(len(h))
    for sector in range(16):
        # wind travels east and north, positive upslope velocity
        e,north=np.cos(sector*np.pi/8),np.sin(sector*np.pi/8)
        lift=np.maximum(0,e*gx[i0,j0]-north*gy[i0,j0])
        def horizon(de, dn):
            slopes=[]
            for r in (3,6,12,20):
                coords=[i0+r*dn,j0-r*de]
                upstream=map_coordinates(Z,coords,order=1,cval=np.nan)
                support=map_coordinates(np.isfinite(z).astype(float),coords,order=1)
                slopes.append(np.where(support>.9,(upstream-Z[i0,j0])/(100*r),np.nan))
            values=np.stack(slopes)
            edges[:]+=~np.isfinite(values).any(axis=0)
            values=np.nan_to_num(values)
            return np.maximum(0,np.nanmax(values,axis=0))
        barrier=horizon(e,north)
        valley=np.minimum(horizon(-north,e),horizon(north,-e))


        w=weights[:,sector]
        access=np.exp(-4*barrier)
        sums[:,0]+=w[:,0]*barrier
        sums[:,1]+=w[:,0]*valley
        sums[:,2]+=w[:,0]*lift*access
        sums[:,3]+=w[:,0]*access
        sums[:,4]+=w[:,1]*lift*access
        sums[:,5]+=w[:,1]*access
        sums[:,6]+=w[:,2]*access
    features=np.c_[-gy[ok],gx[ok],(Z-smooth(6))[ok],sums]
    assert np.isfinite(features).all()
    x=(features-features.mean(0))/np.maximum(features.std(0),1e-8)
    rows=np.searchsorted(np.flatnonzero(valid),u)
    assert not edges[rows].any()
    pd.DataFrame(features[rows],index=u,columns='north east tpi barrier valley lift access wetlift wetaccess dryaccess'.split()).to_csv('soft33/features.csv',index_label='cell')
    for name,d in [('terrain',3),('wind',7),('soft',10)]:
        K=np.exp(-.5*cdist(x[:,:d],x[rows,:d],'sqeuclidean')/d)
        yield name,K,rows
