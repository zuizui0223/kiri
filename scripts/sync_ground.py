import pandas as pd,numpy as np,netCDF4 as nc,requests,sys,xml.etree.ElementTree as ET
from pyproj import Proj
from scripts.global_visibility import get,session
s=session()
base='https://noaa-goes16.s3.amazonaws.com/'
d=pd.read_csv('probabilities.csv.gz',dtype={'STATION':str},parse_dates=['slot'])
def scan(t,product,var,points,grid=None):
    prefix=t.strftime('ABI-L2-'+product+'/%Y/%j/%H/OR_ABI-L2-'+product+'-M6_G16_s%Y%j%H')
    xml=ET.fromstring(get(s,base,params={'list-type':'2','prefix':prefix}).content)
    keys=sorted(x.text for x in xml.findall('.//{*}Key'))
    key=next(k for k in keys if int(k.split('_s')[1][9:11])<=5)
    with nc.Dataset('g.nc',memory=get(s,base+key).content) as ds:
        a=ds['goes_imager_projection']
        h=a.perspective_point_height
        pr=Proj(proj='geos',h=h,lon_0=a.longitude_of_projection_origin,sweep=a.sweep_angle_axis,a=a.semi_major_axis,b=a.semi_minor_axis)
        x,y=pr(points.lon.values,points.lat.values)
        ix=np.argmin(abs(ds['x'][:].data[:,None]*h-x),axis=0)
        iy=np.argmin(abs(ds['y'][:].data[:,None]*h-y),axis=0)
        v=ds[var][:].astype(float).filled(np.nan)
        if not rows:print(key,ds[var],ds.time_coverage_start,flush=True)
        if grid is not None:
            X,Y=grid
            xx,yy=ds['x'][:].data*h,ds['y'][:].data*h
            i=np.argmin(abs(xx[:,None,None]-X[None,:,:]),axis=0)
            j=np.argmin(abs(yy[:,None,None]-Y[None,:,:]),axis=0)
            return v[j[:,:,None],i[:,None,:]],key
        grid=(ds['x'][:].data[ix[:,None]+np.arange(-5,6)]*h,ds['y'][:].data[iy[:,None]+np.arange(-5,6)]*h)
        assert np.all((ix>=5)&(iy>=5)&(ix<v.shape[1]-5)&(iy<v.shape[0]-5))
        return np.stack([v[j-5:j+6,i-5:i+6] for i,j in zip(ix,iy)]),key,grid
rows=[]
for t in sorted(d.slot.unique())[int(sys.argv[1])::12]:
    p=d[d.slot==t].copy()
    try:
        m,mkey,grid=scan(t,'ACMC','BCM',p)
        z,zkey=scan(t,'ACHAC','HT',p,grid)
        assert mkey.split('_s')[1][:11]==zkey.split('_s')[1][:11]
        assert np.nanmin(m)>=0 and np.nanmax(m)<=1
        low=np.where(m==0,0,np.where(np.isfinite(m+z),(z<=p.dem.values[:,None,None]+2000).astype(float),np.nan))
        o=p[['STATION','slot']].copy()
        for name,v in [('mask',m),('low',low)]:
            o[name]=v[:,5,5]
            o[name+'3']=np.nanmean(v[:,4:7,4:7],axis=(1,2))
            o[name+'11']=np.nanmean(v,axis=(1,2))
        o['valid3']=np.isfinite(low[:,4:7,4:7]).mean(axis=(1,2));o['valid11']=np.isfinite(low).mean(axis=(1,2));o['mask_key']=mkey;o['height_key']=zkey
        rows.append(o)
    except Exception as err:print(t,repr(err),flush=True)
pd.concat(rows).to_csv('scan'+sys.argv[1]+'.csv',index=False)
