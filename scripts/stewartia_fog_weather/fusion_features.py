import hashlib
from fusion_fetch import *
from functools import lru_cache
import rasterio,xml.etree.ElementTree as ET
from modis_fetch import jobs,path,Image
@lru_cache(6)

def dem(i,j):
 name=f'N{j:02}_00_{"E" if i>=0 else "W"}{abs(i):03}'
 with rasterio.open('Copernicus_DSM_COG_30_'+name+'_00_DEM.tif') as ds:
    return ds.read(1).clip(0)
def terrain(x,y):
 az=np.deg2rad(np.arange(360))[:,None]
 r=np.arange(.1,6.01,.1)
 a=x+r*np.sin(az)/(111.32*np.cos(np.deg2rad(y)))
 b=y+r*np.cos(az)/111.32
 z=np.full(a.shape,np.nan)
 for i in np.unique(np.floor(a).astype(int)):
    for j in np.unique(np.floor(b).astype(int)):
        m=(np.floor(a)==i)&(np.floor(b)==j)
        if not m.any():continue
        h=dem(i,j)
        z[m]=h[np.clip(((j+1-b[m])*h.shape[0]).astype(int),0,h.shape[0]-1),np.clip(((a[m]-i)*h.shape[1]).astype(int),0,h.shape[1]-1)]
 assert np.isfinite(z).all()
 z=np.roll(z,5,axis=0).reshape(36,10,-1).mean(1)
 base=z[:,r<=.5].mean()
 far=z[:,r>=3].mean(1)
 sky=np.arctan((z[:,r>=.5]-base)/(r[r>=.5]*1000)).max(1).clip(0)
 return base,far,sky
def design(x,y,h,offset):
 z,far,sky=terrain(x,y)
 t,d,w,c,theta=[np.array(h[k],float) for k in ['temperature_2m','dew_point_2m','wind_speed_10m','cloud_cover_low','wind_direction_10m']]
 j=((theta+5)//10).astype(int)%36
 w/=3.6;c/=100
 dep=(t-d).clip(0)
 lcl=125*dep
 reach=c/(1+np.exp((lcl-(z-far[j]).clip(0))/80))
 m=np.array(h['time'],dtype='datetime64[h]')+np.timedelta64(offset,'h')
 b=m.astype('datetime64[M]').astype(int)%12+12*((m.astype(int)%24<6)|(m.astype(int)%24>=18))
 v=np.c_[t,dep,w,c,c*(lcl<125),reach,reach*w*np.exp(-sky[j]/.1),(lcl<125)*(w<2)]
 a=np.array([np.r_[z,np.sin(i*np.pi/6),np.cos(i*np.pi/6),i//12,z-far.mean(),far.std(),sky.mean(),(sky<.025).mean(),v[b==i].mean(0)] for i in range(24)])
 assert np.isfinite(a).all()
 return a

def center(s):return R[s][:2]
def decode(keys,north=False):
    if north:from modis_north import path as source
    else:source=path
    lookup=np.full(256**3,-1,dtype=np.int16)
    for e in ET.parse('cth.xml').findall('.//ColorMapEntry'):
        if e.get('transparent')=='true':continue
        r,g,b=map(int,e.get('rgb').split(','))
        lookup[r*65536+g*256+b]=int(e.get('value')[1:].split(',')[0])+25
    assert (lookup>0).sum()==241
    x,y=np.array([center(k) for k in keys]).T
    i=np.floor(((45 if north else 41)-y)*50).astype(int);j=np.floor((x-(141 if north else 128))*50).astype(int)
    assert i.min()>=0 and j.min()>=0 and i.max()<600 and j.max()<750
    out=[]
    with open('north_manifest.csv' if north else 'station_manifest.csv','w') as f:
        w=csv.writer(f);w.writerow('sensor phase date sha256 visible_pixels decoded_pixels sample_valid'.split())
        for job in jobs:
            file=source(job)
            a=np.array(Image.open(file),dtype=np.int32)
            h=lookup[(a[:,:,0]*256+a[:,:,1])*256+a[:,:,2]]
            v=a[:,:,3]==255
            h[~v]=-1
            assert not np.any(v&(h<0))
            sample=h[i,j];out.append(sample)
            w.writerow([*job,hashlib.sha256(file.read_bytes()).hexdigest(),v.sum(),(h>0).sum(),(sample>0).sum()])
    return np.stack(out,axis=1)

def run():
    H=decode(S)
    era=sum([json.load(open(f'project_era{i:03}.json')) for i in range(0,57,10)],[])
    X=[];Y=[]
    for s,h,record in zip(S,H,era):
        x,y,z=R[s]
        assert abs(x-record['longitude'])<.5 and abs(y-record['latitude'])<.5
        f=design(x,y,record['hourly'],9)
        # station elevation for cloud-top offset. Aggregate within month and day/night.
        v=h>0
        low=(h>=z)&(h<z+2000)&v
        b=np.array([int(date[5:7])-1+12*(phase=='Night') for sensor,phase,date in jobs])
        rows=[]
        for j in range(24):
            m=b==j
            # Shrink sparse strata toward station phase mean.
            p=low[b//12==j//12].sum()/v[b//12==j//12].sum()
            rows.append([(low[m].sum()+4*p)/(v[m].sum()+4),v[m].mean()])
        X.append(f);Y.append(rows)
    np.savez('fusion.npz',X=X,Y=Y,ids=S)
    print(np.shape(X),np.shape(Y),np.percentile((H>0).sum(1),[0,50,100]))
if __name__=='__main__':run()
