from mtn_pairs import *
from mtn_era import fields,get
from mtn_ahi import folder
from pyproj import Proj
from functools import lru_cache
import bz2,struct
@lru_cache(None)
def geo(lon,h,eq,pol):
 return Proj(proj='geos',lon_0=lon,h=h,a=eq,b=pol,sweep='y')
def brightness(T,ch,x,y):
 p=folder/f'HS_H08_{T:%Y%m%d_%H%M}_B{ch}_JP01_R20_S0101.DAT.bz2'
 if not p.exists():return np.full((7,7),np.nan)
 raw=bz2.decompress(p.read_bytes())
 pos=0;blocks={}
 for j in range(1,12):
    assert raw[pos]==j
    blocks[j]=pos
    pos+=struct.unpack_from('<H' if j!=10 else '<I',raw,blocks[j]+1)[0]
 nx,ny=struct.unpack_from('<HH',raw,blocks[2]+5)
 lon,cf,lf,co,lo,D,A,B=struct.unpack_from('<dIIffddd',raw,blocks[3]+3)
 height=(D-A)*1000
 X,Y=geo(lon,height,A*1000,B*1000)(x,y)
 col=round(co-1+np.degrees(X/height)*cf/65536)
 row=round(lo-1-np.degrees(Y/height)*lf/65536)
 assert 3<=row<ny-3 and 3<=col<nx-3
 counts=np.frombuffer(raw,'<u2',offset=pos).reshape(ny,nx)[row-3:row+4,col-3:col+4].astype(float)
 band,wavelength,bits,err,off=struct.unpack_from('<HdHHH',raw,blocks[5]+3)
 assert band==ch
 counts[counts>=2**bits]=np.nan
 gain,offset,c0,c1,c2,_,_,_,c,h,k=struct.unpack_from('<11d',raw,blocks[5]+19)
 L=(counts*gain+offset)*1e6
 L[L<=0]=np.nan
 lam=wavelength*1e-6
 temp=h*c/(k*lam*np.log1p(2*h*c*c/(L*lam**5)))
 return c0+c1*temp+c2*temp**2
slopes=np.load('moe_slope.npy')
def extract(n):
 T=stamp(n)
 x,lat,z=loc(n)
 i=round((90-lat)*4)-195;j=round(x*4)-510
 def at(key):return float(get((T,key))[i,j])
 cb,u,v,low,temp,dew=map(at,fields)
 grid=get((dt.datetime(2020,6,1),'geopotential_at_surface'))[i,j]/9.80665
 wind=np.hypot(u,v)
 direction=np.degrees(np.arctan2(-u,-v))%360
 lift=wind*slopes[int(s[n]),int((direction+5)//10)%36]/4500
 base=grid-z
 gap=base+cb if np.isfinite(cb) else 4000.
 lcl=base+125*max(temp-dew,0)
 B=brightness(T-dt.timedelta(minutes=10),13,x,lat)
 C=brightness(T-dt.timedelta(minutes=10),15,x,lat)
 A=brightness(T-dt.timedelta(minutes=40),13,x,lat)
 return [np.clip(gap,-500,2000)/1000,np.clip(lcl,-500,2000)/1000,low,lift,wind,
  temp+.0065*base-np.mean(B),np.std(B),np.mean(B-C),np.mean(B-A)]
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(4) as pool:features=np.array(list(pool.map(extract,N)))
 np.save('mtn_x',features)
 print(np.isfinite(features).sum(0),np.nanpercentile(features,[0,50,100],axis=0))
