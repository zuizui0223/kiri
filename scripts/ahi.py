import io,os,sys,requests,concurrent.futures as cf,xml.etree.ElementTree as ET
import numpy as np,h5py,time
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
base='https://noaa-himawari9.s3.amazonaws.com/'
def session():
 s=requests.Session();s.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.5,status_forcelist=[429,500,502,503,504])))
 return s
class R(io.RawIOBase):
 def __init__(self,key,size):
  self.url=base+key;self.size=size;self.pos=0;self.cache={};self.s=session()
 def seek(self,n,whence=0):
  self.pos=[0,self.pos,self.size][whence]+n;return self.pos
 def tell(self):return self.pos
 def readinto(self,b):
  n=min(len(b),self.size-self.pos);done=0
  while done<n:
   p=self.pos//131072*131072
   if p not in self.cache:
    end=min(p+131071,self.size-1)
    r=self.s.get(self.url,headers={'Range':f'bytes={p}-{end}'},timeout=(15,60));r.raise_for_status()
    assert r.status_code==206 and len(r.content)==end-p+1
    self.cache[p]=r.content
   x=self.cache[p];k=min(n-done,len(x)-(self.pos-p));b[done:done+k]=x[self.pos-p:self.pos-p+k];done+=k;self.pos+=k
  return n
slices=[(slice(1020,1235),slice(2190,2370)),(slice(1390,1655),slice(1730,1865))]
def product(rec):
 k,n=rec
 z=R(k,n);out={}
 with h5py.File(z,'r') as f:
  keys=['CldTopHght','CloudHgtQF'] if 'CHGT' in k else ['CloudPhase','CloudPhaseFlag']
  for i,(r,c) in enumerate(slices):
   for v in keys+['Latitude','Longitude']:
    out[v+str(i)]=np.squeeze(f[v][r,c])
 print(k,len(z.cache),flush=True)
 return out
def fetch(date):
 prefix=f'AHI-L2-FLDK-Clouds/{date[:4]}/{date[4:6]}/{date[6:]}/0300/'
 r=session().get(base,params={'list-type':'2','prefix':prefix},timeout=30);r.raise_for_status()
 entries=[(x.findtext('{*}Key'),int(x.findtext('{*}Size'))) for x in ET.fromstring(r.content).findall('{*}Contents')]
 a,b=[next(x for x in entries if 'AHI-'+v+'_' in x[0]) for v in ['CHGT','CPHS']]
 p=product(a);q=product(b)
 for i in range(2):
  for v in ('Latitude','Longitude'):
   k=v+str(i);assert np.allclose(p[k],q[k],atol=1e-4)
 p.update(q)
 np.savez_compressed(f'out/{date}.npz',sources=[a[0],b[0]],**p)
if __name__=='__main__':
 Path('out').mkdir(exist_ok=True)
 dates=[f'{y}{m:02}{d:02}' for y in (2024,2025) for m in range(1,13) for d in ([3,7,12,17,21,27] if y==2024 else [3,21,27])]
 for date in dates[int(sys.argv[1])::12]:
  try:fetch(date)
  except Exception as e:print(date,repr(e),flush=True)
