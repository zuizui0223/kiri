import bz2,struct,sys,csv,requests,datetime as dt,concurrent.futures as cf,time
import numpy as np
from pathlib import Path
pixels=np.array(sorted(int(r['pixel']) for r in csv.DictReader(open('lag/coords.csv'))))
def convert(raw):
 b=bz2.decompress(raw)
 assert b[598]==5 and struct.unpack_from('<HH',b,287)==(5500,550)
 assert struct.unpack_from('<H',b,1009)[0]==1101
 band,w,bits,err,off,gain,offset,a,d,e,_,_,_,c,h,k=struct.unpack_from('<HdHHH11d',b,601)
 assert band==13 and 10<w<11
 y,x=np.divmod(pixels,135)
 counts=np.frombuffer(b,'<u2',count=550*5500,offset=len(b)-6050000).reshape(550,5500)[y+290,x+1730]
 L=(gain*counts+offset)*1e6
 w*=1e-6
 with np.errstate(invalid='ignore'):
  T=h*c/(k*w*np.log1p(2*h*c*c/(w**5*L)))
  v=a+d*T+e*T*T
 return np.where((counts<2**bits)&(v>150)&(v<370),v,np.nan).astype('f4')
def fetch(t):
 key=t.strftime('AHI-L1b-FLDK/%Y/%m/%d/%H%M/HS_H09_%Y%m%d_%H%M_B13_FLDK_R20_S0310.DAT.bz2')
 for i in range(3):
  try:
   r=requests.get('https://noaa-himawari9.s3.amazonaws.com/'+key,timeout=40)
   if r.status_code==404:break
   r.raise_for_status()
   return convert(r.content)
  except Exception as exc:
   if i==2:print(key,repr(exc))
   time.sleep(1+i)
 return np.full(len(pixels),np.nan,'f4')
if __name__=='__main__':
 part=int(sys.argv[1])
 ts=sorted({dt.datetime.fromisoformat(r['utc'])+dt.timedelta(minutes=m) for r in csv.DictReader(open('lag/wind.csv')) for m in [-120,-60,-30,0,10,20,30,40]})[part::12]
 with cf.ThreadPoolExecutor(6) as pool:v=np.stack(list(pool.map(fetch,ts)))
 print(len(ts),np.isfinite(v).mean(),np.nanpercentile(v,[0,50,100]))
 Path('ir').mkdir(exist_ok=True)
 np.savez_compressed(f'ir/{part}.npz',times=[str(t) for t in ts],pixels=pixels,v=v)
 assert np.isfinite(v).mean()>.85
