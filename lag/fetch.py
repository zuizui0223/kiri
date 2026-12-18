import sys,datetime as dt,csv,concurrent.futures as cf
sys.path.insert(0,'scripts')
import ahi,numpy as np,h5py
from pathlib import Path
pixels=np.unique([int(r[k]) for r in csv.DictReader(open('lag/pairs.csv')) for k in ['a','b']])
y,x=np.divmod(pixels,135);Y=y+1390;X=x+1730
def read(t):
 prefix=t.strftime('AHI-L2-FLDK-Clouds/%Y/%m/%d/%H%M/')
 r=ahi.session().get(ahi.base,params={'list-type':'2','prefix':prefix},timeout=45);r.raise_for_status()
 for obj in ahi.ET.fromstring(r.content).findall('{*}Contents'):
  k=obj.findtext('{*}Key')
  if 'AHI-CHGT_' not in k:continue
  z=ahi.R(k,int(obj.findtext('{*}Size')))
  with h5py.File(z,'r') as f:
   h=f['CldTopHght'][Y.min():Y.max()+1,X.min():X.max()+1][Y-Y.min(),X-X.min()].ravel()
  np.savez_compressed(t.strftime('out/%Y%m%d%H%M.npz'),h=h,pixels=pixels,key=k)
  return True
 return False
def safe(t):
 for j in range(2):
  try:return read(t)
  except Exception as e:print(t,repr(e),flush=True)
 return False
if __name__=='__main__':
 Path('out').mkdir(exist_ok=True)
 times=sorted(set(dt.datetime.fromisoformat(r['utc']) for r in csv.DictReader(open('lag/wind.csv'))))[int(sys.argv[1])::16]
 with cf.ProcessPoolExecutor(4) as pool:ok=list(pool.map(safe,[t+dt.timedelta(minutes=m) for t in times for m in range(0,60,10)]))
 print(sum(ok),len(ok));assert sum(ok)>.8*len(ok)
