import sys,io,time,cv2,numpy as np,pandas as pd,h5py
from pathlib import Path
from sat_contact import H9,nav,s3_keys,get
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
st=pd.read_csv('st/stations.csv',dtype={'sid':str})
pix={s.sid:nav(s.lon,s.lat) for s in st.itertuples()}
def field(t):
 keys=s3_keys(f'AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/')
 key=next((k for k in keys if 'AHI-CHGT_' in k),None)
 if not key:return {}
 r=get(H9+'/'+key)
 if r is None:return {}
 with h5py.File(io.BytesIO(r.content)) as f:
  return {s:np.array(f['CldTopHght'][i-32:i+33,j-32:j+33],float) for s,(i,j) in pix.items()}
def run(t):
 a=field(t-pd.Timedelta(minutes=20));b=field(t-pd.Timedelta(minutes=10))
 rows=[]
 for s in a.keys()&b.keys():
  x,y=a[s],b[s]
  def render(x):return np.clip(np.where(x>0,x,0)/40,0,255).astype('uint8')
  flow=cv2.calcOpticalFlowFarneback(render(x),render(y),None,.5,3,13,4,5,1.2,0)
  u,v=np.median(flow[30:35,30:35],axis=(0,1))
  speed=np.hypot(u,v)
  if speed>20:continue
  r,c=round(32-v),round(32-u)
  rows.append(dict(sid=s,t=t.isoformat(),prev=y[32,32],adv=y[r,c],pixels=speed))
 print(t,len(rows),flush=True)
 return rows
times=[pd.Timestamp(f'{p}-{d:02} {hour:02}:00',tz='UTC') for p in pd.period_range('2023-08','2025-12',freq='M') for d,hour in [(3,0),(17,6)]]
idx=int(sys.argv[1])
with ThreadPoolExecutor(2) as pool:
 rows=[r for a in pool.map(run,times[idx::6]) for r in a]
assert rows
pd.DataFrame(rows).to_csv(out/f'flow{idx}.csv',index=False)
