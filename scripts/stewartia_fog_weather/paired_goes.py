from pathlib import Path
import pandas as pd,subprocess,concurrent.futures as cf, time,xml.etree.ElementTree as ET
def get(url,timeout):return subprocess.check_output(["curl","-fsSL","--max-time",str(timeout),url])
root='https://noaa-goes16.s3.amazonaws.com/'
df=pd.read_csv('offset_all10.csv.gz',dtype={'STATION':str})
def fetch(slot):
 t=pd.Timestamp(slot)
 name=t.strftime('%Y%j%H')
 f=Path('acmc/'+name+'.nc')
 if f.exists():return
 for k in range(3):
    try:
        r=get(root+'?list-type=2&prefix=ABI-L2-ACMC/'+t.strftime('%Y/%j/%H/')+'&max-keys=1',timeout=25)
        key=ET.fromstring(r).findtext('.//{*}Key')
        assert '_s'+name+'01' in key,key
        f.with_suffix('.txt').write_text(key)
        r=get(root+key,timeout=40)
        assert r.startswith(b'\x89HDF'),r[:30]
        f.write_bytes(r);return
    except Exception as e:
        if k==2: print(name,e,flush=True)
        time.sleep(1)
if __name__=='__main__':
 Path('acmc').mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(16) as pool:list(pool.map(fetch,df.slot.unique()))
