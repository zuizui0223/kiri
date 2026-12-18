from mtn_pairs import *
import bz2
folder=Path('mtn_ahi');folder.mkdir(exist_ok=True)
def grab(job):
 T,ch=job
 name=f'HS_H08_{T:%Y%m%d_%H%M}_B{ch}_JP01_R20_S0101.DAT.bz2'
 p=folder/name
 if p.exists():return
 url=f'https://noaa-himawari8.s3.amazonaws.com/AHI-L1b-Japan/{T:%Y/%m/%d/%H%M}/'+name
 r=subprocess.run(['curl','-sfL','--max-time','45','--retry','1',url],stdout=subprocess.PIPE)
 if r.stdout.startswith(b'BZh'):p.write_bytes(r.stdout)
 else:print(name,r.returncode,flush=True)
if __name__=='__main__':
 jobs=sorted(set((stamp(n)-dt.timedelta(minutes=offset),ch) for n in N for offset,ch in [(10,13),(10,15),(40,13)]))
 with concurrent.futures.ThreadPoolExecutor(9) as pool:list(pool.map(grab,jobs))
