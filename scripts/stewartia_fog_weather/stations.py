from inputs_weather import climate as allowed
import csv,subprocess,concurrent.futures
from pathlib import Path
def mesh(x,y):
 a,b=int(x*80+1e-6),int(y*120+1e-6)
 return f'{b//80:02}{a//80-100:02}{b//10%8}{a//10%8}{b%10}{a%10}'
if not Path('history.csv').exists():subprocess.run(['curl','-fsSL','https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv','-o','history.csv'],check=True)
R={}
for r in csv.DictReader(open('history.csv')):
 if r['CTRY']!='JA' or not all(r[k] for k in ['LAT','LON','ELEV(M)']) or int(r['BEGIN'][:4])>2012 or int(r['END'][:4])<2019:continue
 y,x,z=map(float,[r['LAT'],r['LON'],r['ELEV(M)']])
 if not 30<=y<40 or not 129<=x<142 or not r['USAF'].endswith('0') or r['ICAO'].strip() or r['WBAN']!='99999':continue
 t=mesh(x,y)
 if t[:4] in allowed and Path('G02-22_'+t[:4]+'-jgd_GML.zip').exists():R[r['USAF']+r['WBAN']]=(x,y,z,t,r['STATION NAME'])
def fetch(arg):
 sid,y=arg
 p=Path(f'{sid}_{y}.csv')
 if p.exists():return
 r=subprocess.run(['curl','-fsSL','--max-time','120','--retry','2',f'https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{sid}.csv','-o',str(p)+'.tmp'])
 if not r.returncode and Path(str(p)+'.tmp').read_bytes().startswith(b'"STATION"'):Path(str(p)+'.tmp').rename(p)
if __name__=='__main__':
 print(len(R),[(i,v[-1]) for i,v in R.items() if v[2]>250],flush=True)
 with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,[(s,y) for y in [2019,2012,2016] for s in sorted(R,key=lambda k:-R[k][2])]))
