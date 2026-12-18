from profile_fetch import *
import csv
D=Path('layer_data')
D.mkdir(exist_ok=True)
def candidates():
 rows={}
 for r in csv.DictReader(open('history.csv')):
    s=r['USAF']+r['WBAN']
    if not all(r[k] for k in ['LAT','LON','ELEV(M)']) or r['BEGIN']>'20180101' or r['END']<'20221231' or r['ICAO'].strip() or r['WBAN']!='99999':continue
    x,y,z=map(float,[r['LON'],r['LAT'],r['ELEV(M)']])
    if 4<=x<=22 and 44<=y<=52 and z>=300:rows[s]=(x,y,z,r['CTRY'])
 return rows
sites={**{s:(*R[s],'JA') for s in S},**candidates()}
dates=[dt.datetime(y,m,10,h) for h in (0,12,6,18,3,15,9,21) for y in [2012,2019] for m in range(1,13)]
def path(t,v,l):return D/(t.strftime('%Y%m%d%H')+'_'+v+str(l)+'.npz')
def download(job):
 t,v,l=job
 p=path(t,v,l)
 if p.exists():return
 tmp=p.with_suffix('.tmp')
 k=int((t-dt.datetime(1900,1,1)).total_seconds()/3600)
 u=f'{root}{v}/{k}.{l}.0.0'
 subprocess.run(['curl','-fsSL','--retry','2','--max-time','100',u,'-o',str(tmp)],check=True)
 buf=tmp.read_bytes()
 a=np.frombuffer(blosc.decompress(buf),'<f4').reshape(18,721,1440)[:11 if l==7 else 18]
 ix=np.array([[(int((90-y)*4)+i,int(x*4)+j) for i in (0,1) for j in (0,1)] for x,y,z,_ in sites.values()])
 col=a[:,ix[:,:,0],ix[:,:,1]]
 assert np.isfinite(col).all()
 np.savez_compressed(p,x=col,sha=hashlib.sha256(buf).hexdigest(),ids=list(sites))
 tmp.unlink()
if __name__=='__main__':
 print(len(sites),flush=True)
 jobs=[(t,v,l) for t in dates for v in (['geopotential','fraction_of_cloud_cover'] if t.hour==0 else ['fraction_of_cloud_cover']) for l in (6,7)]
 with concurrent.futures.ThreadPoolExecutor(9) as pool:
    fs=[pool.submit(download,j) for j in jobs]
    for i,f in enumerate(fs):
        try:f.result()
        except Exception as e:print(jobs[i],e,flush=True)
        if i%24==23:print(i+1,flush=True)
