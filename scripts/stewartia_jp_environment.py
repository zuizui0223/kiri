import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
 from stewartia_gbif_all import *
from collections import Counter
def choose(x):
 return good(x) and (x.get('coordinateUncertaintyInMeters') or 0)<=10000 and 129<=x['decimalLongitude']<146 and 30<=x['decimalLatitude']<46
data=[x for x in jpdata if choose(x)]
tiles=Counter((int(x['decimalLatitude']),int(x['decimalLongitude'])) for x in data)
if __name__=='__main__':print(len(data),len(tiles),tiles)
def download(t):
 y,x=t
 n=f'Copernicus_DSM_COG_30_N{y}_00_E{x}_00_DEM'
 if not Path(n+'.tif').exists():
    code=subprocess.call(['curl','-fsSL','--retry','2','--max-time','70',f'https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif','-o',n+'.tif'])
    if code:print(t,code)
with ThreadPoolExecutor(8) as pool:list(pool.map(download,tiles))
def mesh(x,y):
 a,b=int(x*80+1e-6),int(y*120+1e-6)
 return f'{b//80:02}{a//80-100:02}{b//10%8}{a//10%8}{b%10}{a%10}'
def climate(t):
 n=f'G02-22_{t}-jgd_GML.zip'
 if not Path(n).exists():
    code=subprocess.call(['curl','-fsSL','--retry','2','--max-time','100',f'https://nlftp.mlit.go.jp/ksj/gml/data/G02/G02-22/{n}','-o',n])
    if code:print(t,code)
import zipfile,netCDF4,rasterio,numpy as np
from collections import defaultdict
ts={mesh(x['decimalLongitude'],x['decimalLatitude'])[:4] for x in data}
with ThreadPoolExecutor(6) as pool:list(pool.map(climate,ts))
swe=fetch('swe.nc','https://thredds.northwestknowledge.net/thredds/fileServer/TERRACLIMATE_ALL/climatology/TerraClimate_19912020_swe.nc','1f6a616824b94ec1d998fa90051eb17148d0862c5e764957bdf4e8bd02c12428')
d=netCDF4.Dataset(str(swe))
lat,lon=d['lat'][:].data,d['lon'][:].data
s=d['swe'][:3,1000:1600,9200:9900].max(0).filled(np.nan)
packs={n:p for p in Path('inputs').glob('Kiri_MCI_N*.zip') for n in zipfile.ZipFile(p).namelist()}
obs=defaultdict(list)
for x in data:
 k=mesh(x['decimalLongitude'],x['decimalLatitude'])
 obs[k].append(x)
coarse={k[:6] for k in obs}
met={}
for t in ts:
 with zipfile.ZipFile(f'G02-22_{t}-jgd_GML.zip') as z:
    with z.open(next(n for n in z.namelist() if n.endswith('geojson'))) as f:
        for line in f:
            if b'"G02_001"' not in line:continue
            v=json.loads(line.rstrip().rstrip(b','))['properties']
            k=str(v['G02_001'])
            if k[:6] not in coarse:continue
            m,p,h=[v['G02_'+j] for j in ('053','014','058')]
            if abs(m)<1000 and 0<p<100000:met[k]=(m/10,p/10,h if 0<=h<10000 else np.nan)
print('met',len(met),flush=True)
env={}
for y,x in tiles:
 n=f'N{y}E{x}_1991_2020_strict.tif'
 if n not in packs:print('missing',n);continue
 with zipfile.ZipFile(packs[n]) as z,rasterio.MemoryFile(z.read(n)) as m,m.open() as a:
    assert [a.descriptions[i-1] for i in [1,7,8,9,15]]==['annual','06','07','08','night']
    A=a.read([1,7,8,9,15],masked=True).astype('f').filled(np.nan)*np.array(a.scales)[[0,6,7,8,14],None,None]*100
 with rasterio.open(f'Copernicus_DSM_COG_30_N{y}_00_E{x}_00_DEM.tif') as d0:
    H=d0.read(1)
 for i in range(120):
    for j in range(80):
        X,Y=x+(j+.5)/80,y+(i+.5)/120
        k=mesh(X,Y)
        if k not in met:continue
        sl=np.s_[1190-i*10:1200-i*10,j*15:j*15+15]
        a=A[:,sl[0],sl[1]]
        mask=np.all(np.isfinite(a),axis=0)&(H[sl]>0)
        if mask.sum()<15:continue
        v=a[:,mask].mean(1)
        snow=s[np.argmin(abs(lat-Y))-1000,np.argmin(abs(lon-X))-9200]
        env[k]=[X,Y,H[sl][mask].mean(),*met[k],snow,v[0],np.average(v[1:4],weights=[30,31,31]),v[4]]
print('usable',len(env),len(set(obs)&set(env)))
import pickle
pickle.dump((env,obs),open('private_jp.pkl','wb'))
