import pickle,json,numpy as np,rasterio,zipfile
from pathlib import Path
records=pickle.load(open('survey.pkl','rb'))
tiles=sorted({(int(v[3]),int(v[2])) for v in records})
ts=sorted({v[1][:4] for v in records})
coarse={v[1][:6] for v in records}
def mesh(x,y):
 a,b=int(x*80+1e-6),int(y*120+1e-6)
 return f'{b//80:02}{a//80-100:02}{b//10%8}{a//10%8}{b%10}{a%10}'
from stewartia_tc import swe as s, vy as lat, vx as lon
packs={n:p for p in Path('inputs').glob('Kiri_MCI_N*.zip') for n in zipfile.ZipFile(p).namelist()}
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
        snow=s[np.argmin(abs(lat-Y)),np.argmin(abs(lon-X))]
        env[k]=[X,Y,H[sl][mask].mean(),*met[k],snow,v[0],np.average(v[1:4],weights=[30,31,31]),v[4]]
pickle.dump(env,open('MCI.pkl','wb'))
