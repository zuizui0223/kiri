from stations import *
import json,zipfile,pickle,numpy as np,glob
from scipy.ndimage import uniform_filter
climate={}
from inputs_weather import dem,climate as allowed
for f in glob.glob('G02-22*zip'):
 if f[7:11] not in allowed:continue
 with zipfile.ZipFile(f) as z:
    with z.open(next(n for n in z.namelist() if n.endswith('geojson'))) as g:
        for line in g:
            if b'"G02_001"' not in line:continue
            a=json.loads(line.rstrip().rstrip(b','))['properties']
            k=a['G02_001']
            cols=np.array([a[f'G02_{j:03}'] for j in [*range(2,14),*range(15,51),*range(59,71),*range(72,84)]],float)/10
            if abs(cols).max()>=5000:continue
            climate[k]=cols
print('valid',len(climate))
# grid-based topographic position relative to 5 and 20 km neighbourhoods
import rasterio as rio
H=np.zeros((1200,1040));valid=np.zeros_like(H)
def index(k):
    return (int(k[:2])*8+int(k[4]))*10+int(k[6])-3600,((int(k[2:4])+100)*8+int(k[5]))*10+int(k[7])-10320
for f in glob.glob('Copernicus*DEM.tif'):
 if f[22:33] not in dem:continue
 with rio.open(f) as d:
    x,y=round(d.transform.c),round(d.transform.f)-1
    if not 129<=x<142 or not 30<=y<40:continue
    u,v=(y-30)*120,(x-129)*80
    h=d.read(1)[::-1].reshape(120,10,80,15)
    H[u:u+120,v:v+80]=np.maximum(0,h).mean((1,3))
    valid[u:u+120,v:v+80]=1
neigh=[]
for size in [5,21]:
    n=uniform_filter(valid,size).clip(1e-7)
    a=uniform_filter(H,size)/n
    sd=np.maximum(0,uniform_filter(H**2,size)/n-a**2)**.5
    neigh.extend([H-a,sd])
def features(k):
 if k not in climate:return
 i,j=index(k)
 if not (0<=i<1200 and 0<=j<1040 and valid[i,j]):return
 x,y=129+(j+.5)/80,30+(i+.5)/120
 z=H[i,j]
 m=climate[k]
 hi,lo,t=m[12:48].reshape(12,3).T
 rain=m[:12]
 sun=m[48:60]
 rad=m[60:72]
 a=np.arange(12)*np.pi/6
 X=np.c_[np.ones(12)*z,np.sin(a),np.cos(a),t,hi-lo,np.log1p(rain),sun,rad,np.tile([n[i,j] for n in neigh],(12,1))]
 return np.column_stack([np.vstack([X,X]),np.repeat([0.,1.],12)])
station={s:features(r[3]) for s,r in R.items() if features(r[3]) is not None}
print('stations',len(station),[(R[s][-1],round(station[s][0,0])) for s in station if R[s][2]>=300])
pickle.dump(station,open('stations.pkl','wb'))
if not Path("MCI.pkl").exists():raise SystemExit(0)
grid={k:features(k).astype('f') for k in pickle.load(open('MCI.pkl','rb')) if features(k) is not None}
print('grid',len(grid))
pickle.dump(grid,open('grid.pkl','wb'))
