import csv,pickle,zipfile,json,numpy as np,rasterio
from stewartia_tc import swe,vy,vx,vpd
from layer_normals import fetch_normals
from layer_fetch import sites
from pathlib import Path
def env():
    use=set(r['mesh2'] for r in csv.DictReader(open('satellite_mesh.csv')))
    rows={}
    for t in sorted({k[:4] for k in use}):
        with zipfile.ZipFile(f'G02-22_{t}-jgd_GML.zip') as z:
            with z.open(next(n for n in z.namelist() if n.endswith('geojson'))) as f:
                for line in f:
                    if b'"G02_001"' not in line:continue
                    v=json.loads(line.rstrip().rstrip(b','))['properties']
                    k=str(v['G02_001'])
                    if k[:6] not in use:continue
                    m,p=[v['G02_'+j] for j in ('053','014')]
                    if abs(m)<1000 and 0<p<100000:rows[k]=(m/10,p/10)
    out={}
    from collections import defaultdict
    tiles=defaultdict(list)
    for k,(m,p) in rows.items():
        x=100+int(k[2:4])+(int(k[5])*10+int(k[7])+.5)/80
        y=(int(k[:2])*80+10*int(k[4])+int(k[6])+.5)/120
        tiles[int(x),int(y)].append((k,x,y,m,p))
    for (i,j),rr in tiles.items():
        fn=Path(f'Copernicus_DSM_COG_30_N{j}_00_E{i}_00_DEM.tif')
        if not fn.exists():print('missing',fn);continue
        with rasterio.open(fn) as f:h=f.read(1)
        assert h.shape==(1200,1200)
        for k,x,y,m,p in rr:
            a=int((x-i)*80);b=int((y-j)*120)
            sl=h[1190-b*10:1200-b*10,15*a:15*a+15]
            if (sl>0).sum()<15:continue
            pos=abs(vy-y).argmin(),abs(vx-x).argmin()
            if np.isfinite(swe[pos]):out[k]=[x,y,sl[sl>0].mean(),m,p,swe[pos],vpd[pos]]
    return out
if __name__=='__main__':
    e=env()
    print('subcells',len(e),len({k[:6] for k in e}),flush=True)
    pickle.dump(e,open('phase_env.pkl','wb'))
    grid={k:(float(x),float(y),float(z),'JA') for k,(x,y,z,*_) in e.items()}
    grid.update({s:sites[s] for s in sites if sites[s][3]=='JA'})
    fetch_normals(grid,'phase_grid.npy')
