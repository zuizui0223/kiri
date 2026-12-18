from layer_plants import *
from stewartia_tc import swe,vy,vx
from inputs_weather import fetch
import zipfile
def mesh(x,y):
 a,b=int(x*80),int(y*120)
 return f'{b//80:02}{a//80-100:02}{b//10%8}{a//10%8}{b%10}{a%10}'
rr={t:records(k) for t,k in taxa.items()}
xy=sorted(set(coord(r) for rows in rr.values() for r in rows if coord(r)))
keys={mesh(*pt):i for i,pt in enumerate(xy)}
assert len(keys)==len(xy)==822
E=np.full((len(xy),4),np.nan)
for name in sorted(set(tile(*k) for k in xy)):
 pts=[k for k in xy if tile(*k)==name]
 with rasterio.open('Copernicus_DSM_COG_30_'+name+'_00_DEM.tif') as ds:
    for pt,v in zip(pts,ds.sample(pts)):E[keys[mesh(*pt)],0]=max(0,v[0])
for t in sorted({k[:4] for k in keys}):
 fn=Path(f'G02-22_{t}-jgd_GML.zip')
 if not fn.exists():
    u=f'https://nlftp.mlit.go.jp/ksj/gml/data/G02/G02-22/{fn}'
    if subprocess.call(['curl','-fsSL','--retry','2',u,'-o',str(fn)]):continue
 with zipfile.ZipFile(fn) as z:
    with z.open(next(n for n in z.namelist() if n.endswith('geojson'))) as f:
        for line in f:
            if b'"G02_001"' not in line:continue
            v=json.loads(line.rstrip().rstrip(b','))['properties']
            k=str(v['G02_001'])
            if k not in keys:continue
            i=keys[k];x,y=xy[i]
            a,p=[v['G02_'+j] for j in ('053','014')]
            if abs(a)<1000 and 0<p<100000:E[i,1:]=[a/10,p/10,swe[abs(vy-y).argmin(),abs(vx-x).argmin()]]
m,d,b=np.load('plant_normals.npy')
wet,cd=np.load('plant_normals_wet.npy')
p=wet[:,0]
W=(m-cd)/p[:,None];D=cd/(1-p[:,None])
values=dict(wet_band=mean600(W),dry_ground=D[:,0],wet_ground=W[:,0],wet_gradient=mean600(W)-W[:,0],band=mean600(m),wet_share=p)
ok=np.isfinite(E).all(1)&np.isfinite(values['band'])
print(len(E),np.isfinite(E).sum(0),ok.sum(),flush=True)
proj=Transformer.from_crs(4326,6933,always_xy=True)
ix=[set(keys[mesh(*coord(r))] for r in rows if coord(r)) for rows in rr.values()]
def xyz(i):
 x,y=np.deg2rad(np.array(xy)[i]).T
 return 6371*np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
with open('phase_gbif.csv','w') as f:
 w=csv.writer(f);w.writerow('first second frame variable n blocks gap_km dz dt dp dswe delta_pp lo hi'.split())
 for u,v in [(1,0),(2,0),(2,1)]:
    A=np.array(sorted(ix[u]-ix[v]));B=np.array(sorted(ix[v]-ix[u]))
    dist=cdist(xyz(A),xyz(B))
    gap=abs(E[A,None,:]-E[B])
    for label,lim in [('common',[100,1e8,1e8,1e8]),('climate',[100,1.,300,30])]:
        good=(dist<=100)&(gap<=lim).all(2)&ok[A,None]&ok[B]
        cost=np.where(good,dist/100+(gap/lim).sum(2),1e6)
        aa,bb=linear_sum_assignment(cost);h=good[aa,bb]
        aa,bb=aa[h],bb[h];a,b=A[aa],B[bb]
        if not len(a):continue
        mid=(np.array(xy)[a]+np.array(xy)[b])/2
        g=np.unique(np.floor(np.array(proj.transform(*mid.T)).T/100000),axis=0,return_inverse=True)[1].ravel()
        for k,vec in values.items():
            delta=100*(vec[a]-vec[b])
            z=np.array([[sum(g==j),sum(delta[g==j])] for j in np.unique(g)])
            boot=z[np.random.default_rng(311).integers(len(z),size=(4999,len(z)))].sum(1)
            ci=np.percentile(boot[:,1]/boot[:,0],[2.5,97.5]) if len(z)>=5 else [np.nan,np.nan]
            w.writerow([list(taxa)[u],list(taxa)[v],label,k,len(a),len(z),*np.round([dist[aa,bb].mean(),*gap[aa,bb].mean(0),delta.mean(),*ci],5)])
