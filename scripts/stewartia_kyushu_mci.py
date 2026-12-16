"""Run beside stewartia_gbif_all.py, 12 Copernicus DEM tiles and Kiri ZIP."""
import contextlib,io,zipfile,hashlib,functools
from pathlib import Path
import numpy as np,rasterio as rio
with contextlib.redirect_stdout(io.StringIO()):
    from stewartia_gbif_all import good,jpdata,taxa,grid
pack=Path('Kiri_MCI_N30_N34.zip')
assert hashlib.sha256(pack.read_bytes()).hexdigest()=='6f4117c062d39d5bb20405c3659437afe3eb9e0e28d5a7a6f728298c3c054dd6'
z=zipfile.ZipFile(pack)
M=np.full((4800,3600),np.nan,dtype='f')
H=M.copy()
for y in range(30,34):
 for x in range(129,132):
    n=f'N{y}E{x}_1991_2020_strict.tif'
    if n not in z.namelist():continue
    r,c=(33-y)*1200,(x-129)*1200
    sl=np.s_[r:r+1200,c:c+1200]
    with rio.MemoryFile(z.read(n)) as m,m.open() as a:
        assert a.descriptions[0]=='annual'
        M[sl]=a.read(1,masked=True).astype('f').filled(np.nan)*a.scales[0]
        tr=a.transform
    with rio.open(f'Copernicus_DSM_COG_30_N{y}_00_E{x}_00_DEM.tif') as d:
        assert abs(tr.c-d.transform.c)<0.0005 and abs(tr.f-d.transform.f)<0.0005
        H[sl]=d.read(1)
M[H<=0]=np.nan
@functools.lru_cache(None)
def extract(x,y,radius):
    i,j=(34-y)*1200,(x-129)*1200
    a=int(radius/74)+2
    I,J=np.mgrid[max(0,int(i)-a):min(4800,int(i)+a+1),max(0,int(j)-a):min(3600,int(j)+a+1)]
    w=np.cos(np.deg2rad(34-(I+.5)/1200))
    keep=(((I+.5-i)*92.5)**2+((J+.5-j)*92.77*w)**2<=radius**2)&np.isfinite(M[I,J])
    if not keep.any():return np.nan,np.nan
    return tuple(np.average(b[I,J][keep],weights=w[keep]) for b in [M,H])
def get(region,mode,exclude='',fixed=0):
    out=[]
    for x in jpdata:
        if x['area']!=region or not good(x) or x['datasetKey']==exclude:continue
        u=x.get('coordinateUncertaintyInMeters') or 0
        if u>10000 or (not u and mode=='known'):continue
        pos=x['decimalLongitude'],x['decimalLatitude']
        m,h=extract(*pos,fixed or max(1000,u))
        out.append((x['speciesKey'],pos,m*100,h,x['datasetKey'],grid(x,50),u,x.get("year") or 0))
    return sorted(out,key=lambda v:v[6])
def summarize(rows,unit='xy'):
    groups=[]
    for k in taxa:
        a=[v for v in rows if v[0]==k and np.isfinite(v[2])]
        if unit=='xy':a=list({v[1]:v for v in a}.values())
        groups.append(a)
    a,b,c=groups
    diff=lambda x,y:np.mean([v[2] for v in y])-np.mean([v[2] for v in x]) if x and y else np.nan
    raw=diff(a,b)
    pairs=a+b
    adj=np.nan
    if a and b:
        X=np.array([[1,int(v[0]==list(taxa)[1]),v[3]/1000] for v in pairs])
        if np.linalg.matrix_rank(X)==3:
            adj=np.linalg.lstsq(X,[v[2] for v in pairs],rcond=None)[0][1]
    common={v[5] for v in a}&{v[5] for v in b}
    within=np.mean([diff([v for v in a if v[5]==g],[v for v in b if v[5]==g]) for g in common]) if common else np.nan
    return [len(g) for g in groups]+[round(np.mean([v[i] for v in g]),4) if g else np.nan for i in [2,3] for g in groups]+[round(raw,4),round(adj,4),len(common),round(within,4)]
print('region mode unit excluded nN nH nS mN mH mS zN zH zS diff adjusted blocks within')
for region in ['Kyushu','Yakushima']:
 for mode in ['known','expanded']:
    d=get(region,mode)
    for unit in ['rows','xy']:
        print(region,mode,unit,'none',*summarize(d,unit))
    if region=='Kyushu':
        for ds in sorted({v[4] for v in d}):
            print(region,mode,'xy',ds,*summarize(get(region,mode,ds)))
        print(region,mode,'xy','fixed10km',*summarize(get(region,mode,fixed=10000)))
        print(region,mode,'xy','missingMCI',sum(not np.isfinite(v[2]) for v in d))
for mode in ['known','expanded']:
    d=get('Kyushu',mode)
    xy={v[1] for v in d if v[0]!=5528305 and np.isfinite(v[2])}
    a=np.array([summarize([v for v in d if v[1]!=p])[10] for p in xy])
    print('delete_one_xy_adjusted',mode,len(a),np.nanmin(a),np.nanmax(a),sum(a>0))
nies='b471e8c8-237a-4444-b2ef-0d5ba1903ead'
d=get('Kyushu','expanded')
print('NIES finite rows',sum(v[4]==nies and np.isfinite(v[2]) for v in d))
print('Kyushu expanded rows',nies,*summarize(get('Kyushu','expanded',nies),'rows'))
valid={(v[0],v[1]) for v in d if np.isfinite(v[2])}
print('Kyushu expanded xy matched10km',*summarize([v for v in get('Kyushu','expanded',fixed=10000) if (v[0],v[1]) in valid]))
for mode in ['known','expanded']:
    print('Kyushu',mode,'xy period',*summarize([v for v in get('Kyushu',mode) if 1991<=v[7]<=2020]))
