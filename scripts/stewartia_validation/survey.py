"""Survey frames, no GBIF target-dependent tile selection. Use private working directory."""
from pathlib import Path
import zipfile,io,csv,hashlib,subprocess,pickle
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
def source(fn,url,digest):
 if not Path(fn).exists():subprocess.run(['curl','-fsSL','--retry','3',url,'-o',fn],check=True)
 assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==digest
 return zipfile.ZipFile(fn)
a=source('veg.zip','https://gbif.jp/ipt/archive.do?r=biodic_veg2-3','ddecdbeb879a8077eed23fecb60f68e90694e3c92d73b1cc6bb01e24761cfff3')
b=source('veg67.zip','https://www.gbif.jp/ipt/archive.do?r=veg6-7_plantae','0667f58c6ffe4adb9e7d05a298ae4063aa8f6954e11b52ac97682ad30f79766a')
def tab(z,name='occurrence'):
 return csv.DictReader(io.TextIOWrapper(z.open(name+'.txt'),encoding='utf-8-sig'),delimiter='\t')
def xy(r):return float(r['decimalLongitude']),float(r['decimalLatitude'])
trees=set('Quercus Fagus Carpinus Castanopsis Castanea Betula Acer Magnolia Abies Tsuga Pinus Picea Fraxinus Zelkova Ulmus Prunus Cerasus Pterocarya Tilia Cercidiphyllum Aesculus Lithocarpus Machilus Camellia Ilex Chamaecyparis Cryptomeria'.split())
def mesh(x,y):
 a,b=int(x*80+1e-6),int(y*120+1e-6)
 return f'{b//80:02}{a//80-100:02}{b//10%8}{a//10%8}{b%10}{a%10}'
events={r['eventID']:xy(r) for r in tab(a,'event') if r['coordinateUncertaintyInMeters']=='7071'}
records=[]
for src,z in [('23',a),('67',b)]:
 groups=defaultdict(set);coords=defaultdict(set);date=defaultdict(set)
 for r in tab(z):
    if src=='23':
        k=r['eventID']
        if k not in events:continue
        pos=events[k]
    else:
        k=r['datasetID']
        if not k or not r['decimalLongitude'] or not r['decimalLatitude']:continue
        pos=xy(r)
    coords[k].add(pos);date[k].add(tuple(r.get(j) for j in ['year','month','day']))
    groups[k].add(r['scientificName'].strip())
 print(src,'groups',len(groups),'multicoord',sum(len(c)>1 for c in coords.values()),'multidate',sum(len(c)>1 for c in date.values()))
 for k,sp in groups.items():
    if len(coords[k])!=1 or len(date[k])>1:continue
    x,y=next(iter(coords[k]))
    if not (129<=x<142 and 30<=y<40):continue
    taxa={s.split()[0] for s in sp if s}
    if not trees&taxa:continue
    other={s for s in sp if not s.startswith(('Stewartia','Stuartia'))}
    labels=[int(any(s.startswith(('Stewartia '+t,'Stuartia '+t)) for s in sp)) for t in ('pseudocamellia','monadelpha','serrata')]
    records.append((src,mesh(x,y),x,y,len(other),len(trees&taxa),*labels))
 print(src,'eligible',sum(v[0]==src for v in records),'target',sum(v[0]==src and any(v[-3:]) for v in records))
pickle.dump(records,open('survey.pkl','wb'))
def download(t):
 y,x=t
 n=f'Copernicus_DSM_COG_30_N{y}_00_E{x}_00_DEM'
 if not Path(n+'.tif').exists():
    code=subprocess.call(['curl','-fsSL','--retry','2','--max-time','180',f'https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif','-o',n+'.tif'])
    if code:print(t,code)
def climate(t):
 n=f'G02-22_{t}-jgd_GML.zip'
 if not Path(n).exists():
    code=subprocess.call(['curl','-fsSL','--retry','2','--max-time','180',f'https://nlftp.mlit.go.jp/ksj/gml/data/G02/G02-22/{n}','-o',n])
    if code:print(t,code)
tiles=sorted({(int(v[3]),int(v[2])) for v in records})
ts=sorted({v[1][:4] for v in records})
print('input',len(tiles),len(ts),flush=True)
with ThreadPoolExecutor(8) as pool:
 list(pool.map(download,tiles))
 list(pool.map(climate,ts))
