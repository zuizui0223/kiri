import csv,json
from shapely.geometry import shape,box
from collections import defaultdict
from terrain_project import center
from pathlib import Path
jp=shape(next(f['geometry'] for f in json.load(open('land'))['features'] if f['properties']['ADM0_A3']=='JPN'))
rows=list(csv.DictReader(open('satellite_mesh.csv')))
coords=[(*center(r['mesh2']+'55'),float(r['excess_pp'])) for r in rows]
xmin=min(x for x,y,p in coords)-.55;xmax=max(x for x,y,p in coords)+.55
ymin=min(y for x,y,p in coords)-.5;ymax=max(y for x,y,p in coords)+.5
sx=870/(xmax-xmin);sy=sx/.82
height=int((ymax-ymin)*sy)+220
def xy(x,y):return round(45+(x-xmin)*sx),round(134+(ymax-y)*sy)
land=[]
for polygon in jp.geoms:
 if polygon.area<.014:continue
 g=polygon.intersection(box(xmin,ymin,xmax,ymax)).simplify(.034)
 if g.is_empty or g.geom_type!='Polygon':continue
 land.append('M'+' '.join('%d,%d'%xy(x,y) for x,y in g.exterior.coords)+'Z')
s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" width="960" height="{height}" font-family="sans-serif" fill="#183447">',
'<rect width="100%" height="100%" fill="#fbfcfe"/>',
'<text x="44" y="37" font-size="15" fill="#376571">KIRI　 /　 MODIS　 2016　 •　 619 MESHES</text>',
'<text x="44" y="77" font-size="29" font-weight="bold">地形から予測した値と衛星で見えた低い雲頂の差</text>',
'<text x="44" y="108" font-size="16">有効な雲頂観測のうち地表から2 km未満の割合　｜　衛星観測 − 地形モデル</text>',
'<path fill="#e2e8ea" stroke="#b2bfc2" stroke-width="0.85" d="'+''.join(land)+'"/>']
colors=['#903d1b','#ca662e','#e7a36d','#fed6aa','#c7e2db','#72c0bb','#26848e','#104c73']
groups=defaultdict(list)
for lon,lat,p in coords:
 x,y=xy(lon-.06875,lat+.04583)
 groups[sum(p>=v for v in [-9,-6,-3,0,3,6,9])].append(f'M{x} {y}h{sx/8:.1f}v{sy/12:.1f}h{-sx/8:.1f}Z')
for i,c in enumerate(colors):
 s.append(f'<path fill="{c}" d="'+''.join(groups[i])+'"/>')
 s.append(f'<rect fill="{c}" x="{45+54*i}" y="182" width="54" height="17"/>')
 if i:s.append(f'<text x="{45+54*i}" y="219" text-anchor="middle" font-size="14">{3*i-12}</text>')
s.extend(['<text x="45" y="170" font-size="15">予測より少ない　　　　　差（ポイント）　　　　　多い</text>',f'<text x="45" y="{height-47}" font-size="15">灰色は解析対象外。色は霧の発生率を示すものではありません。</text>',f'<text x="45" y="{height-21}" font-size="12">NASA GIBS / Terra &amp; Aqua MODIS　·　Copernicus DEM　·　Natural Earth</text>','</svg>'])
Path('modis_map.svg').write_text('\n'.join(s))
