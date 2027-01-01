"""RF66: diagnose RF63 applicability with original unfiltered fern atlas.
No relaxation of RF63, no predictions on unsupported cells, no observation fit.
GSI summit control points have no fog observations and are coverage checks only.
"""
from pathlib import Path
import json
import pandas as pd,numpy as np
from pyproj import Transformer
import geopandas as gp
import rf37_fern_traits as r
O=Path('rf66');O.mkdir(exist_ok=True)
g,comm,t=r.prepare()
h=pd.read_csv('prep/grids.csv')
required=r.BASE+r.A+r.S+r.H+r.D
assert set(h.k)==set(g[(g.mountain_fraction>=.30)&(g.mountain_pixels>=30)&(g.abundance>=50)].dropna(subset=required).k)
shape=gp.read_file(r.SRC/'japan_ferns_shape_full.gpkg')
bb=shape.geometry.bounds
tf=Transformer.from_crs(4326,shape.crs,always_xy=True)
def d(a,b,c):return a+b/60+c/3600
D=pd.read_csv('rf65/frozen_sites.csv')[['site','lat','lon','elev','method','atlas_ok']].assign(kind='archival_fog_anchor')
R=[]
for name,lat,lon,z in [
 ('Sobo',(32,49,41),(131,20,49),1756),('Katamuki',(32,50,20),(131,28,33),1605),
 ('Kunimi',(32,32,50),(131,1,6),1739),('Ichifusa',(32,18,42),(131,6,4),1721),
 ('Eshiro_Tsuno',(32,22,14),(131,4,34),1607),('Morotsuka',(32,38,5),(131,17,15),1342),
 ('Okue',(32,44,16),(131,30,47),1644)]:
    R.append(dict(site=name,lat=d(*lat),lon=d(*lon),elev=z,kind='GSI_summit_coverage_only'))
C=pd.concat([D,pd.DataFrame(R)],ignore_index=True)
x,y=tf.transform(C.lon.to_numpy(),C.lat.to_numpy());C['k']=r.grid_key(x,y,bb.minx.min(),bb.miny.min())
shape['k']=r.grid_key((bb.minx+bb.maxx)/2,(bb.miny+bb.maxy)/2,bb.minx.min(),bb.miny.min())
C['raw_atlas_cell']=C.k.isin(shape.k)
C=C.merge(g[['k','grids','mountain_fraction','mountain_pixels','abundance','richness']+list(dict.fromkeys(required))].loc[:,lambda a:~a.columns.duplicated()],on='k',how='left',validate='m:1')
C['in_prep']=C.k.isin(h.k)
C['fraction_ok']=C.mountain_fraction.ge(.30);C['pixels_ok']=C.mountain_pixels.ge(30);C['abundance_ok']=C.abundance.ge(50);C['all_features_ok']=C[required].notna().all(axis=1)
C['fern_data_and_env_ok']=C.raw_atlas_cell&C.pixels_ok&C.abundance_ok&C.all_features_ok
C['excluded_only_fraction']=C.fern_data_and_env_ok&~C.fraction_ok
C['filmy_atlas_species']=C.grids.map(pd.Series(comm[t.index[t.filmy.eq(1)]].sum(axis=1)))
C.to_csv(O/'target_coverage.csv',index=False)
S=C[['site','kind','k','raw_atlas_cell','in_prep','mountain_fraction','mountain_pixels','abundance','filmy_atlas_species','all_features_ok','excluded_only_fraction']]
print(S.to_string(index=False),flush=True)
(O/'decision.json').write_text(json.dumps(dict(product_modified=False,original_gates_unchanged=True,prepared_grids=len(h),raw_mountain_atlas_grids=len(g),targets=json.loads(S.to_json(orient='records')),source='https://cyberjapandata.gsi.go.jp/3d/mountain/mountain.html',limits='GSI summit points are not fog observations. Raw atlas incidence does not establish local biological abundance; 30% mountain fraction gate inherited from RF37/RF38. No new candidate prediction or modification to RF63. Missing values not imputed.'),indent=2))
