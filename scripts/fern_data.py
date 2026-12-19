import pandas as pd,numpy as np,rasterio,zipfile,glob
from scipy.ndimage import label
d=pd.concat([pd.read_csv(f+'.csv.gz') for f in ['ferns','historical']]).drop_duplicates('key')
d=d[d.family.isin(['Hymenophyllaceae','Dryopteridaceae','Polypodiaceae','Aspleniaceae'])&d.occurrenceStatus.isin(['DETECTED','PRESENT'])].copy()
d['x']=d.decimalLongitude;d['y']=d.decimalLatitude
d=d[d.x.between(129,132,inclusive='left')&d.y.between(30,34,inclusive='left')].reset_index(drop=True)
d['target']=(d.family=='Hymenophyllaceae').astype(int)
d['quality']=np.select([d.coordinateUncertaintyInMeters<=1000,d.coordinateUncertaintyInMeters.isna()],['known','unknown'],default='coarse')
d['period']=np.select([d.year<=2010,d.year<=2020],['historical','old'],default='new')
M=np.zeros((4800,3600),np.float32)
for fn in glob.glob('Copernicus*.tif'):
 with rasterio.open(fn) as a:
  y,x=round(a.transform.f),round(a.transform.c)
  r,c=(34-y)*1200,(x-129)*1200
  M[r:r+1200,c:c+1200]=a.read(1)
L,_=label(M>0,np.ones((3,3)))
def ij(x,y):return np.clip(np.rint((34-y)*1200).astype(int),0,4799),np.clip(np.rint((x-129)*1200).astype(int),0,3599)
i,j=ij(d.x,d.y)
main,yaku=L[ij(131,32.5)],L[ij(130.5,30.35)]
assert main!=yaku and min(main,yaku)>0
d['region']=np.select([L[i,j]==main,L[i,j]==yaku],['Kyushu','Yakushima'],default='other')
d['z']=M[i,j]
d['tile']=['N%dE%d'%(y,x) for y,x in zip(d.y,d.x)]
d['unit']=np.floor(d.x*100).astype(int)*10000+np.floor(d.y*100).astype(int)
d['source']=d.datasetKey.str.startswith('50c9509d').astype(int)

from scripts.mci_pilot import load_climatology,point_layers,kapos_inputs,tile_spec,mci
from scripts.global_tile_pilot import terrain
clim=load_climatology('acc')
assert clim.year_bounds==(1991,2020) and clim.coverage_complete
d=d[(d.region!='other')&(d.quality!='coarse')].copy()
for tile,q in d.groupby('tile'):
 w,s=int(tile[4:]),int(tile[1:3])
 spec=tile_spec(w,s,3)
 z,lc,land,valid,_=terrain(w,s,spec)
 slope,rng,_=kapos_inputs(z,s+.5)
 i,j=rasterio.transform.rowcol(rasterio.Affine(*spec['transform']),q.x,q.y)
 i,j=np.clip(i,0,1199),np.clip(j,0,1199)
 ok=(valid&(mci.kapos_classes(z,slope,rng)>0))[i,j]
 i,j=np.asarray(i)[ok],np.asarray(j)[ok]
 if not len(i):continue
 a=point_layers(clim,w+(j+.5)/1200,s+1-(i+.5)/1200,z[i,j].astype(float))
 v=np.where(a['below_lowest_level_share']==0,np.rint(a['cif_annual'].astype('f4').astype(float)*50000)/50000,np.nan)
 d.loc[q.index[ok],'annual']=v
 print(tile,np.isfinite(v).sum(),flush=True)
print(d[d.annual.notna()].groupby(['region','period','quality']).target.agg(['size','sum']))
d.to_csv('points.csv.gz',index=False)
