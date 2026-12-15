"""GDAL + numpy. Input: N30E130 pilot artifact 16704485815."""
from osgeo import gdal
import numpy as np,sys,hashlib
gdal.UseExceptions()
assert hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()=='999cb9868a5e05d336144c50764e72474cc3609b0bdff4c510bdf82ad4a8f05f'
s=gdal.Open(sys.argv[1])
def read(i): return s.GetRasterBand(i).ReadAsArray()
keep=(read(18)>0)&(read(17)==0)
m=gdal.GetDriverByName('MEM').Create('',s.RasterXSize,s.RasterYSize,15,gdal.GDT_UInt16)
m.SetGeoTransform(s.GetGeoTransform())
m.SetProjection(s.GetProjection())
m.SetMetadata(dict(product='Kiri MCI Index pilot 2011-2020',calibration='none',quantity='Relative ERA5 cloud fraction at DSM height, not fog probability',mask='Kapos 1-6, tile-edge approximation, below_model_share zero',attribution=s.GetMetadataItem('attribution'),source='zuizui0223/kiri Actions 49179663232 artifact 16704485815'))
for i in range(1,16):
    v=read(i)
    ok=keep & np.isfinite(v)
    assert np.all((v[ok]>=0)&(v[ok]<=1))
    b=m.GetRasterBand(i)
    b.SetDescription(s.GetRasterBand(i).GetDescription().replace('cif_','index_'))
    b.SetScale(.00002)
    b.SetOffset(0)
    b.SetNoDataValue(65535)
    b.WriteArray(np.where(ok,np.rint(v*50000),65535).astype('uint16'))
gdal.Translate(sys.argv[2],m,format='COG',creationOptions=['COMPRESS=DEFLATE','RESAMPLING=AVERAGE'])
q=gdal.Open(sys.argv[2])
assert q.GetMetadataItem('LAYOUT','IMAGE_STRUCTURE')=='COG'
assert s.GetGeoTransform()==q.GetGeoTransform() and s.GetSpatialRef().IsSame(q.GetSpatialRef())
for i in range(1,16):
    b=q.GetRasterBand(i)
    a=b.ReadAsArray()
    v=read(i)
    ok=keep & np.isfinite(v)
    assert b.GetNoDataValue()==65535 and b.GetScale()==.00002 and b.GetOverviewCount()>0
    assert np.array_equal(a!=65535,ok)
    err=np.max(abs(a[ok]*.00002-v[ok]))
    assert err<=.0000101
    print(b.GetDescription(),ok.sum(),err,round(np.mean(a[ok]==0),4))
