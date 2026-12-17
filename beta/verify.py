"""Run from repo root with batch 04 stats ZIPs and maps-4 in cache."""
import json,collections,hashlib,zipfile
from pathlib import Path
import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
ids=[16952790075,16952746285,16952746212,16952700606,16952640429,16952407504,16952407351,16952166128,16952108589,16951849515,16951607706,16951488260,16951233523,16950923480,16950798596]
data={}
for i in ids:
    with zipfile.ZipFile(f'cache/{i}.zip') as z:
        for f in z.namelist():
            a=json.loads(z.read(f))
            assert a['name'] not in data
            data[a['name']]=a
assert len(data)==300
r=dict(status=dict(collections.Counter(a['status'] for a in data.values())))
r['support_counts']=np.sum([a['counts'] for a in data.values() if 'counts' in a],axis=0).tolist()
r['terrain_positive']=sum(a['mountain']>0 for a in data.values())
print(r)
names=['annual']+[f'{m:02}' for m in range(1,13)]+['day','night']+[f'{s}_{m:02}' for s in ['day','night'] for m in range(1,13)]
tested=[]
with zipfile.ZipFile('cache/16952103348.zip') as z:
    for f in z.namelist():
        if not f.endswith('_strict.tif'):continue
        name=Path(f).name.split('_')[0]
        a=data[name]
        for suffix in ['support','strict']:
            with MemoryFile(z.read(f.replace('_strict.tif','_'+suffix+'.tif'))) as mem,mem.open() as src:
                assert src.crs.to_epsg()==4326 and src.width==src.height==1200
                assert src.tags(ns='IMAGE_STRUCTURE')['LAYOUT']=='COG'
                assert src.transform.almost_equals(from_origin(a['west'],a['south']+1,1/1200,1/1200))
                v=src.read()
                assert hashlib.sha256(v.tobytes()).hexdigest()==a[suffix]
                if suffix=='support':
                    assert src.count==1 and v.dtype==np.uint8
                    ok=v[0]==1
                    assert np.bincount(v.ravel(),minlength=4).tolist()==a['counts']
                else:
                    assert v.dtype==np.uint16 and src.nodata==65535 and list(src.descriptions)==names
                    assert list(src.scales)==[.00002]*39
                    for band in v:
                        assert np.array_equal(band!=65535,ok) and (band[ok]<=50000).all()
        tested.append(name)
assert len(tested)>0
r['verified_maps_4']=sorted(tested)
Path('beta/sample_qc.json').write_text(json.dumps(r,indent=2)+'\n')
print(tested)
