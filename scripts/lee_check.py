"""Check each layer and replay Yakushima pixels from paired data with NO partner filter."""
import csv,hashlib
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.lee_report import load,panel,ROOT
from scripts.lee_map import FIELDS
from scripts.mountain_runs import write

def path_check(m,x,tr):
    a=load(m);b=panel(a,a['clear'])
    j=b['j']
    rows,cols=rio.transform.rowcol(tr,a['lon'],a['lat'])
    hits={}
    r=b['ridge_exact'];n=b['net_exact'];end=b['end_gkg']>=.01
    for key,vals in dict(eligible=r|~r,ridge=r,warm_ridge=r&(b['min_K']>=273.15),net=n,
                net_repeat=n&(b['episodes']>=2),net_end001=n&end,
                reformed=n&end&(b['maxgap_m']>=100.-1e-7),arrive_any=r&(b['end_gkg']>0.),
                arrive_001=r&end).items():
        hits[key]=np.bincount(j,weights=vals.astype(float),minlength=124)
    for key,var in [('after_m','after_m'),('after_s','after_s'),('extra_m','extra_m'),('end_gkg','end_gkg'),('peak_gkg','max_gkg')]:
        counts=np.bincount(j[r],weights=b[var][r],minlength=124)
        hits[key]=np.divide(counts,hits['ridge'],out=np.full(124,-9999.),where=hits['ridge']>0)
    for key,v in hits.items():
        test=x[key][rows,cols].filled(-9999).astype(float)
        np.testing.assert_allclose(test,v,atol=1e-3 if key.endswith(('_m','_s')) else 1e-6,rtol=0)
    return len(j)

def main():
    index=[];report=[];rows=[]
    for tile in ['N30E130','N38E138']:
        static=Path('layers')/tile/'static'/f'{tile}_static_dsm_height_m.tif'
        with rio.open(static) as f:tr=f.transform;shape=f.shape
        for month in [2,7]:
            root=ROOT/'layers'/tile/f'2020{month:02d}01-07'
            x={}
            with open(ROOT/f'map_{tile}_{month:02d}.csv') as f:stats=next(csv.DictReader(f))
            assert 'reformed_n' in stats
            report.append(stats)
            for key,(unit,label) in FIELDS.items():
                path=root/(key+'.tif')
                with rio.open(path) as f:
                    assert f.transform.almost_equals(tr) and f.shape==shape and f.crs.to_epsg()==4326 and f.nodata==-9999
                    assert f.tags(ns='IMAGE_STRUCTURE').get('LAYOUT')=='COG' and f.descriptions==(key,) and f.units==(unit,)
                    v=x[key]=f.read(1,masked=True).astype(float)
                    assert np.isfinite(v.compressed()).all() and v.min()>=0
                    if unit=='count':
                        np.testing.assert_array_equal(v.mask,x['eligible'].mask)
                        assert np.all(v.compressed()%1==0) and v.max()<=168
                    else:
                        base=x['net_end001' if key=='reformed_share' else 'ridge']
                        np.testing.assert_array_equal(v.mask,(base<=0).filled(True))
                    index.append(dict(path=path.relative_to(ROOT/'layers'),metric=key,unit=unit,definition=label,
                            denominator='' if unit=='count' else ('net_end001' if key=='reformed_share' else 'ridge'),
                            valid=v.count(),min=v.min(),max=v.max(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for field,den,num in [('fraction_001','ridge','arrive_001'),('reformed_share','net_end001','reformed')]:
                check=x[den].filled(0)>0
                np.testing.assert_allclose(x[field][check],x[num][check]/x[den][check],atol=1e-7)
            for k,col in [('eligible','eligible'),('ridge','ridge_hours'),('net_end001','net_end001_n'),('reformed','reformed_n'),
                         ('arrive_001','end_001_n'),('arrive_any','end_any_n')]:
                assert x[k].sum()==int(stats[col])
            assert np.all(x['extra_m']<=x['after_m']+.0001)
            assert np.all(x['net']+x['ridge']<=x['eligible'])
            assert np.all(x['reformed']<=x['net_end001'])
            assert np.all(x['reformed']<=x['net_repeat'])
            assert np.all(x['arrive_001']<=x['arrive_any']) and np.all(x['arrive_any']<=x['ridge'])
            assert np.all(x['peak_gkg']>=x['end_gkg'])
            # Recompute region-level estimates from the cropped map only.
            weights=np.cos(np.radians(tr.f+(np.arange(shape[0])+.5)*tr.e))[:,None]
            for n,d,k in [('reformed','net_end001','reformed_pct'),('arrive_001','ridge','end_001_pct')]:
                value=100*np.sum(x[n]*weights)/np.sum(x[d]*weights)
                assert abs(value-float(stats[k]))<1.e-8
            n_pair=path_check(month,x,tr) if tile=='N30E130' else 0
            rows.append(dict(tile=tile,month=month,cog_count=len(x),nvalid=x['eligible'].count(),
               independently_replayed_eligible_site_hours=n_pair,checked='ok'))
    assert len(index)==64
    write(ROOT/'layers/index.csv',index)
    write(ROOT/'regions.csv',report)
    write(ROOT/'verification.csv',rows)
    print(rows)
if __name__=='__main__':main()
