from pathlib import Path
import csv
import numpy as np
import rasterio as rio
from scripts.mountain_runs import write

def run():
    root=Path('lift')
    with open(root/'regions.csv') as f:regions=list(csv.DictReader(f))
    with open(root/'pairs.csv') as f:pairs=list(csv.DictReader(f))
    with open('horizon/pair_check.csv') as f:members=[a for a in csv.DictReader(f) if a['retained']=='1']
    checked=[];out=[];cohort=[]
    for rec in regions:
        a,b=rec['tile'],int(rec['month'])
        k,agl=int(rec['km']),int(rec['launch_agl'])
        d={key:float(x) for key,x in rec.items() if key!='tile'}
        assert abs(d['clear']+d['source_cloud']+d['source_sat']-d['valid'])<1.e-6
        assert abs(d['net']+d['ridge_only']+d['short']-d['clear'])<1.e-6
        assert abs(d['high_net']+d['low_net']-d['net'])<1.e-6
        summary=dict(tile=a,month=b,km=k,agl=agl,valid_pct=d['valid']/1.68,eligible_pct=d['clear']/1.68,
          net_pct=100*d['net']/d['clear'],ridge_pct=100*d['ridge_only']/d['clear'],
          low_sky_net_pct=100*d['low_net']/(d['clear']-d['high_clear']),
          high_sky_net_pct=100*d['high_net']/d['high_clear'],
          high_sky_ridge_pct=100*d['high_ridge']/d['high_clear'],cold_pct=100*d['cold_net']/d['net'] if d['net'] else '',
          rise_m=d['lift_m']/d['clear'],lcl_m=d['lcl_m']/d['clear'])
        if k==5 and agl==100:
            with rio.open(root/f'{a}_{b:02d}.tif') as f:
                def band(s):return f.read(f.descriptions.index(s)+1,masked=True)
                assert np.ma.all(band('net')+band('ridge_only')+band('short')==band('clear'))
                assert np.ma.all(band('net')+band('ridge_only')<=band('valid'))
                for key in ['net','clear','valid','ridge_only','high_net']:
                    v=band(key);r,c=np.where(~v.mask)
                    assert r.size==int(d['n'])
                    np.testing.assert_allclose(np.average(v[r,c],weights=np.cos(np.radians(f.transform.f+(r+.5)*f.transform.e))),d[key],atol=1e-5)
        out.append(summary)
        if a!='N30E130':continue
        panel=[x for x in pairs if int(x['month'])==b and int(x['km'])==k and int(x['launch_agl'])==agl]
        assert len(panel)==62
        x=lambda name:np.array([int(z[name]) for z in panel])
        n=x('both_clear')
        for outcome in ['net','ridge','sky']:
            high=x('A_'+outcome);low=x('B_'+outcome)
            assert ((high<=n)&(low<=n)).all()
            valid=n>0
            cohort.append(dict(month=b,km=k,agl=agl,metric=outcome,pairs=int(valid.sum()),median_common=np.median(n),
             high_pct=100*np.mean(high[valid]/n[valid]),low_pct=100*np.mean(low[valid]/n[valid]),
             higher_A=int((high>low).sum()),same=int(((high==low)&valid).sum()),higher_B=int((high<low).sum())))
        if k==5 and agl==100:
            for j,p in enumerate(panel):
                assert p['pair']==members[2*j]['pair']==members[2*j+1]['pair']
                p.update({f'{s}_{key}':members[2*j+i][key] for i,s in enumerate('AB') for key in ['lon','lat','dsm','slope','aspect','flux','exact_share_50']})
                checked.append(p)
    write(root/'report.csv',out);write(root/'pair_summary.csv',cohort);write(root/'field_pairs.csv',checked)
if __name__=='__main__':run()
