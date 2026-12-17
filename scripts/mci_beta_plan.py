"""Audit global columns and identify tiles with structurally incomplete daylight sampling."""
import numpy as np
from kiri import mci
from pathlib import Path
import json,hashlib,csv,collections

def main():
    root=Path('global')
    with np.load(root/'columns.npz') as f:
        ids,lo,hi=[f[k] for k in ('ids','lo','hi')]
    tiles=[json.loads(l) for l in open(root/'terrain.jsonl')]
    names=Path('beta/candidates.txt').read_text().splitlines()
    assert sorted(t['name'] for t in tiles)==sorted(names) and len(tiles)==len(set(names))==26475
    assert np.all(np.diff(ids)>0) and len(ids)==287003 and (hi-lo+1).sum()==4884684
    l=np.full_like(lo,10000);h=np.full_like(hi,-1)
    for t in tiles:
        if not t['mountain']:continue
        k,a,b=np.asarray(t['bounds']).T
        j=np.searchsorted(ids,k)
        assert np.array_equal(ids[j],k)
        np.minimum.at(l,j,a);np.maximum.at(h,j,b)
    assert np.array_equal(l,lo) and np.array_equal(h,hi)
    # Same schedule every 365-day cycle. Deduplicate by day of year and UTC hour.
    lon,lat=mci.col_center(ids)
    missing=np.zeros(len(ids),dtype='uint16')
    for month in range(1,13):
        times={(t.day_of_year,t.hour):t for t in mci.slots(range(1991,2021),[month])}
        day=np.zeros(len(ids),bool);night=day.copy()
        for t in times.values():
            j=np.flatnonzero(~(day&night))
            if len(j)==0:break
            positive=mci.solar_elevation(t,lon[j],lat[j])>0
            day[j]|=positive;night[j]|=~positive
        missing[~(day&night)]|=1<<(month-1)
    cover=json.load(open('cover.json'))
    counts=collections.Counter()
    result=[]
    for t in tiles:
        if not t['mountain']:continue
        w=t['west']//3*3;s=t['south']//3*3
        name=f"{'N' if s>=0 else 'S'}{abs(s):02d}{'E' if w>=0 else 'W'}{abs(w):03d}"
        state=cover['tiles'][name]
        k=np.asarray(t['bounds'])[:,0]
        bad=missing[np.searchsorted(ids,k)]
        sun='none_complete' if (bad!=0).all() else ('partial' if (bad!=0).any() else 'complete')
        counts[state,sun]+=1
        result.append([t['name'],name,state,sun,t['mountain']])
    folder=Path('beta/global')
    folder.mkdir(exist_ok=True)
    with open(folder/'screen.csv','w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['tile','worldcover','availability','solar_columns','terrain_pixels']);out.writerows(result)
    report=json.load(open(root/'summary.json'))
    assert len(result)==report['mountain']
    report.update(worldcover_source=cover['source'],terrain_pixels=sum(t['mountain'] for t in tiles),
                  counts=[dict(availability=a,solar_columns=b,tiles=n) for (a,b),n in sorted(counts.items())],
                  terrain_sha256=hashlib.sha256((root/'terrain.jsonl').read_bytes()).hexdigest(),
                  columns_sha256=hashlib.sha256((root/'columns.npz').read_bytes()).hexdigest())
    (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':main()
