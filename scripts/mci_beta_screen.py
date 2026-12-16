"""Global phase 1, keeping the batch 04 DEM, Kapos and ERA5 window logic."""
import sys,json,hashlib,time,concurrent.futures
from pathlib import Path
import numpy as np
from kiri import mci
from kiri.grid import tile_spec
from scripts.mci_pilot import dem_tile,kapos_inputs
from scripts.mci_tile_bounds import tile_bounds

PARTS=100
def plan():
    for path,expected in [('beta/candidates.txt','b8b20d30157febc8c39ffd7d5374ff92ff4dc75a9269d2e11c8337dd117fbd4f'),('beta/reuse.jsonl','a9226300ecdc501833838465eba6fbb52b9c889798c35bc0701511bfcb05bd8b')]:
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
    names=Path('beta/candidates.txt').read_text().splitlines()
    seed=[json.loads(l) for l in open('beta/reuse.jsonl')]
    reused={a['name'] for a in seed}
    assert len(set(names))==len(names)==26475 and len(reused)==425 and reused<=set(names)
    return seed,[n for n in names if n not in reused]

def terrain(name):
    w=int(name[4:])*(-1 if name[3]=='W' else 1)
    s=int(name[1:3])*(-1 if name[0]=='S' else 1)
    assert tile_spec(w,s,3)['id']==name
    z=dem_tile(w,s)
    if z is None:raise ValueError('listed tile not found')
    count=int(np.isfinite(z).sum())
    maximum=float(np.nanmax(z)) if count else None
    rec=dict(name=name,west=w,south=s,finite=count,zmax=maximum,mountain=0)
    if count and maximum>=300:
        sl,rr,_=kapos_inputs(z,s+.5)
        rec['mountain']=int((mci.kapos_classes(z,sl,rr)>0).sum())
        if rec['mountain']:
            b=tile_bounds(w,s,z)
            c=mci.Columns.from_minmax(b.index.values,b['min'].values,b['max'].values)
            rec['bounds']=np.column_stack([c.ids,c.lo,c.hi]).tolist()
    return rec

def screen(name):
    for i in range(4):
        try:return terrain(name)
        except Exception as e:
            if i==3:return dict(name=name,error=str(e)[:250])
            time.sleep(2**i)

def part(i):
    assert 0<=i<PARTS
    _,todo=plan()
    names=todo[i::PARTS]
    with concurrent.futures.ThreadPoolExecutor(3) as pool,open(f'part-{i:03}.jsonl','w') as out:
        for j,r in enumerate(pool.map(screen,names)):
            print(json.dumps(r,separators=(',',':')),file=out,flush=True)
            if j%25==0 or 'error' in r:print(i,j,r['name'],r.get('error','ok'),flush=True)

def merge():
    seed,todo=plan()
    records=seed[:]
    for i in range(PARTS):
        data=[json.loads(l) for l in open(f'shards/part-{i:03}.jsonl')]
        assert [a['name'] for a in data]==todo[i::PARTS]
        records.extend(data)
    failed=[a for a in records if 'error' in a]
    print('retry',len(failed),flush=True)
    if 0<len(failed)<=250:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            fixes={r['name']:r for r in pool.map(screen,[a['name'] for a in failed])}
        records=[fixes.get(a['name'],a) for a in records]
    out=Path('global');out.mkdir(exist_ok=True)
    records.sort(key=lambda r:r['name'])
    assert len(set(a['name'] for a in records))==len(records)==26475
    with (out/'terrain.jsonl').open('w') as fp:
        for a in records:print(json.dumps(a,separators=(',',':')),file=fp)
    bad=[r['name'] for r in records if 'error' in r]
    if bad:
        (out/'failed.txt').write_text('\n'.join(bad))
        raise RuntimeError(f'{len(bad)} unresolved DEMs')
    bounds={}
    for a in records:
        assert 0<=a['mountain']<=a['finite']<=1440000
        assert bool(a['mountain'])==bool(a.get('bounds'))
        for col,lo,hi in a.get('bounds',[]):
            l,h=bounds.get(col,(lo,hi))
            bounds[col]=(min(l,lo),max(h,hi))
    ids=np.array(sorted(bounds))
    lo,hi=np.array([bounds[k] for k in ids]).T
    assert np.all(lo<=hi) and ids[0]>=0 and ids[-1]<1440*721
    np.savez_compressed(out/'columns.npz',ids=ids,lo=lo,hi=hi)
    manifest=dict(candidates=len(records),reused=len(seed),mountain=sum(a['mountain']>0 for a in records),
                  empty=sum(a['finite']==0 for a in records),columns=len(ids),height_entries=int(sum(hi-lo+1)),
                  release_ready=False,status='terrain_only')
    print(manifest)
    (out/'summary.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:part(int(sys.argv[1]))
