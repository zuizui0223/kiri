import b13 as b
from b13 import np,dt,sys,csv,cf,Path
b.pixels=np.array(sorted({int(r[k]) for r in csv.DictReader(open('lag/vis_pairs.csv')) for k in ['pixel','source']}))
part=int(sys.argv[1])
ts=sorted({dt.datetime.fromisoformat(r['utc'])+dt.timedelta(minutes=m) for r in csv.DictReader(open('lag/wind.csv')) if r['utc']>='2026' for m in [-120,-60,-30,0]})[part::6]
with cf.ThreadPoolExecutor(5) as pool:v=np.stack(list(pool.map(b.fetch,ts)))
Path('obsir').mkdir(exist_ok=True)
np.savez_compressed(f'obsir/{part}.npz',times=[str(t) for t in ts],pixels=b.pixels,v=v)
print(len(ts),np.isfinite(v).mean())
assert np.isfinite(v).mean()>.85
