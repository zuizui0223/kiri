"""Run at repo root with dem_candidates.csv and cache/ holding 20 original screen ZIPs."""
import csv,glob,io,json,zipfile,numpy as np
from pathlib import Path
tiles=['%s%02d%s%03d'%('N' if s>=0 else 'S',abs(s),'E' if w>=0 else 'W',abs(w)) for s,w in [(int(a['south']),int(a['west'])) for a in csv.DictReader(open('dem_candidates.csv'))]]
assert len(tiles)==len(set(tiles))==26475
seed={}
for p in sorted(glob.glob('cache/*.zip')):
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if not n.endswith('.json'):continue
            t=json.loads(z.read(n))
            name=t['name']
            assert name in tiles and name not in seed
            if t['mountain']:
                a=np.load(io.BytesIO(z.read(name+'.npz')))
                t['bounds']=np.stack([a[k] for k in ['ids','lo','hi']],axis=1).tolist()
            seed[name]=t
assert len(seed)==425
Path('beta/candidates.txt').write_text(''.join(n+'\n' for n in tiles))
Path('beta/reuse.jsonl').write_text(''.join(json.dumps(seed[n],sort_keys=True,separators=(',',':'))+'\n' for n in sorted(seed)))
print(len(seed),sum(bool(a['mountain']) for a in seed.values()))
