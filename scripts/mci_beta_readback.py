"""Render the same 11 frozen maps-4 controls and compare full map and mask digests."""
from pathlib import Path
import hashlib,json
from scripts.mci_render_b04 import render
from scripts.mci_pilot import load_climatology
from scripts.mci_share import extract,union
from kiri import mci
import numpy as np

def main():
    out=Path('checks');out.mkdir(exist_ok=True)
    reports=[]
    for m in range(1,13):
        a=json.loads(Path(f'acc/verified_{m:02}.json').read_text())
        assert a['month']==m and a['slots']==960 and a['columns']==287003
        assert a['sha256']==hashlib.sha256(Path(f'acc/month_{m:02}.npz').read_bytes()).hexdigest()
        reports.append(a)
    refs=[json.loads(p.read_text()) for p in Path('reference').glob('*.json')]
    refs={a['name']:a for a in refs if 'strict' in a}
    assert sorted(refs)==json.loads(Path('beta/sample_qc.json').read_text())['verified_maps_4']
    cols=[]
    for line in open('beta/reuse.jsonl'):
        a=json.loads(line)
        if a['name'] in refs:cols.append(mci.Columns(*np.asarray(a['bounds']).T))
    assert len(cols)==len(refs)
    part=union(cols)
    dest=Path('subset');dest.mkdir(exist_ok=True)
    for p in sorted(Path('acc').glob('month_*.npz')):
        sub=extract(mci.Accumulator.load(p),part)
        sub.save(dest/p.name,**sub.meta)
    clim=load_climatology(dest)
    assert clim.year_bounds==(1991,2020) and clim.coverage_complete
    for name,ref in refs.items():
        result=render(clim,name,'test')
        for field in ('strict','support','counts'):
            assert result[field]==ref[field],(name,field)
        (out/(name+'.json')).write_text(json.dumps(result))
    (out/'verified.json').write_text(json.dumps(dict(tiles=sorted(refs),months=reports,release_ready=False),indent=2))
if __name__=='__main__':main()
