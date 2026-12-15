"""Prepare requests only. No remote retrieval or extrapolation."""
from pathlib import Path
from vertical_shape import write
from datetime import datetime,timedelta
import json,numpy as np

def plan():
    out=Path('shape');out.mkdir(exist_ok=True)
    grid=[];times=[];original=set()
    for path in sorted(Path('inputs/monthly').glob('*/ledger_*.json')):
        for row in json.loads(path.read_text()):
            assert row['status']=='ok'
            original.add(datetime.fromisoformat(row['slot']))
    assert len(original)==3840
    extra=set()
    for m in [2,7]:
        start=datetime(2020,m,1)
        seq=[start+timedelta(hours=i) for i in range(168)]
        assert all(b-a==timedelta(hours=1) for a,b in zip(seq,seq[1:]))
        extra.update(seq)
    for dt in sorted(original|extra):
        times.append(dict(utc=dt.isoformat()+'Z',replay=int(dt in original),hourly_pilot=int(dt in extra)))
    for tile in ['N30E130','N38E138']:
        d=np.load('diel/'+tile+'.npz')
        south=np.floor((d['latitude']+90)*4).astype(int)
        west=np.floor(d['longitude']*4).astype(int)
        ids=np.unique((south*1440+west)[:,None]+[0,1,1440,1441])
        maximum=np.load('cloud/'+tile+'/summary.npz')
        top=np.ceil((maximum['dsm_height_m'][maximum['mountain_class']>0].max()+2000)/50)*50
        for i in ids:
            grid.append(dict(tile=tile,native_id=i,latitude=i//1440/4-90,longitude=i%1440/4,requested_top_m=int(top)))
    write(out/'native_columns.csv',grid)
    write(out/'requested_times.csv',times)
if __name__=='__main__':plan()
