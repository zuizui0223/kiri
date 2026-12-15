import sys,json,time
from pathlib import Path
import numpy as np
from kiri import mci
from scripts.mci_pilot import dem_tile,kapos_inputs
from scripts.mci_tile_bounds import tile_bounds

def main(part):
    tiles=json.load(open('config/mci_jp125.json'))['tiles']
    out=Path('screen')
    out.mkdir(exist_ok=True)
    for t in tiles[part::5]:
        w,s=t['west'],t['south']
        for attempt in range(3):
            try:
                z=dem_tile(w,s)
                if z is None: raise ValueError('DEM unavailable')
                break
            except Exception:
                if attempt==2:raise
                time.sleep(3)
        count=int(np.isfinite(z).sum())
        maximum=float(np.nanmax(z)) if count else None
        num=0
        if count and maximum>=300:
            sl,rr,_=kapos_inputs(z,s+.5)
            num=int((mci.kapos_classes(z,sl,rr)>0).sum())
        if num:
            d=tile_bounds(w,s,z)
            c=mci.Columns.from_minmax(d.index.values,d['min'].values,d['max'].values)
            np.savez_compressed(out/(t['name']+'.npz'),**c.to_dict())
        record=dict(**t,finite=count,zmax=maximum,mountain=num)
        print(record,flush=True)
        (out/(t['name']+'.json')).write_text(json.dumps(record))
if __name__=='__main__':main(int(sys.argv[1]))
