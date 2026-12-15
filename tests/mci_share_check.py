import numpy as np
from pathlib import Path
from scripts.mci_share import mci,union,extract
def check(d):
    for p in sorted(Path(d).glob('month_*.npz')):
        src=mci.Accumulator.load(p)
        c=src.cols
        gs=[mci.Columns(c.ids[i:i+25],c.lo[i:i+25],c.hi[i:i+25]) for i in range(0,len(c),20)]
        merged=union(gs)
        out=extract(src,merged)
        for key in src.FIELDS: np.testing.assert_array_equal(getattr(src,key),getattr(out,key))
        for g in gs:
            part=extract(src,g)
            assert part.meta==src.meta
            for i,k in enumerate(g.ids):
                j=int(np.searchsorted(c.ids,k))
                for field in src.FIELDS:
                    col=field in ('n_all','n_dry','n_missing')
                    ia=i if col else slice(g.offset[i],g.offset[i+1])
                    ib=j if col else slice(c.offset[j],c.offset[j+1])
                    np.testing.assert_array_equal(getattr(part,field)[...,ia],getattr(src,field)[...,ib])
        ok=(c.hi-c.lo)>=2
        narrow=mci.Columns(c.ids[ok],c.lo[ok]+1,c.hi[ok]-1)
        a=extract(src,narrow)
        for i,j in enumerate(np.flatnonzero(ok)):
            np.testing.assert_array_equal(a.s_all[:,narrow.offset[i]:narrow.offset[i+1]],src.s_all[:,c.offset[j]+1:c.offset[j+1]-1])
        try:extract(src,mci.Columns(c.ids,c.lo-1,c.hi))
        except ValueError:pass
        else:raise AssertionError('invalid window accepted')
        print(p,'OK')
if __name__=='__main__':check('acc')
