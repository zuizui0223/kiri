import numpy as np
import pandas as pd
from kiri import mci
from scripts.mci_tile_bounds import tile_bounds

def reference(w,s,z):
    c=(np.arange(1200)+.5)/1200
    lon,lat=np.meshgrid(w+c,s+1-c)
    ok=np.isfinite(z)
    ids,_=mci.bilinear_corners(lon[ok],lat[ok])
    frames=[pd.DataFrame({"id":k,"z":z[ok]}).groupby("id").z.agg(["min","max"]) for k in ids]
    return pd.concat(frames).groupby(level=0).agg({"min":"min","max":"max"})

def test_equivalence():
    z=np.random.default_rng(2026).uniform(-20,7500,(1200,1200)).astype('float32')
    for w,s in [(179,83),(-180,-60),(-1,-1),(120,23)]:
        if w==-1: z[:600,:600]=np.nan
        if w==120: z[:]=np.nan;z[299:301,899:901]=[[0,300],[1000,4000]]
        pd.testing.assert_frame_equal(reference(w,s,z),tile_bounds(w,s,z),check_dtype=False,check_exact=True)
    z[:]=np.nan
    assert tile_bounds(0,0,z).empty

if __name__=='__main__':
    test_equivalence()
