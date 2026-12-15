"""Build identical ERA5 height windows from aligned 3 arcsec DEM tiles."""
import numpy as np
import pandas as pd
from kiri import mci

def tile_bounds(w, s, z):
    if not (-180 <= w < 180 and -90 <= s < 90 and int(w)==w and int(s)==s):
        raise ValueError("integer SW corner required")
    if z.shape != (1200,1200):
        raise ValueError("expected 3 arcsec north-up pixel-area tile")
    # Reverse to south-first. No pixel centre touches a quarter-degree boundary.
    a=z[::-1].reshape(4,300,4,300)
    finite=np.isfinite(a)
    lo=np.min(a,axis=(1,3),where=finite,initial=np.inf)
    hi=np.max(a,axis=(1,3),where=finite,initial=-np.inf)
    low=np.full((5,5),np.inf)
    high=-low
    for y in (0,1):
        for x in (0,1):
            k=np.s_[y:y+4,x:x+4]
            np.minimum(low[k],lo,out=low[k])
            np.maximum(high[k],hi,out=high[k])
    iy,ix=np.indices((5,5))
    ids=mci.col_id((s+90)*4+iy,w*4+ix)
    ok=np.isfinite(low)
    return pd.DataFrame({"min":low[ok],"max":high[ok]},index=pd.Index(ids[ok],name="id")).sort_index()
