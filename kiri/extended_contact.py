"""Join extended, physically identical point-height fields without extrapolation."""
import numpy as np
import pandas as pd
from kiri.height_routes import AT_HEIGHT,route
KEYS=["STATION","slot"]
EXT=["l36_rh","l36_cover","l36_lwc"]
POINT=["point_rh","point_cloud_fraction","point_lwc_g_m3"]

def integrate(parent,extension):
    q=parent.copy()
    if q.duplicated(KEYS).any() or extension.duplicated(KEYS).any():raise ValueError("duplicate height keys")
    q["route18"]=route(q)
    v=extension[KEYS+["fog","old_route","reason36",*EXT]].rename(columns={"fog":"fog_ext"})
    z=q.merge(v,on=KEYS,how="left",validate="one_to_one",indicator=True)
    seen=z._merge.eq("both")
    if int(seen.sum())!=len(v) or not z.loc[seen,"fog"].eq(z.loc[seen,"fog_ext"]).all() or not z.loc[seen,"route18"].eq(z.loc[seen,"old_route"]).all():
        raise ValueError("extension identity")
    old=z.route18.eq("height_bracketed")
    ext=z.reason36.eq("direct_bracket")
    if ext.any() and not np.isfinite(z.loc[ext,EXT].to_numpy(float)).all():raise ValueError("missing direct extension")
    overlap=old&ext
    if not np.allclose(z.loc[overlap,AT_HEIGHT],z.loc[overlap,EXT],rtol=1e-7,atol=1e-8):raise ValueError("point height disagreement")
    if (seen&old&~ext).any():raise ValueError("old direct support lost")
    # Adding upper levels cannot repair a target below the lowest center.
    if (z.route18.eq("below_lowest_center")&ext).any():raise ValueError("invalid below-center extension")
    recovered=~old&ext
    z["point_source"]=np.select([old,recovered],["original_lower18","recovered_upper36"],default="unresolved")
    for a,b,c in zip(POINT,AT_HEIGHT,EXT):
        z[a]=np.where(old,z[b],np.where(recovered,z[c],np.nan))
    if not np.isfinite(z.loc[old|recovered,POINT].to_numpy(float)).all():raise ValueError("point support")
    if not z.loc[old|recovered,"point_cloud_fraction"].between(0,1).all() or z.loc[old|recovered,"point_lwc_g_m3"].lt(0).any():raise ValueError("point physical domain")
    return z.drop(columns=["_merge","fog_ext","old_route",*EXT])
