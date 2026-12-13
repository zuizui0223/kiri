"""Frozen global/pilot sampling without creating interpolated atmospheric columns."""
import numpy as np
import pandas as pd
from kiri.global_index import native_coords,tile_native_ids
YEAR=2024
def month_times(month):
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=int(month),day=d,hour=h)
            for d in (1,8,15,22) for h in (0,6,12,18)])
SCHEDULE=pd.DatetimeIndex([x for m in range(1,13) for x in month_times(m)])
MONTHLY=SCHEDULE[SCHEDULE.day==1]
def select_columns(footprint,tiles):
    f=np.asarray(footprint,np.int64)
    if f.ndim!=1 or not np.array_equal(f,np.unique(f)):raise ValueError("unsorted or duplicate source inventory")
    lon,lat=native_coords(f)
    # A sample of existing native centers, not an area-averaged 1-degree grid.
    broad=f[(lon%1==0)&(lat%1==0)]
    pilot=np.unique(np.concatenate([tile_native_ids(int(r.west),int(r.south)) for r in tiles.itertuples()]))
    if not np.isin(pilot,f).all():raise ValueError("pilot outside footprint")
    return broad,pilot
