"""Fetch a minimal common 5 km cell per slope, including morning winds and hourly radiation."""
import realfog9 as r, msm, cloudline as c
from pathlib import Path
import pandas as pd
import numpy as np
import time
out=Path('ms')
out.mkdir(exist_ok=True)
v=[x for x in r.VAR if x not in ('cloud_cover_mid','cloud_cover_high','surface_pressure')]
def one(no,a,b):
    y,x=r.centre(no,c.POS)
    z=msm.call(y,x,a,b,v)
    if not z:return
    h=z[0]['hourly']
    d=pd.DataFrame({k:np.array(h[k],float) for k in v})
    d['t']=pd.to_datetime(h['time'])
    d=d.assign(no=no,k=0,zs=z[0]['elevation'])
    print('DATA',no,a,b,len(d),d.temperature_2m.count(),d.shortwave_radiation.count(),flush=True)
    return d
years={n:list(range(max(2016,r.YEARS[n][0]),r.YEARS[n][1]+1)) for n in r.NAME}
for i in range(4):
    for no in years:
        if i>=len(years[no]):continue
        year=years[no][-i-1]
        d=one(no,f'{year}-01-01',f'{year}-12-31' if year<2026 else '2026-12-29')
        if d is not None:d.to_pickle(out/f'{no}_{year}.pkl')
        time.sleep(6)
