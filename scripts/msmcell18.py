import msm,cloudline as c,realfog9 as r
from pathlib import Path
import pandas as pd,numpy as np,time
Path('weather').mkdir(exist_ok=True)
for n,end in [(99,2017),(100,2018)]:
    r.SITE[n]=(str(n),*c.VIEW[n][:2])
    for y in range(2016,end+1):
        v=['temperature_2m','dew_point_2m','relative_humidity_2m','precipitation','wind_speed_10m','cloud_cover_low']
        z=msm.call(*r.centre(n,c.POS),f'{y}-05-01',f'{y}-10-31',v)
        if z:
            g=pd.DataFrame(z[0]['hourly'])
            g['t']=pd.to_datetime(g.time)
            g=g[g.t.dt.hour==6].copy()
            for k in v:g[k]=g[k].astype(float)
            print('DATA',n,y,g.dropna().shape,flush=True)
            g.assign(k=0,no=n,zs=z[0]['elevation']).to_pickle(f'weather/{n}_{y}.pkl')
        time.sleep(4)
