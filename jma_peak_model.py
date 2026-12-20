import pandas as pd,numpy as np,os,glob
from scipy.special import expit
from scipy.stats import spearmanr
from pathlib import Path
os.makedirs('out',exist_ok=True)
def solar_elevation(t: pd.Timestamp, lon, lat):
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (t.hour + t.minute / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((t.hour * 60 + t.minute + eq + 4 * np.asarray(lon)) / 4 - 180)
    p = np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha), -1, 1)))




b=pd.read_csv('in/baseline.csv',dtype={'key':str})
b['code']=b.key.str[:5].astype(int)
b=b[b.code.isin([47627,47751,47894,47821,47818])].copy()
print(b.to_string(index=False))
a=pd.concat([pd.read_csv(p,dtype={'key':str},parse_dates=['t']) for p in Path('met').rglob('env*.csv.gz')])
a=a.merge(b[['key','x','y','z']],on='key',validate='many_to_one')
a['day']=False
for t,g in a.groupby('t'):
 a.loc[g.index,'day']=solar_elevation(t,g.x,g.y)>0
a['sat']=expit((1-(a['T']-a.D-4.5*((a.z-a.h)/1000).clip(-1,1)))/.5)
assert a.groupby('key').size().eq(576).all()
b=b.join(a[a.day].groupby('key').sat.mean(),on='key')
import rasterio as rio,requests
def dem(site):
 x,y=site.x,site.y
 name=f'Copernicus_DSM_COG_10_N{int(y):02}_00_E{int(x):03}_00_DEM'
 r=requests.get(f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif',timeout=45)
 r.raise_for_status()
 with rio.MemoryFile(r.content) as m,m.open() as ds:
  return next(ds.sample([(x,y)]))[0]
b['h30']=[dem(x) for x in b.itertuples()]
b.to_csv('out/models.csv',index=False)
print('MODELS');print(b.to_csv(index=False));print('ENDMODELS')
