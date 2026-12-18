import pandas as pd,numpy as np,base64,zlib
from pathlib import Path
a=pd.read_csv('fr/data.csv')
dem=np.load('fr/terrain.npz')
y,x=np.mgrid[-180:181,-180:181]
for site in a.id.unique():
 h=dem[str(site)]
 mask=x*x+y*y<=10**2
 a.loc[a.id==site,'valley']=(h[mask].mean()-h[180,180])/1000
cols='id utc lat lon speed250 true250x5 upLCL5 gateM5 valley'.split()
b=a[cols]
assert b.notna().all().all()
Path('lag/sat_inputs.txt').write_text(base64.b64encode(zlib.compress(b.to_csv(index=False,float_format='%.8g').encode(),9)).decode()+'\n')
print(b.groupby('id').valley.mean())
