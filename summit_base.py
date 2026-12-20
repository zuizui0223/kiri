import pandas as pd,numpy as np,glob
d=pd.DataFrame([[47751,35+25.1/60,136+24.8/60,1376.8],[47894,33+51.2/60,134+5.8/60,1945.6],[47821,32+52.8/60,131+4.4/60,1143.7]],columns=['code','y','x','z'])
d['key']=d.code.astype(str)+'099999'
from pathlib import Path
from scripts.mci_pilot import load_climatology,point_layers
files=sorted(glob.glob('acc/**/*npz',recursive=True))
print(files)
with np.load(files[0]) as f:print(f.files,[(k,f[k].shape) for k in f.files if k!='meta'])
for f in files:
 p=Path(f)
 print(p.name)
 if p.parent!=Path('acc'):p.rename('acc/'+p.name)
cl=load_climatology('acc')
v=point_layers(cl,*[d[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','cif_night','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)
d.to_csv('baseline.csv',index=False)
print(d)
