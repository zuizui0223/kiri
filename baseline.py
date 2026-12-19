import pandas as pd,numpy as np,glob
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
a=[]
for f in sorted(glob.glob('pts/*/*_point.csv')+glob.glob('maps/*/grid.csv')):
 p=Path(f); t=pd.read_csv(p);t['key']=p.parent.name.split('-')[1] if p.name=='grid.csv' else p.name.split('_')[0]
 a.append(t[['key','x','y','z']])
d=pd.concat(a,ignore_index=True)
v=point_layers(cl,*[d[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)
print(d[d.key.str.isnumeric()].round(4).to_string(index=False))
print(d.groupby('key').strict.sum().tail())
d.to_csv('baseline.csv',index=False)
