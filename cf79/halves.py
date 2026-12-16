from pathlib import Path
import subprocess,sys
from kiri import mci
import pandas as pd,numpy as np
a=np.load('profiles.npz')
ts=pd.to_datetime(a['utc'])
w=np.array([mci.month_weights()[t.month-1] for t in ts])
d=pd.read_csv('cf79/sites.csv')
rows=[]
for name,ix in [('A',slice(0,24)),('B',slice(24,48)),('AB',slice(None))]:
 P=np.average(a['cf'][ix],axis=0,weights=w[ix])
 d['H50']=(P>=P.max(1)[:,None]/2).argmax(1)*50
 d['Hpeak']=P.argmax(1)*50
 d.to_csv('test/exposure.csv',index=False)
 subprocess.run([sys.executable,'-m','cf79.control','test/exposure.csv','test/metrics.csv'],check=True,stdout=subprocess.DEVNULL)
 rows.append(pd.read_csv('test/metrics.csv').assign(panel=name))
out=pd.concat(rows)
out.to_csv('cf79/sensitivity48.csv',index=False)
print(out.query("subset=='fixed36' and terrain_control and added=='Hpeak'")[['km','gain','wins','groups','panel']])
