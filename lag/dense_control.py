# A paired same-schedule audit of infrequent fog reports themselves, not predictions.
import numpy as np,pandas as pd
from scipy.stats import rankdata
from pathlib import Path
s=pd.read_csv('lag/inv_features.csv',dtype={'STATION':str}).query('year==2024').reset_index(drop=True)
o=pd.read_csv('source/obs2024.csv.gz',index_col=0)[s.STATION].values.T
rng=np.random.default_rng(961)
rows=[]
for n in [96,384,1464,2928,4392]:
 edges=np.arange(n+1)*8784//n
 ids=rng.integers(edges[:-1],edges[1:],size=(300,n))
 x=np.stack([np.nanmean(o[:,i],axis=1) for i in ids])
 rows.append([n,np.mean((x==0).sum(1)),np.mean(np.abs(x-np.nanmean(o,axis=1)))*100])
rows.append([8784,(np.nanmean(o,axis=1)==0).sum(),0])
Path('dense_out').mkdir(exist_ok=True)
p=pd.DataFrame(rows,columns=['n','meanZeroStations','MAEfull'])
print(p)
p.to_csv('dense_out/observed_sampling.csv',index=False)
