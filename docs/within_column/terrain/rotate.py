import subprocess,sys,os
from pathlib import Path
import pandas as pd
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
rows=[]
for k in range(16):
    subprocess.run([sys.executable,'evaluate.py',str(k)],check=True)
    p=Path(f'rotation{k}.csv' if k else 'folds.csv')
    d=pd.read_csv(p)
    rows.append(d[d.method=='terrain'].groupby(['period','wind'])[['mae','auc','balanced']].mean().reset_index().assign(degrees=k*22.5))
    if k:p.unlink()
pd.concat(rows).to_csv('orientation.csv',index=False,float_format='%.7f')
