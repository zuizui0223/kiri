"""Optional reassembly of the external dry-* partitions in raw/."""
from pathlib import Path
import pandas as pd
parts=[]
early=[(1970,1989)] if Path("raw/dry-1970,1989.csv.gz").exists() else [(i,i+3) for i in range(1970,1990,4)]
for s,e in early+[(1990,1999),(2000,2004),(2005,2010),(2011,2020),(2021,2025)]:
    d=pd.read_csv(f'raw/dry-{s},{e}.csv.gz')
    assert d.year.between(s,e).all() and d.family.eq('Dryopteridaceae').all()
    parts.append(d)
a=pd.concat(parts)
assert len(a[a.year<=1999])==20141
print('rows, unique',len(a),a.key.nunique())
p=Path('raw/ferns-2373.csv.gz')
if p.exists():
    print('difference in record keys',len(set(pd.read_csv(p).key)^set(a.key)))
else:
    a.to_csv(p,index=False,compression={'method':'gzip','mtime':0})
