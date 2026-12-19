import glob,pandas as pd
base=sorted(glob.glob('past_*.csv.gz'))
if len(glob.glob('dryo_*.csv.gz'))==4:
 files=[p for p in base if '2373' not in p]+sorted(glob.glob('dryo_*.csv.gz'))
else:
 assert len(base)==8
 files=base
a=pd.concat([pd.read_csv(p) for p in files]).sort_values('key')
print(a.groupby('family').size())
assert len(a)==a.key.nunique()==22776
a.to_csv('historical.csv.gz',index=False,compression={'method':'gzip','mtime':0})
